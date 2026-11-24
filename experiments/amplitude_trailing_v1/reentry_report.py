"""Post-freeze coverage, opportunity sets and account reconstruction, without refitting."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.amplitude_oracle_v1.run import sha256
from .reentry_learn import matrix, score_action


def stratify(frame):
    return {"ALL":np.ones(len(frame),dtype=bool),
            **{f"{h}s":frame.game_s.eq(h) for h in (180,360,540)},
            **{f"first_{r}":frame.first_reason.eq(r) for r in ("TARGET","HARD_STOP","TIMEOUT")}}


def opportunities(states,choices,actions):
    net=matrix(states,choices,actions,"net")[:,1:].astype(float)
    mae=matrix(states,choices,actions,"mae")[:,1:].astype(float)
    dd=matrix(states,choices,actions,"giveback")[:,1:].astype(float)
    status=matrix(states,choices,actions,"status")[:,1:]
    r=states.risk.to_numpy()[:,None]
    complete=status=="COMPLETE"
    unknown=status=="UNKNOWN"
    gross=complete&(np.round(net+.30,8)>0)
    favorable=complete&(np.round(net,8)>0)&(np.round(mae,8)<=np.round(1.5*r,8))&(np.round(dd,8)<=np.round(2*r,8))
    strict=complete&(np.round(net,8)>=np.round(.5*r,8))&(np.round(mae,8)<=np.round(.75*r,8))&(np.round(dd,8)<=np.round(r,8))
    assert not (strict&~favorable).any()
    output=[]
    for key,keep in stratify(states).items():
        output.append(dict(group=key,gates=int(sum(keep)),any_filled=int(complete[keep].any(axis=1).sum()),
                           any_unknown=int(unknown[keep].any(axis=1).sum()),
                           any_gross_positive=int(gross[keep].any(axis=1).sum()),
                           any_net_positive=int((net[keep]>1e-8).any(axis=1).sum()),
                           any_strict=int(strict[keep].any(axis=1).sum()),
                           any_favorable=int(favorable[keep].any(axis=1).sum()),
                           favorable_upper_if_unknown_win=int((favorable[keep]|unknown[keep]).any(axis=1).sum()),
                           favorable_same=int(favorable[keep,:2].any(axis=1).sum()),
                           favorable_opposite=int(favorable[keep,2:].any(axis=1).sum()),
                           hindsight_upper_known=float(np.maximum(0,np.nan_to_num(net[keep],nan=0.)).max(axis=1).sum())))
    return pd.DataFrame(output)


def full_account(full,x,choices,decisions,actions):
    frames=[]
    first=full.set_index("origin_ns")[["date","origin_reason","first_status","gate_reason","first_net"]].copy()
    no_fill=first.first_status.isin(["NOT_ARMED","MISSED","NO_ENTRY"])
    first["base"]=first.first_net.where(~no_fill,0.)
    first["stress"]=first.base-np.where(first.first_status.eq("COMPLETE"),.20,0.)
    base=matrix(x,choices,actions,"net").astype(float)
    costly=matrix(x,choices,actions,"stress_net").astype(float)
    status=matrix(x,choices,actions,"status")
    for policy in ("selected","forced_probe","CANCEL","SAME_TOUCH","SAME_RECLAIM","OPPOSITE_TOUCH","OPPOSITE_RECLAIM","stop_after_first_loss"):
        name=decisions.set_index("origin_ns").loc[x.origin_ns,policy]
        ix=np.array([actions.index(a) for a in name])
        ledger=first.copy()
        ledger["action"]="NO_SECOND_GATE"
        ledger["delta"]=ledger["stress_delta"]=0.
        ledger.loc[x.origin_ns,"action"]=name.to_numpy()
        ledger.loc[x.origin_ns,"delta"]=score_action(base,ix)
        ledger.loc[x.origin_ns,"stress_delta"]=score_action(costly,ix)
        ledger["account_net"]=ledger.base+ledger.delta
        ledger["stress_account_net"]=ledger.stress+ledger.stress_delta
        ledger["policy"]=policy
        ledger["second_complete"]=False
        ledger.loc[x.origin_ns,"second_complete"]=score_action(status,ix)=="COMPLETE"
        frames.append(ledger.reset_index())
    actual=pd.concat(frames,ignore_index=True)
    rows=[]
    for policy,f in actual.groupby("policy"):
        n=f.account_net
        rows.append(dict(policy=policy,scheduled=len(f),unadmitted=int(f.first_status.eq("NOT_ARMED").sum()),
                         unknown_first=int(f.first_status.eq("UNKNOWN").sum()),unknown_game=int(n.isna().sum()),
                         unknown_stress_game=int(f.stress_account_net.isna().sum()),
                         known_net=float(n.sum()),stress_known_net=float(f.stress_account_net.sum()),
                         first_complete=int(f.first_status.eq("COMPLETE").sum()),
                         second_complete=int(f.second_complete.sum()),
                         net_profit_days_known=int((f.groupby("date").account_net.sum(min_count=1)>0).sum()),
                         days=f.date.nunique()))
    return actual,pd.DataFrame(rows)


def report(base,out):
    out.mkdir(exist_ok=False)
    cfg=json.loads((base/"protocol.json").read_text())["config"]
    all_states=pd.read_parquet(base/"states.parquet")
    choices=pd.read_parquet(base/"choices.parquet")
    controls=pd.read_csv(base/"learning"/"matched_controls.csv")
    dec=pd.read_parquet(base/"learning"/"frozen_decisions.parquet")
    summaries=[]
    for period, keep in [("dev",all_states.date<cfg["selection_end"]),("evaluation",all_states.date>=cfg["selection_end"])]:
        full=all_states[keep]
        x=full[full.gate_reason.eq("READY")]
        ch=choices[choices.origin_ns.isin(x.origin_ns)]
        opp=opportunities(x,ch,cfg["actions"])
        opp["period"]=period
        summaries.append(opp)
        if period=="evaluation":
            g,s=full_account(full,x,ch,dec,cfg["actions"])
            g.to_parquet(out/"games_by_policy.parquet",index=False)
            s.to_csv(out/"account.csv",index=False)
    pd.concat(summaries,ignore_index=True).to_csv(out/"opportunity_sets.csv",index=False)
    x=all_states[all_states.gate_reason.eq("READY") & all_states.date.ge(cfg["selection_end"])]
    ch=choices[choices.origin_ns.isin(x.origin_ns)]
    evidence=[]
    for pol in ("selected","forced_probe"):
        chosen=dec[["origin_ns",pol]].rename(columns={pol:"action"}).merge(ch,on=["origin_ns","action"],validate="one_to_one")
        armed=chosen.action.ne("CANCEL")
        for action,f in chosen.loc[armed].groupby("action"):
            evidence.append(dict(policy=pol,action=action,armed=len(f),fills=int(f.status.eq("COMPLETE").sum()),
                                 unknown=int(f.status.eq("UNKNOWN").sum()),net=f.net.sum()))
    pd.DataFrame(evidence).to_csv(out/"arm_composition.csv",index=False)
    null=controls.groupby("policy").agg(permutations=("replicate","count"),mean_reassigned=("changed","mean"),
             med_null_net=("shuffled_net","median"),med_paired_advantage=("actual_minus_shuffle","median"),
             frac_strictly_beats_null=("actual_minus_shuffle",lambda x:(x>0).mean()),
             frac_tied=("actual_minus_shuffle",lambda x:x.abs().lt(1e-8).mean()))
    null.to_csv(out/"control_summary.csv")
    hashes={p.name:sha256(p) for p in out.iterdir() if p.is_file()}
    receipt=dict(status="COMPLETE",identities={"dataset":sha256(base/"receipt.json"),
               "learning":sha256(base/"learning"/"receipt.json"),"report":sha256(Path(__file__))},
               hashes=hashes,unknown="No invented payout for unknown. Sums conditional on known rows; refused entries are actual zero cashflows.",
               hindsight="Opportunity sets across four mutually exclusive second orders; maximum over known arms is a hindsight benchmark, not an attainable policy.")
    (out/"receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    report(args.base,args.out)
