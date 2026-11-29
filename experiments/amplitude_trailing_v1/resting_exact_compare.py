"""Compare exact standing-order geometry on identical physical orders and frozen portfolio choices."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.amplitude_oracle_v1.run import sha256
from .quote_null_data import write_json
from .quote_null_report import interval,resampled_days
from .resting_learn import ACTIONS

KEY=["date","origin_id","side","inset","ttl"]
DATA=["near","entry_limit","target_level","stop_level","entry_status","entry_proof","fill_ns",
      "exit_proof","exit_px","exit_ns","active_net","rest_net","active_mae","rest_mae","active_dd","rest_dd","risk_unit"]
NS=10**9


def load(base,folder):
    src=base/folder
    hashes=json.loads((src/"complete.json").read_text())
    rows=[]
    for date,h in hashes.items():
        file=src/"days"/(date+".parquet")
        if sha256(file)!=h:raise ValueError("Changed raw date "+date)
        rows.append(pd.read_parquet(file,columns=KEY+DATA))
    return pd.concat(rows,ignore_index=True)


def displaced(x,y,tol=1e-7):
    return ~np.isclose(x,y,atol=tol,rtol=0,equal_nan=True)


def catalog(z):
    near=z.near_old!=z.near_new
    entry=displaced(z.entry_limit_old,z.entry_limit_new)
    tar=displaced(z.target_level_old,z.target_level_new)
    stop=displaced(z.stop_level_old,z.stop_level_new)
    category=np.array(["unchanged"]*len(z),dtype=object)
    for i in np.flatnonzero(entry|tar|stop):
        category[i]="+".join(k for k,b in (("entry",entry),("target",tar),("stop",stop)) if b[i])
    z=z.assign(geometry=category,near_changed=near,changed_entry=entry,changed_target=tar,changed_stop=stop)
    return z


def compare_data(base,out,period):
    if period=="eval" and not all((base/f"resting_policy_v{v}"/"seal.json").exists() for v in [1,2]):
        raise ValueError("Wait for both frozen evaluation choices")
    a=load(base,f"resting_{period}_v1");b=load(base,f"resting_{period}_v2")
    z=catalog(a.merge(b,on=KEY,how="outer",suffixes=("_old","_new"),validate="one_to_one",indicator=True))
    if set(z._merge)!= {"both"}:raise ValueError("Physical menu or origin roster changed")
    same=z.geometry=="unchanged"
    for field in ("entry_status","entry_proof","fill_ns","exit_proof","exit_ns"):
        if not z.loc[same,field+"_old"].equals(z.loc[same,field+"_new"]):raise ValueError("Unchanged physical orders changed "+field)
    for field in ("active_net","rest_net","active_mae","active_dd","exit_px"):
        if displaced(z.loc[same,field+"_old"],z.loc[same,field+"_new"]).any():raise ValueError("Unchanged physical orders changed "+field)
    z["entered_old"]=z.entry_status_old==1;z["entered_new"]=z.entry_status_new==1
    z["entry_execution_changed"]=z.fill_ns_old!=z.fill_ns_new
    z["entry_proof_changed"]=z.entry_proof_old!=z.entry_proof_new
    z["rest_execution_changed"]=z.exit_ns_old!=z.exit_ns_new
    z["rest_proof_changed"]=z.exit_proof_old!=z.exit_proof_new
    tables=[]
    for e in ("active","rest"):
        old=z[e+"_net_old"];new=z[e+"_net_new"];both=old.notna()&new.notna()
        z["paired"]=both
        z["both_entered"]=z.entered_old&z.entered_new
        z["cash_changed"]=both&(abs(old-new)>1e-7)
        z["sum_delta"]=(new-old).where(both,0.)
        z["sum_abs_delta"]=z.sum_delta.abs()
        z["old_only_known"]=old.notna()&new.isna();z["new_only_known"]=new.notna()&old.isna()
        for grouping in (["geometry"],["near_old","inset","ttl"]):
            outrows=z.groupby(grouping,dropna=False).agg(n=("origin_id","size"),origins=("origin_id","nunique"),
                near_ties_changed=("near_changed","sum"),entered_old=("entered_old","sum"),entered_new=("entered_new","sum"),
                both_entered=("both_entered","sum"),paired=("paired","sum"),changed_limit=("changed_entry","sum"),
                changed_target=("changed_target","sum"),changed_stop=("changed_stop","sum"),
                entry_clock_changed=("entry_execution_changed","sum"),entry_proof_changed=("entry_proof_changed","sum"),
                rest_clock_changed=("rest_execution_changed","sum"),rest_proof_changed=("rest_proof_changed","sum"),
                cash_changed=("cash_changed","sum"),sum_delta=("sum_delta","sum"),absolute_delta=("sum_abs_delta","sum"),
                only_before_known=("old_only_known","sum"),only_after_known=("new_only_known","sum")).reset_index()
            tables.append(outrows.assign(exit=e,axis="_".join(grouping)))
    pd.concat(tables,ignore_index=True).to_csv(out/(period+"_by_action.csv"),index=False)
    z.groupby(["entry_proof_old","entry_proof_new"]).size().rename("contracts").to_csv(out/(period+"_entry_transitions.csv"))
    z.groupby(["exit_proof_old","exit_proof_new"]).size().rename("contracts").to_csv(out/(period+"_exit_transitions.csv"))
    both=np.isfinite(z.rest_net_old)&np.isfinite(z.rest_net_new)
    rd=z.rest_net_new-z.rest_net_old
    pos=np.abs(rd)>1e-7
    d0=z.loc[same,"rest_dd_old"];d1=z.loc[same,"rest_dd_new"]
    m0=z.loc[same,"rest_mae_old"];m1=z.loc[same,"rest_mae_new"]
    dd_old=z.rest_dd_old;dd_new=z.rest_dd_new
    strict=lambda v:(z["rest_net_"+v]>=.5*z["risk_unit_"+v]-1e-6)&(z["rest_mae_"+v]<=.75*z["risk_unit_"+v]+1e-6)&(z["rest_dd_"+v]<=z["risk_unit_"+v]+1e-6)
    fav=lambda v:(z["rest_net_"+v]>1e-6)&(z["rest_mae_"+v]<=1.5*z["risk_unit_"+v]+1e-6)&(z["rest_dd_"+v]<=2*z["risk_unit_"+v]+1e-6)
    result=dict(period=period,dates=int(z.date.nunique()),eligible_origins=int(z.origin_id.nunique()),physical_contracts=len(z),
                change_any_bracket=int((~same).sum()),entry_limit_changed=int(z.changed_entry.sum()),
                target_changed=int(z.changed_target.sum()),stop_changed=int(z.changed_stop.sum()),
                changed_nearest_flag=int(z.near_changed.sum()),changed_nearest_origins=int(z.loc[z.near_changed,"origin_id"].nunique()),
                entry_proof_changed=int(z.entry_proof_changed.sum()),entry_time_changed=int(z.entry_execution_changed.sum()),
                rest_exit_proof_changed=int(z.rest_proof_changed.sum()),rest_exit_time_changed=int(z.rest_execution_changed.sum()),
                rest_pair_known=int(both.sum()),rest_net_changed=int((both&pos).sum()),rest_paired_delta_across_labels=float(rd[both].sum()),
                rest_abs_delta_across_labels=float(np.abs(rd[both]).sum()),rest_largest_abs=float(np.abs(rd[both]).max()),
                gross_delta_lattice="Sums across mutually exclusive orders are sensitivity diagnostics only.",
                unchanged_brackets_changed_dd=int(displaced(d0,d1).sum()),unchanged_brackets_changed_mae=int(displaced(m0,m1).sum()),
                strict_changed_all=int((strict("old")!=strict("new")).sum()),favorable_changed_all=int((fav("old")!=fav("new")).sum()),
                risk_only_grades_changed=int(np.sum(same&((strict("old")!=strict("new"))|(fav("old")!=fav("new"))))))
    write_json(out/(period+"_receipt.json"),result)
    return a,b


def make_menu(d):
    frames=[]
    for e in ("active","rest"):
        x=d[KEY+["near","entry_status","risk_unit","entry_proof","exit_proof"]].copy()
        x["exit"]=e;x["net"]=d[e+"_net"];x["dd"]=d[e+"_dd"];x["mae"]=d[e+"_mae"]
        frames.append(x)
    x=pd.concat(frames,ignore_index=True)
    return x.set_index(["origin_id","near","inset","ttl","exit"]).sort_index(),x.set_index(["origin_id","side","inset","ttl","exit"]).sort_index()


def client(menu,origin,arms,reference_side=None):
    ids=np.maximum(0,arms)
    specs=[ACTIONS[i] for i in ids]
    if reference_side is None:
        index=pd.MultiIndex.from_tuples([(int(o),*spec) for o,spec in zip(origin,specs)],names=menu[0].index.names)
        frame=menu[0].loc[index].reset_index()
    else:
        index=pd.MultiIndex.from_tuples([(int(o),int(side),*spec[1:]) for o,side,spec in zip(origin,reference_side,specs)],names=menu[1].index.names)
        frame=menu[1].loc[index].reset_index()
    idle=arms<0
    frame.loc[idle,["net","dd","mae"]]=0.;frame.loc[idle,"entry_status"]=0
    frame["order"]=~idle
    return frame


def money(d0,d1,role,contrast,scheduled):
    both=d0.net.notna()&d1.net.notna()
    diff=d1.net-d0.net
    # All allocated origins: ineligible starts stay flat. Unknown orders leave
    # their slot unpriced in both paired denominators.
    date=pd.DataFrame(dict(date=d0.date,gain=diff,missing=~both))
    z=date.groupby("date").agg(gain=("gain","sum"),missing=("missing","sum"))
    daily=z.gain/(101-z.missing)
    mu,lo,hi=interval(daily.to_numpy()[None,:],resampled_days(len(daily),2000,5))
    return dict(role=role,contrast=contrast,scheduled=scheduled,eligible=len(d0),known_same=int(both.sum()),
                orders_old=int(d0.order.sum()),orders_new=int(d1.order.sum()),unknown_old=int(d0.net.isna().sum()),
                unknown_new=int(d1.net.isna().sum()),closed_old=int(((d0.entry_status==1)&d0.net.notna()).sum()),
                closed_new=int(((d1.entry_status==1)&d1.net.notna()).sum()),net_old_known=float(d0.net.sum()),net_new_known=float(d1.net.sum()),
                paired_change=float(diff[both].sum()),changed_paid_outcomes=int((both&(abs(diff)>1e-7)).sum()),
                mean_change_per_start=mu,lo=lo,hi=hi,
                penalty_1r_change=float((d1.net.fillna(-d1.risk_unit)-d0.net.fillna(-d0.risk_unit)).sum()))


def policies(base,out,a,b):
    ca=[]
    for version in (1,2):
        folder=base/f"resting_policy_v{version}"
        seal=json.loads((folder/"seal.json").read_text())
        if sha256(folder/"choices.parquet")!=seal["decisions"]:raise ValueError("Invalid action seal")
        ca.append(pd.read_parquet(folder/"choices.parquet").sort_values("origin_id").reset_index(drop=True))
    if not np.array_equal(ca[0].origin_id,ca[1].origin_id):raise ValueError("Eligible population changed")
    menus=[make_menu(v) for v in (a,b)]
    org=ca[0].origin_id.to_numpy();scheduled=int(ca[0].date.nunique()*101);report=[]
    for role in ca[0].columns[2:]:
        old=ca[0][role].to_numpy();new=ca[1][role].to_numpy()
        v0=client(menus[0],org,old);v1=client(menus[1],org,new)
        old_on_new=client(menus[1],org,old);new_on_old=client(menus[0],org,new)
        physically=client(menus[1],org,old,v0.side.to_numpy());phys0=client(menus[0],org,new,v1.side.to_numpy())
        for lhs,rhs,kind in [(v0,physically,"v1_choice_same_physical_order"),
                             (v0,old_on_new,"v1_choice_same_near_far_label"),
                             (phys0,v1,"v2_choice_same_physical_order"),(new_on_old,v1,"v2_choice_same_near_far_label"),
                             (old_on_new,v1,"switch_frozen_policy_on_v2_tape"),(v0,v1,"own_frozen_end_to_end")]:
            row=money(lhs,rhs,role,kind,scheduled)
            row["frozen_chosen_arm_changed"]=int((old!=new).sum())
            report.append(row)
    pd.DataFrame(report).to_csv(out/"frozen_policy_crossplay.csv",index=False)
    write_json(out/"receipt.json",dict(status="COMPLETE",code=sha256(Path(__file__)),physical=sha256(out/"eval_receipt.json"),
                  policy_crossplay=sha256(out/"frozen_policy_crossplay.csv"),training=sha256(out/"train_receipt.json"),
                  frozen_v1=sha256(base/"resting_policy_v1"/"seal.json"),frozen_v2=sha256(base/"resting_policy_v2"/"seal.json")))


if __name__=="__main__":
    t=argparse.ArgumentParser(description=__doc__);t.add_argument("base",type=Path);t.add_argument("out",type=Path)
    t.add_argument("--period",choices=("train","eval"),required=True);q=t.parse_args();q.out.mkdir(exist_ok=True,parents=True)
    old,new=compare_data(q.base,q.out,q.period)
    if q.period=="eval":policies(q.base,q.out,old,new)
