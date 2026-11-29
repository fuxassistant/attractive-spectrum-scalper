"""Independent date-cohort and missing-outcome sensitivity for sealed corridor and position portfolios."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .build import sha256, write_json
from . import corridor_learning as cl


def interval(day):
    values = day.to_numpy()
    samples = np.random.default_rng(779).integers(len(values), size=(5000, len(values)))
    return tuple(np.quantile(values[samples].sum(axis=1), [.025, .975]))


def path_risk(trades):
    ordered = trades.sort_values(["date", "clock"])
    cash = np.r_[0, ordered.net.fillna(0).to_numpy().cumsum()]
    drawdown = np.max(np.maximum.accumulate(cash) - cash)
    # An unresolved trade breaks any provable consecutive run. A scheduled idle slot leaves it alone.
    events = ordered[ordered.filled | ordered.net.isna()].net.to_numpy()
    losses = events < -1e-6
    stops = np.r_[-1, np.flatnonzero(~losses), len(losses)]
    return drawdown, int(np.diff(stops).max() - 1)


def summarize(frame,labels,phases,reference):
    rows=[]
    base=frame[frame.role.eq(reference)][["date","slot","net"]].rename(columns={"net":"base"})
    for role,part in frame.groupby("role"):
        d=part.merge(base,on=["date","slot"],validate="one_to_one")
        for group,sub in [("all",d),("previous_nine",d[d.date.isin(labels)]),("remaining",d[~d.date.isin(labels)])]:
            if not len(sub):continue
            known=sub.net.notna();u=~known;paired=known&sub.base.notna()
            rn=sub.risk.to_numpy();net=sub.net.to_numpy()
            x=sub.assign(delta=(sub.net-sub.base).where(paired))
            day=x.groupby("date").delta.sum()/phases;lo,hi=interval(day)
            weeks = pd.to_datetime(day.index).to_period("W-SUN")
            weekly = day.groupby(weeks).sum()
            week_low, week_high = interval(weekly)
            total=sub.net.sum()/phases;num=int(u.sum())
            paths = [path_risk(p) for _, p in sub.groupby("phase")]
            rows.append(dict(role=role,reference=reference,cohort=group,days=sub.date.nunique(),phase_accounts=phases,
                slots=len(sub),submitted=int(sub.sent.sum()),filled=int(sub.filled.sum()),unknown=num,
                known_net=total,net_if_unknown_minus_R=np.where(u,-rn,net).sum()/phases,
                net_if_unknown_plus_R=np.where(u,rn,net).sum()/phases,
                net_if_unknown_plus_3R=np.where(u,3*rn,net).sum()/phases,
                unknown_gain_each_to_reach_zero=-sub.net.sum()/num if num else np.nan,
                common=int(paired.sum()),known_paired_delta=day.sum(),low=lo,high=hi,
                weeks=len(weekly), week_cluster_low=week_low, week_cluster_high=week_high,
                delta_without_two_best_days=day.sort_values().iloc[:-2].sum(),
                max_known_drawdown_worst_account=max(p[0] for p in paths),
                longest_proven_loss_streak=max(p[1] for p in paths)))
    return pd.DataFrame(rows)


def run(root,study,out):
    previous=json.loads((root/"development_v1/config.json").read_text())["prior_nine_dates"]
    if study=="inposition":
        folder=root/"inposition_search_v1/final_v1"
        df=pd.read_parquet(folder/"ledger.parquet")
        df=df[df.role.isin(["hard","immediate","primary","candidate","raw","shaped","matched_raw","matched_shaped"])]
        df=df.assign(slot=df.entry_id, clock=df.origin, sent=True, filled=df.status.eq(1), phase=0)
        phase=1;reference="hard"
    else:
        folder=root/(study+"_search_v1")/"final_v1/native"
        df=pd.read_parquet(folder/"ledger.parquet")
        df=df[df.role.isin(["primary","forced","mandatory","support_30","support_100","fixed","fixed_on_selected","wait"])]
        c=cl.load(root/"corridor_evaluation_v1",False)
        order=pd.Index(c.stamps).get_indexer(df.stamp)
        if np.any(order<0):raise AssertionError("Missing source clocks")
        a=df.action.to_numpy(dtype=int);idx=cl.INDEX[a.clip(min=0)]
        risk=np.maximum(.50,.25*c.x[order,idx[:,0],idx[:,1],0]);sent=a>=0
        df=df.assign(slot=df.stamp, clock=df.stamp, risk=np.where(sent,risk,0.),sent=sent);phase=4;reference="wait"
    if not (folder/"receipt.json").is_file():raise ValueError("Score receipt required")
    d=summarize(df,previous,phase,reference)
    out.mkdir(parents=True,exist_ok=False)
    d.to_csv(out/"coverage_and_sensitivity.csv",index=False)
    write_json(out/"receipt.json",dict(study=study,source=sha256(Path(__file__)),ledger=sha256(folder/"ledger.parquet"),
        scored=sha256(folder/"receipt.json"),table=sha256(out/"coverage_and_sensitivity.csv"),
        interpretation="Known sums plus explicit +R/-R/+3R scenarios for unresolved entries. These are assumptions, not bounds. Nine prior dates were used by older GC research. All 41 dates are reused across present branches; the remaining 32 are not a fresh market.",
        path_risk="Largest peak-to-trough known cash drawdown and longest proven run of losses, computed per account before taking the worst account. Unknown cash is set to zero only for the known drawdown and breaks the streak. Cohort paths concatenate only the specified dates.",
        denominator="scan all scheduled slots on corridor branches; on in-position branch rows are admitted proposals and omit other flat scheduled clocks"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("study",choices=["corridor","place","inposition"]);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.root,a.study,a.out)
