"""Summarize paid path outcomes, opportunity ceilings and same-clock quote nulls."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.amplitude_oracle_v1.run import sha256
from .quote_null_data import seeded,write_json
from .quote_null_report import resampled_days,interval
from .rotation_data import CFG


def shortfall(a):
    a=np.asarray(a,dtype=float)
    return float(np.sort(a)[:max(1,int(np.ceil(len(a)*.05)))].mean()) if len(a) else np.nan


def day_dd(a):
    """Chronological equity utility across whole fully observed games on a trading date."""
    if not a.known.all(): return np.nan
    pnl=peak=dd=0.
    for row in a.sort_values("gid").itertuples(index=False):
        dd=max(dd,row.drawdown,peak-(pnl+row.lowest_equity))
        peak=max(peak,pnl+row.peak)
        pnl+=row.banked_net
    return dd


def summary(df):
    known=df[df.known.astype(bool)]
    played=known[known.fills>0]
    days=known.groupby("date").banked_net.agg(["sum","mean"])
    delayed=df[df.known==0]
    arrays=lambda x,q:float(x.quantile(q)) if len(x) else np.nan
    out=dict(scheduled=len(df),eligible=int(df.eligible.sum()),unknown=len(delayed),
             covered_dates=df.date.nunique(),known_games=len(known),known_played=len(played),
             paid_fills=int(df.fills.sum()),paid_known=int(known.fills.sum()),fills_after_first_known=int((known.fills-1).clip(lower=0).sum()),
             two_or_more_paid_known=int((known.fills>=2).sum()),three_or_more_paid_known=int((known.fills>=3).sum()),
             positive_game_known=int((known.banked_net>1e-8).sum()),negative_game_known=int((known.banked_net< -1e-8).sum()),
             banked_in_unknown=float(delayed.banked_net.sum()),net_known=float(known.banked_net.sum()),
             post_first_known=float(known.post_first_net.sum()),known_net_per_scheduled_equal_days=float(days["mean"].mean()),
             mean_day_total_known=float(days["sum"].mean()),mean_penalty_1r=float(
                 (df.banked_net-df.risk*(df.known==0)).groupby(df.date).mean().mean()),
             fees_paid_across_completed=float(df.paid_roundtrip_fees.sum()),
             tail5_all_known=shortfall(known.banked_net),tail5_played_known=shortfall(played.banked_net),
             worst_game_net=float(known.banked_net.min()),max_liquidation_dd=float(known.drawdown.max()),
             p95_drawdown_known=arrays(known.drawdown,.95),p95_drawdown_played=arrays(played.drawdown,.95),
             min_intragame_equity=float(known.lowest_equity.min()),strict_trades=int(known.strict_trade_count.sum()),
             favorable_trades=int(known.favorable_trade_count.sum()),
             strict_game=int(((known.banked_net+.00000001>=.5*known.risk)&(known.drawdown<=known.risk+.00000001)).sum()),
             favorable_game=int(((known.banked_net>1e-8)&(known.drawdown<=2*known.risk+1e-8)).sum()),
             active_minutes_known=known.live_seconds.sum()/60,position_minutes_known=known.position_seconds.sum()/60,
             allocated_hours=df.minutes.sum()/60,explicit_stops=int(df.stop_count.sum()))
    return out


def pairs(a):
    """Every subtraction uses the same starts. Unknown in either arm stays undefined."""
    keys=["date","gid"]
    all_roles={role:v.set_index(keys).sort_index() for role,v in a.groupby("role")}
    cash=all_roles["control_center_cash"]
    contrasts={}
    for role in ("full","full_active_probe","control_center_take_all","control_far_take_all",
                 "real_transfer_full","real_transfer_full_active_probe"):
        contrasts[role+"_vs_cash"]=(role,"control_center_cash")
    for role in ("mandatory","mandatory_active_probe"):
        contrasts[role+"_vs_first"]=(role,role+"_first_only")
    for role in ("real_transfer_mandatory","real_transfer_mandatory_active_probe"):
        tpl=all_roles[role].template.iloc[0]
        contrasts[role+"_vs_first"]=(role,"control_"+tpl+"_first_only")
    for t in ("center","far"):
        for m in ("first_loss","two_losses","structural","rest_damaged_side"):
            contrasts["control_"+t+"_"+m+"_vs_take_all"]=("control_"+t+"_"+m,"control_"+t+"_take_all")
    for role in ("full","full_active_probe","mandatory","mandatory_active_probe"):
        if role+"_no_retire" in all_roles:
            contrasts[role+"_vs_no_retire"]=(role,role+"_no_retire")
    result={}
    for name,(curr,ref) in contrasts.items():
        x=all_roles[curr]; y=all_roles[ref]
        if not x.index.equals(y.index) or not x.index.equals(cash.index):
            raise ValueError("Misaligned paired slot grid")
        both=(x.known==1)&(y.known==1)
        diff=(x.banked_net-y.banked_net).where(both)
        penalty=x.banked_net-y.banked_net-x.risk*(x.known==0)+y.risk*(y.known==0)
        result[name]=pd.DataFrame(dict(delta=diff,penalty=penalty,
                                       drawdown=(x.drawdown-y.drawdown).where(both),
                                       compared=both,
                                       trade_count=x.fills-y.fills))
    return result


def quality(ceil):
    rows=[]
    for keys,g in ceil.groupby(["world","cost","template"]):
        masks={"all_slots":np.ones(len(g),bool),"eligible":g.eligible,"entire_tape":g.eligible&g.support_complete,
               "partial_tape":g.eligible&~g.support_complete}
        for scope,mask in masks.items():
            d=g[mask]
            rows.append(dict(world=keys[0],cost=keys[1],template=keys[2],scope=scope,slots=len(d),
                             dates=d.date.nunique(),raw_signals=int(d.signal_count.sum()),admitted=int(d.admitted.sum()),
                             resolved_candidates=int(d.resolved_candidates.sum()),
                             slots_with_signal=int((d.admitted>0).sum()),
                             slots_2_signals=int((d.admitted>=2).sum()),
                             slots_with_positive=int((d.feasible_positive_count>=1).sum()),
                             slots_with_2_positive=int((d.feasible_positive_count>=2).sum()),
                             slots_with_3_positive=int((d.feasible_positive_count>=3).sum()),
                             slots_with_4_positive=int((d.feasible_positive_count>=4).sum()),
                             ceiling_usd=float(d.feasible_hindsight_net.sum())))
    return pd.DataFrame(rows)


def report(base,out):
    learn=base/"learning"
    _=json.loads((learn/"receipt.json").read_text())
    protocol=json.loads((learn/"protocol.json").read_text())
    all_accounts=[];all_ceiling=[];all_folds=[]
    for w in protocol["worlds"]:
        folder=learn/"worlds"/w
        all_accounts.append(pd.read_parquet(folder/"evaluation_accounts.parquet"))
        all_ceiling.append(pd.read_parquet(folder/"evaluation_ceiling.parquet"))
        all_folds.append(pd.read_csv(folder/"development_folds.csv").assign(world=w))
    accounts=pd.concat(all_accounts,ignore_index=True);ceil=pd.concat(all_ceiling,ignore_index=True)
    folds=pd.concat(all_folds,ignore_index=True)
    summaries=[];daily=[];paired={};effects=[];null=[]
    sort_by=["world","cost","role"]
    for keys,a in accounts.groupby(sort_by,sort=False):
        summaries.append(dict(zip(sort_by,keys))|summary(a))
        if keys[0]=="real":
            for date,d in a.groupby("date",sort=False):
                k=d[d.known==1]
                daily.append(dict(world=keys[0],cost=keys[1],role=keys[2],date=date,scheduled=len(d),
                                  unknown=len(d)-len(k),banked_net_known=k.banked_net.sum(),
                                  fills=int(d.fills.sum()),max_intraday_drawdown=day_dd(d)))
    for (w,cost),a in accounts.groupby(["world","cost"]):
        paired[w,cost]=pairs(a)
        for contrast,df in paired[w,cost].items():
            by=df.groupby(level=0).mean(numeric_only=True)
            for metric in ("delta","penalty","drawdown","trade_count"):
                dates=resampled_days(len(by),CFG["bootstrap"]["samples"],CFG["bootstrap"]["block_days"])
                mean,lo,hi=interval(by[[metric]].to_numpy().T,dates)
                effects.append(dict(world=w,cost=cost,contrast=contrast,metric=metric,
                                    known_slots=int(df[metric].notna().sum()),dates=len(by),
                                    effect=mean,lo=lo,hi=hi))
    for cost in ("base","stress"):
        ref=paired["real",cost]
        for name,d in ref.items():
            for b in CFG["null_blocks"]:
                ww=[f"b{b:03d}_s{s:03d}" for s in CFG["seeds"]]
                if not all(name in paired[w,cost] for w in ww): continue
                for metric in ("delta","drawdown"):
                    daily_d=[];ns=[]
                    for w in ww:
                        s=d[metric]-paired[w,cost][name][metric]
                        daily_d.append(s.groupby(level=0).mean().to_numpy());ns.append(int(s.notna().sum()))
                    panel=np.vstack(daily_d)
                    ix=resampled_days(panel.shape[1],CFG["bootstrap"]["samples"],CFG["bootstrap"]["block_days"])
                    si=seeded("rotation-null-seeds",name,b).integers(0,len(ww),size=(len(ix),len(ww)))
                    mean,lo,hi=interval(panel,ix,si)
                    null.append(dict(cost=cost,contrast=name,metric=metric,block_s=b,worlds=len(ww),
                                     common_slots_min=min(ns),common_slots_max=max(ns),
                                     real_minus_null=mean,lo=lo,hi=hi))
    real=accounts[accounts.world=="real"]
    by_size=[]
    for keys,a in real[real.role.isin(["mandatory","full","full_active_probe","mandatory_active_probe",
                                        "control_center_take_all","control_far_take_all","control_center_structural","control_far_structural"])].groupby(
                                            ["cost","role","minutes","budget"]):
        by_size.append(dict(zip(["cost","role","minutes","budget"],keys))|summary(a))
    balances=real[real.cost=="base"].groupby(["role","reason"]).size().rename("games").reset_index()
    q=quality(ceil)
    out.mkdir(parents=True,exist_ok=True)
    data={"account_summary":pd.DataFrame(summaries),"real_per_date":pd.DataFrame(daily),
          "paired_contrasts":pd.DataFrame(effects),"market_minus_null":pd.DataFrame(null),
          "real_by_duration_and_budget":pd.DataFrame(by_size),"oracle_coverage":q,
          "real_termination":balances,"rolling_pre_march":folds}
    hashes={}
    for name,df in data.items():
        name=name+".csv";df.to_csv(out/name,index=False);hashes[name]=sha256(out/name)
    write_json(out/"receipt.json",dict(status="COMPLETE",source=sha256(learn/"receipt.json"),
                                      code=sha256(Path(__file__)),hashes=hashes))


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("base",type=Path);a.add_argument("out",type=Path)
    args=a.parse_args();report(args.base,args.out)
