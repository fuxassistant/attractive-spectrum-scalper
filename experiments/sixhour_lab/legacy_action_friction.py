"""Forecast each of four executable GC adjustments, then use their known expected cost in the action comparison."""
import argparse
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from .legacy import RESULT
from .legacy_gc import DEST
from .legacy_native_margin import run as native


SAVE=DEST/"action_friction"
SIDES=("sell1","sell2","buy1","buy2")


def make():
    SAVE.mkdir(exist_ok=True)
    d=pd.read_parquet(DEST/"schedule.parquet").sort_values("available_ms").reset_index(drop=True)
    book=RESULT.parents[1]/"sixhour_exit/legacy_depth/schedule_depth.parquet"
    gb=pd.read_parquet(book,columns=["available_ms","buy_vwap_2","sell_vwap_2","buy_known","sell_known"])
    d=d.merge(gb,on="available_ms",validate="one_to_one")
    d["mid"]=(d.dec_ask+d.dec_bid)*.5
    d["half"]=(d.dec_ask-d.dec_bid)*.5
    d["hour"]=d.available_ms.mod(86400000)//3600000
    d["spread_bin"]=np.rint(d.half*20).clip(1,12)
    d["week"]=pd.to_datetime(d.day).dt.to_period("W").dt.start_time
    d["mature"]=d.available_ms+100
    known=d.dec_seg.ge(0)&d.dec_seg.eq(d.fill_seg)
    output=d[["available_ms"]].copy()
    quality=[]
    history=[]
    for side in SIDES:
        buy=side.startswith("buy")
        count=int(side[-1])
        quantity=d.dec_asize if buy else d.dec_bsize
        # A participant knows whether the displayed first level covers the intended quantity at T.
        d["thin"]=(quantity<count).astype(int)
        if count==1:
            fill=d.fill_ask if buy else d.fill_bid
            ok=known
        else:
            fill=d.buy_vwap_2 if buy else d.sell_vwap_2
            ok=known&(d.buy_known if buy else d.sell_known)
        d["actual"]=(fill-d.mid).where(ok)*(1 if buy else -1)
        d["excess"]=d.actual-d.half
        past_cost=d.half.to_numpy(copy=True)
        measured=d.half.to_numpy(copy=True)
        for week,g in d.groupby("week"):
            cut=week.value//1000000
            h=d[(d.mature<cut)&(d.mature>=cut-56*86400000)&d.actual.notna()]
            if h.day.nunique()<10:
                continue
            assert h.mature.max()<g.available_ms.min()
            past_cost[g.index]=h.actual.mean()
            # Price improvement and slippage are both preserved. Estimates are independently shrunk
            # by depth/spread/hour for each side and quantity. Do not treat future quotes as features.
            global_x=h.excess.mean()
            groups=h.groupby(["thin","spread_bin","hour"]).excess.agg(["sum","count"])
            val=(groups["sum"]+50*global_x)/(groups["count"]+50)
            ix=pd.MultiIndex.from_frame(g[["thin","spread_bin","hour"]])
            correction=val.reindex(ix).fillna(global_x).to_numpy()
            measured[g.index]=np.maximum(0.,g.half+correction)
            history.append(dict(week=week,side=side,train_rows=len(h),latest_maturity=h.mature.max(),cutoff=cut,
                                first_usable=g.available_ms.min()))
        for mode,val in (("visible",d.half.to_numpy()),("past",past_cost),("depth",measured)):
            output[mode+"__"+side]=val
            output["adjust_"+mode+"__"+side]=val-.225
            for tag,lo,hi in (("train","2025-10-01","2026-03-31"),("spring","2026-04-01","2026-05-31"),
                              ("summer","2026-06-01","2026-09-01"),("sep","2026-09-02","2026-09-10")):
                for thin in ("all","top_too_small"):
                    mask=d.day.between(lo,hi)&d.actual.notna()&np.isfinite(val)
                    if thin!="all":
                        mask&=quantity<count
                    if not mask.any():
                        continue
                    obs=d.actual[mask].to_numpy()
                    pred=val[mask]
                    quality.append(dict(period=tag,side=side,mode=mode,cohort=thin,n=mask.sum(),actual=obs.mean(),
                              predicted=pred.mean(),mae=np.abs(obs-pred).mean(),mse=np.mean((obs-pred)**2)))
    output.to_parquet(SAVE/"causal_costs.parquet",index=False)
    pd.DataFrame(history).to_csv(SAVE/"maturity.csv",index=False)
    pd.DataFrame(quality).to_csv(SAVE/"accuracy.csv",index=False)


def evaluate(keys,due):
    for key in keys:
        native(31,.225,due,depth_path=RESULT.parents[1]/"sixhour_exit/legacy_depth/schedule_depth.parquet",
               tag="separate_action_cost",source_key=key,account_mode="spell_clock",action_price_file=SAVE/"causal_costs.parquet")
    rows=[]
    support=pd.read_parquet(RESULT/"seed31_oneway0.1/realized_days.parquet",columns=["day","model"])
    expected=pd.DatetimeIndex(support.loc[support.model=="enriched_adaptive","day"].unique()).sort_values()
    for key in keys:
        file=DEST/key/"separate_action_cost_days.csv"
        if not file.is_file():
            continue
        g=pd.read_csv(file,parse_dates=["day"])
        for period,start,stop in (("all","2025-10-01","2026-09-10"),("summer","2026-06-01","2026-09-01"),
                                    ("sep","2026-09-02","2026-09-10")):
            days=expected[(expected>=start)&(expected<=stop)]
            controls=["no_margin","fixed_0225","visible","past","depth","adjust_visible","adjust_past","adjust_depth"]
            pivot=g.pivot(index="day",columns="arm",values="net").reindex(index=days,columns=controls)
            paired=pivot.notna().all(1)
            w=pivot.where(paired,axis=0).groupby(days.to_period("W"))
            week=w.sum().where(w.count().eq(w.size(),axis=0)).dropna()
            for label in controls:
                v=pivot[label].where(paired)
                orders=g[g.arm==label].set_index("day").orders.reindex(days)[paired]
                rows.append(dict(key=key,period=period,mode=label,expected=len(days),paired=paired.sum(),
                    net=v.sum(),known_weeks=len(week),median_week=week[label].median() if len(week) else np.nan,
                    median_day=v.median(),green_days=(v>0).sum(),activity=(orders>=2).sum(),orders=orders.sum()))
    pd.DataFrame(rows).to_csv(SAVE/"paired_economics.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--until",required=True)
    args=p.parse_args()
    if not (SAVE/"causal_costs.parquet").exists():
        make()
    evaluate(["delayedfeed_seed31_oneway0.225","delayedfeed_seed73_oneway0.225","feecontext_seed31_oneway0.225",
              "feecontext_seed73_oneway0.225","feecapcontrol_seed31_oneway0.225"],datetime.fromisoformat(args.until))
