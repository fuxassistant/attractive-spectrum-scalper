"""Describe stage-specific frequencies and standardized differences on common geometry."""
import numpy as np
import pandas as pd

from .events import MIN, OUT

STAGES = [
    ("arrival","origin","approach_status","TOUCH","MISS"),
    ("pass","touch","depart_status","PASS","BOUNCE"),
    ("return","depart","return_status","RETURN","NO_RETURN"),
    ("loss","return","hold_status","FAIL","HOLD"),
]


def bands(x):
    return pd.cut(x,[-np.inf,3.,5.,8.,np.inf],labels=False)


def standardized(group):
    if group.empty:
        return 0,np.nan
    counts = group.groupby(["distance_band","time_band","flag"]).outcome.agg(["sum","size"]).unstack()
    if True not in counts["size"] or False not in counts["size"]:
        return 0, np.nan
    counts = counts[counts["size"].min(axis=1,skipna=False).ge(5)]
    weight = counts["size"].min(axis=1)
    if weight.empty:
        return 0,np.nan
    avg = counts["sum"]/counts["size"]
    return int(weight.sum()), np.average(avg[True]-avg[False],weights=weight)


def raw_interval(group, dates):
    if not len(group):
        return np.nan,np.nan,np.nan
    week = pd.to_datetime(group.day).dt.to_period("W-SUN").dt.start_time
    weeks = np.sort(pd.to_datetime(dates).dt.to_period("W-SUN").dt.start_time.unique())
    arrays = []
    for flag in (True,False):
        one = group[group.flag==flag]
        ag = one.outcome.groupby(week.loc[one.index]).agg(["sum","count"]).reindex(weeks,fill_value=0)
        arrays.append(ag.to_numpy())
    if any(a[:,1].sum()==0 for a in arrays) or len(weeks)<2:
        return np.nan,np.nan,np.nan
    rng = np.random.default_rng(20261128)
    starts = rng.integers(len(weeks),size=(2000,(len(weeks)+1)//2))
    idx = ((starts[:,:,None]+np.arange(2))%len(weeks)).reshape(2000,-1)[:,:len(weeks)]
    samples = []
    for a in arrays:
        count = a[idx].sum(axis=1)
        samples.append(np.divide(count[:,0],count[:,1],out=np.full(len(count),np.nan),where=count[:,1]>0))
    lo,hi = np.nanquantile(samples[0]-samples[1],[.025,.975])
    return arrays[0][:,0].sum()/arrays[0][:,1].sum()-arrays[1][:,0].sum()/arrays[1][:,1].sum(),lo,hi


def run():
    x = pd.read_parquet(OUT/"enriched.parquet")
    profiles, tests, placebo = [], [], []
    for stage,at,col,success,opp in STAGES:
        eligible = x[x[at+"_ns"]>=0].copy()
        eligible["outcome"] = eligible[col].map({success:1.,opp:0.})
        eligible["minutes_left"] = (eligible.deadline_ns-eligible[at+"_ns"])/MIN
        eligible["distance_band"] = bands(eligible.distance)
        eligible["time_band"] = pd.cut(eligible.minutes_left,[0,10,30,60,120,np.inf],
                                       include_lowest=True,labels=False)
        approach = "approach_5m" if at=="origin" else at+"_approach_5m"
        eligible["last_5m"] = np.select([eligible[approach]>0,eligible[approach]<0,eligible[approach]==0],
                                           ["toward","away","flat"],default="missing")
        eligible["visits"] = pd.cut(eligible.prior_60m_visits,[-1,0,1,np.inf],labels=["zero","one","multiple"])
        eligible["dates_of_origin"] = np.where(eligible.prior_days>=2,"repeated","single")
        eligible["first_exit"] = eligible.depart_status.where(eligible.depart_ns.le(eligible[at+"_ns"]),"pending")
        # Toward the POI at origin/after departure, through the POI at first contact/return.
        direction = eligible.side if at in ("origin","touch") else -eligible.depart_side
        sma_gap, vwap_gap = (eligible[at+"_"+line+"_gap_usd"]*direction for line in ("sma20","vwap20"))
        sma_slope,vwap_slope = (eligible[at+"_"+line+"_slope5_usd"]*direction for line in ("sma20","vwap20"))
        signals = pd.concat([sma_gap,vwap_gap,sma_slope,vwap_slope],axis=1)
        eligible["averages"] = np.select([signals.isna().any(axis=1),signals.gt(0).all(axis=1),signals.lt(0).all(axis=1)],
            ["missing","toward_or_through","opposing"],default="mixed")
        for (split,bank), g in eligible.groupby(["split","bank"]):
            for name in ["kind","last_5m","visits","dates_of_origin","averages","first_exit","phase","distance_band","time_band"]:
                for val, part in g.groupby(name,observed=True):
                    o = part.outcome
                    profiles.append(dict(stage=stage,split=split,bank=bank,feature=name,value=val,
                        eligible=len(part),known=o.count(),success=int(o.sum()),rate=o.mean(),days=part.day.nunique()))
            contrasts = [("toward_vs_away","last_5m",["toward"],["away"]),
                         ("multiple_visits_vs_zero","visits",["multiple"],["zero"]),
                         ("repeated_dates_vs_single","dates_of_origin",["repeated"],["single"]),
                         ("dwell_vs_high_low","kind",["dwell"],["high","low"]),
                         ("trend_agrees_vs_opposes","averages",["toward_or_through"],["opposing"]),
                         ("pass_vs_bounce","first_exit",["PASS"],["BOUNCE"])]
            for label,name,pos,neg in contrasts:
                part = g[g[name].isin(pos+neg)&g.outcome.notna()].copy()
                part["flag"] = part[name].isin(pos)
                support,diff = standardized(part)
                raw,lo,hi = raw_interval(part,g.day)
                tests.append(dict(stage=stage,split=split,bank=bank,contrast=label,
                      available=len(part),paired_weight=support,adjusted_diff=diff,
                      raw_diff=raw,raw_low=lo,raw_high=hi))
        # Pair same dated observer clock and side, distinct centers within one dollar.
        for split,g in eligible.groupby("split"):
            keys=["day","origin_ns","side"]
            pair=g[g.bank=="clock"].merge(g[g.bank=="shift"],on=keys, suffixes=("","_shift"),validate="one_to_one")
            gap=(pair.center-pair.center_shift).abs()
            for name,part in [("identical",pair[gap==0]),("different_within_1",pair[(gap>0)&(gap<=1.)])]:
                diff=(part.outcome-part.outcome_shift).dropna()
                placebo.append(dict(stage=stage,split=split,group=name,count=len(diff),rate_diff=diff.mean()))
    pd.DataFrame(profiles).to_csv(OUT/"profiles.csv",index=False)
    pd.DataFrame(tests).to_csv(OUT/"profile_contrasts.csv",index=False)
    pd.DataFrame(placebo).to_csv(OUT/"paired_levels.csv",index=False)


if __name__=="__main__":
    run()
