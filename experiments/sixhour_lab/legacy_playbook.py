"""Day-scenario attribution and walk-forward decisions on the actual one-lot GC parent clocks."""
import argparse
import numpy as np
import pandas as pd

from .legacy import RESULT
from .legacy_gc import DEST,upstream
from .weekly import scores


OUT=DEST/"seed31_oneway0.225"
SPLITS=(("cal","2026-04-01","2026-05-31"),("test","2026-06-01","2026-09-01"),
        ("september","2026-09-02","2026-09-10"))
FAMILIES=("day_scenario","near_dwell","native_trend","region_phase")


def make_cases(folder=OUT):
    d=pd.read_parquet(folder/"native_management_trace.parquet").sort_values("available_ms").reset_index(drop=True)
    # Use the true (signed) day change in the research labels for the context. The paid parent used the historic field.
    data=upstream("correctday_seed31_oneway0.225")
    idx=data.time.searchsorted(d.available_ms.to_numpy())
    assert np.array_equal(data.time[idx],d.available_ms)
    needed=["day_last_high_distance_atr","day_last_low_distance_atr","day_prefix_change_atr","line_30_slope3_atr"]
    for field in needed:
        d[field]=data.X[idx,data.manifest["feature_names"].index(field)]
    flow_folder=RESULT.parents[1]/"sixhour_flow"
    paths={p.stem:p for p in (flow_folder/"events").glob("*.parquet")}
    july=flow_folder/"july03/events.parquet"
    if july.exists() and "2026-07-03" not in paths:
        paths["2026-07-03"]=july
    event=pd.concat([pd.read_parquet(p,columns=["date","decision_ns","side","unit","dwell_center","volume_center",
        "null_center","w60_efficiency","w60_signed","vw_lon","tempo","range15"]) for p in paths.values()])
    event=event.rename(columns={"date":"day","side":"brick_side"}).sort_values("decision_ns")
    d["ns"]=d.available_ms*1_000_000
    d=pd.merge_asof(d,event,by="day",left_on="ns",right_on="decision_ns",
                    tolerance=300*10**9,direction="backward",allow_exact_matches=False)
    d["mid"]=(d.dec_bid+d.dec_ask)*.5
    cases=[]
    for day,g in d.groupby("day"):
        changes=g[g.change!=0]
        records=list(changes.itertuples())
        for j,r in enumerate(records):
            if r.position==0:
                continue
            z=records[j+1] if j+1<len(records) else None
            if z is not None:
                assert z.position==0 and z.previous_position==r.position
            side=r.position
            above=r.day_last_high_distance_atr
            below=r.day_last_low_distance_atr
            region="unknown" if not np.isfinite(above+below) else (
                "above" if above<0 else "below" if below>0 else "inside")
            if region=="inside":
                day_drift=side*r.day_prefix_change_atr
                slope=side*r.line_30_slope3_atr
                scenario="unknown" if not np.isfinite(day_drift+slope) else (
                    "inside_with" if min(day_drift,slope)>0 else (
                    "inside_against" if max(day_drift,slope)<0 else "inside_mixed"))
            elif region=="unknown":
                scenario="unknown"
            else:
                scenario="extend" if (region=="above")==(side>0) else "reenter"
            def relative(center):
                if not np.isfinite(center+r.unit):
                    return "unknown"
                gap=side*(center-r.mid)
                if abs(gap)<=r.unit:
                    return "in_zone"
                return "toward" if gap>0 else "away"
            trend=side*r.brick_side*r.w60_efficiency
            trend_label="unknown" if not np.isfinite(trend) else ("with" if trend>0 else "against" if trend<0 else "flat")
            # A flat-first parent always uses one contract. Counterfactual reversal pays the opposite quoted sides.
            real=side*(z.order_price-r.order_price) if z is not None else np.nan
            if z is None:
                opposite=np.nan
            else:
                opposite=(r.fill_bid-z.fill_ask) if side>0 else (z.fill_bid-r.fill_ask)
                assert abs(real+opposite+(r.fill_ask-r.fill_bid)+(z.fill_ask-z.fill_bid))<1e-6
            cases.append(dict(day=day,signal=r.available_ms,entry=r.fill_ms,mature=z.fill_ms if z else np.nan,
                direction=side,phase=r.phase,day_scenario=scenario,region_phase=f"{region}_{r.phase}",
                near_dwell=relative(r.dwell_center),near_volume=relative(r.volume_center),near_null=relative(r.null_center),
                native_trend=trend_label,trend_efficiency=trend,signed_flow=side*r.brick_side*r.w60_signed,
                native_features_ms=r.decision_ns/1e6 if np.isfinite(r.decision_ns) else np.nan,
                elapsed_to_exit_s=(z.fill_ms-r.fill_ms)/1000. if z else np.nan,
                parent=real,opposite=opposite,wait=0.))
    f=pd.DataFrame(cases).sort_values("signal").reset_index(drop=True)
    assert (f.native_features_ms.dropna()<f.loc[f.native_features_ms.notna(),"signal"]).all()
    assert (f.loc[f.mature.notna(),"mature"]>f.loc[f.mature.notna(),"signal"]).all()
    calendar=pd.DatetimeIndex(pd.to_datetime(d.day.unique())).sort_values()
    recon=f.groupby("day").parent.agg(["sum","count","size"])
    actual=d.groupby("day").parent_day_cash.first()
    assert np.allclose(actual,recon["sum"].where(recon["count"]==recon["size"]).reindex(actual.index,
                        fill_value=0),equal_nan=True,atol=1e-6)
    f.to_parquet(folder/"playbook_cases.parquet",index=False)
    return f,calendar


def choose(past,context,value,width):
    if len(past)<30:
        return "parent"
    group=past[past[context]==value] if context else past
    if len(group)<10:
        return "parent"
    # Both choices are valued on the very same mature campaigns; a single unobserved fill drops the pair.
    x=group[["parent","opposite"]].to_numpy()
    if width=="average":
        base=past[["parent","opposite"]].mean().to_numpy()
        criterion=(x.sum(0)+20*base)/(len(x)+20)
    else:
        weeks=pd.to_datetime(past.day).dt.to_period("W").unique()
        totals=group.assign(week=pd.to_datetime(group.day).dt.to_period("W")).groupby("week")[["parent","opposite"]].sum()
        criterion=totals.reindex(weeks,fill_value=0.).median().to_numpy()
    return ("parent","opposite")[int(np.argmax(criterion))] if criterion.max()>0 else "wait"


def run(folder=OUT):
    f,cal=make_cases(folder)
    fixed=f.assign(policy="always_parent",choice="parent")
    led=[fixed, f.assign(policy="always_opposite",choice="opposite"),f.assign(policy="wait",choice="wait")]
    f["dt"]=pd.to_datetime(f.day)
    for clock in ("daily","weekly"):
        for objective in ("average","median_week"):
            for context in (None,*FAMILIES):
                copy=f.copy()
                copy["choice"]="parent"
                dates=copy.dt if clock=="daily" else copy.dt.dt.to_period("W").dt.start_time
                for stamp,group in copy.groupby(dates,sort=True):
                    cutoff=stamp.value//1000000
                    past=f[(f.mature<cutoff)&(f.signal>=cutoff-84*86400000)&f.parent.notna()&f.opposite.notna()]
                    for value,rows in ([(None,group)] if context is None else group.groupby(context)):
                        copy.loc[rows.index,"choice"]=choose(past,context,value,objective)
                copy["policy"]=f"{clock}_{objective}_{context or 'pooled'}"
                led.append(copy)
    settled=pd.concat(led,ignore_index=True)
    cols=settled[["parent","opposite","wait"]].to_numpy()
    sel=settled.choice.map({"parent":0,"opposite":1,"wait":2}).to_numpy()
    settled["pnl"]=cols[np.arange(len(cols)),sel]
    settled["opened"]=sel!=2
    settled.to_parquet(folder/"playbook_decisions.parquet",index=False)
    stats=[]
    cohorts=[]
    for split,start,end in SPLITS:
        for family in (*FAMILIES,"near_volume","near_null"):
            for value,g in f[f.day.between(start,end)].groupby(family):
                cohorts.append(dict(split=split,family=family,group=value,entries=len(g),measured=g.parent.notna().sum(),
                    days=g.day.nunique(),mean_parent=g.parent.mean(),mean_opposite=g.opposite.mean(),
                    sum_parent=g.parent.sum(min_count=1),median_parent=g.parent.median(),q10=g.parent.quantile(.10),
                    q90=g.parent.quantile(.90),winning=(g.parent.dropna()>0).mean()))
        for policy,g in settled[settled.day.between(start,end)].groupby("policy"):
            dates=cal[(cal>=start)&(cal<=end)]
            daily=g.groupby(pd.to_datetime(g.day)).pnl
            cash=daily.sum().where(daily.count()==daily.size()).reindex(dates,fill_value=0)
            opens=g.groupby(pd.to_datetime(g.day)).opened.sum().reindex(dates,fill_value=0)
            stats.append(dict(split=split,policy=policy,reverse=(g.choice=="opposite").sum(),
                **scores(cash,opens)))
    pd.DataFrame(cohorts).to_csv(folder/"playbook_cohorts.csv",index=False)
    pd.DataFrame(stats).to_csv(folder/"playbook_scores.csv",index=False)
    print("priced native parent opportunities",len(f),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--key",default=OUT.name)
    p.add_argument("--only-cases",action="store_true")
    args=p.parse_args()
    (make_cases if args.only_cases else run)(DEST/args.key)
