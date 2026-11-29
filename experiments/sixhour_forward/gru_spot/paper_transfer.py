"""Transfer the 218/234-field WFV policies to the same native spot book and balance."""
import argparse
import json
from itertools import combinations

import numpy as np
import pandas as pd

from experiments.sixhour_lab.legacy import RESULT, SCRATCH
from experiments.sixhour_lab.legacy_gc import upstream
from .actor import run_native
from .contexts import BOOK_FIELDS, weekly_context
from .market import DEST, WEEKS, commands
from .threshold_audit import med_bounds


OUT=DEST/"paper_transfer"


def audit_inputs(data,base,ix,ledger):
    names=data.manifest["feature_names"]
    base_names=base.manifest["feature_names"]
    assert names[:len(base_names)]==base_names
    np.testing.assert_array_equal(data.time[ix],base.time[ix])
    np.testing.assert_array_equal(data.X[ix,:len(base_names)],base.X[ix])
    t=data.time[ix]
    prices=np.asarray(base.close[ix])
    atr=np.asarray(base.atr[ix])
    above=np.asarray(base.X[ix,base_names.index("poi_above_distance_atr")])
    below=np.asarray(base.X[ix,base_names.index("poi_below_distance_atr")])
    up=np.where(np.isfinite(above),above,np.inf)
    down=np.where(np.isfinite(below),below,np.inf)
    expected={"price_over_prior_atr":prices/atr,"current_bb_momentum_side":base.mechanical_side[ix],
              "current_nearest_poi_side":np.where(up<down,1,np.where(down<up,-1,0))}
    ages={}
    for family,hist in ledger.groupby("family"):
        past=hist.sort_values(["mature","exit"],kind="stable")
        mature=past.mature.to_numpy()
        idx=np.searchsorted(mature,t,side="left")-1
        for lag,term in ((0,"last"),(1,"previous")):
            selected=idx-lag
            age=t-mature[np.maximum(selected,0)]
            ok=(selected>=0)&(age>=1)&(age<=5*86400*1000)
            ages[(family,term)]=age[ok]
            for name in ("side","payout_atr","adverse_atr","minutes"):
                expected[f"paper_{family}_{term}_{name}"]=np.where(ok,past[name].to_numpy()[np.maximum(selected,0)],np.nan)
    for col in names[len(base_names):]:
        np.testing.assert_array_equal(data.X[ix,names.index(col)],np.asarray(expected[col],np.float32))
    return ages


def run(family,seed=31):
    name=f"{family}_seed{seed}_oneway0.225"
    path=OUT/name
    path.mkdir(exist_ok=True,parents=True)
    base=upstream("correctday")
    if family=="delayedfeed":
        from .feature_families import external
        from .day_feature import compare as compare_feature
        data=upstream(name)
        times=commands("enriched_adaptive",SCRATCH/name).available_ms.to_numpy()
        ix=np.searchsorted(data.time,times)
        np.testing.assert_array_equal(base.time[ix],times)
        np.testing.assert_array_equal(data.time[ix],times)
        np.testing.assert_array_equal(base.X[ix,:179],data.X[ix,:179])
        names=data.manifest["feature_names"]
        assert names==base.manifest["feature_names"]
        receipt=data.manifest["foreign_publication_delay"]
        assert receipt["receipt_lag_ms"]==100 and receipt["latest_fit_ms"]<receipt["cutoff"]<int(times.min())
        ext,masks=external(data,ix,data.X[ix,names.index("price_return6_atr")],100)
        checks=[compare_feature(n,data.X[ix,names.index(n)],v) for n,v in ext.items()]
        pd.DataFrame(checks).to_csv(path/"external_checks.csv",index=False)
        pd.DataFrame(masks).to_csv(path/"external_masks.csv",index=False)
        assert len(checks)==36 and all(q["mask_disagreements"]==q["outside_float32_tolerance"]==0 for q in checks),checks
    else:
        ledger=pd.read_parquet(RESULT/"mechanical_mature_history.parquet")
        assert (ledger.end_ms>ledger.start_ms).all() and (ledger.mature>ledger.end_ms).all()
    from poi_strategy.replay import run_replay
    records=[]
    actions=[]
    parity=[]
    observed_ages=[]
    balance={}
    for data,cfg,week,g,ids,emb,head in weekly_context(.225,seed,source_dir=SCRATCH/name,cache_dir=SCRATCH/family/"cache"):
        if family!="delayedfeed":
            ages=audit_inputs(data,base,ids,ledger)
            observed_ages.extend([(week,tag,tok,float(a.min()),float(np.median(a)),len(a)) for (tag,tok),a in ages.items() if len(a)])
        for day,part in g.groupby("day"):
            sel=part.index.to_numpy()
            ix=ids[sel]
            args=[np.asarray(v[ix]) for v in (data.close,data.fill,data.next_close,data.fill_contiguous,data.eligible,data.phase,data.mechanical_side)]
            start=part.equity_before.iloc[0]
            ref,eq,pos=run_replay(emb[sel],*args,*head,start,0,cfg.initial_equity,1.,.225,cfg.max_leverage,cfg.minimum_equity,0)
            diff=int((ref[:,1]!=part.position.to_numpy()).sum())
            err=eq-start-part.net_delta.sum()
            assert diff==0 and abs(err)<1e-6 and pos==0,(name,day,diff,err)
            parity.append(dict(week=week,day=day,clocks=len(ix),action_errors=diff,cash_error=err))
            args_native=(emb[sel],part[BOOK_FIELDS].to_numpy(float),data.eligible[ix],data.phase[ix],data.fill_contiguous[ix],*head)
            spell="2026-07-27" if day<"2026-08-31" else "2026-08-31"
            for anchor in ("daily_10000","spell_10000"):
                for rule,k in (("unmodified",-1.),("fixed_0225",.225)):
                    key=(spell,rule)
                    cash=10000. if anchor=="daily_10000" else balance.get(key,10000.)
                    net=np.nan
                    units=entries=0
                    trades=np.full(len(ix),9,np.int8)
                    if np.isfinite(cash):
                        net,units,entries,_,_,_,trades=run_native(*args_native,cash,cfg.initial_equity,cfg.minimum_equity,cfg.max_leverage,.25,k)
                    if anchor=="spell_10000":
                        balance[key]=cash+net
                    records.append(dict(model=name,week=week,day=day,anchor=anchor,rule=rule,start_equity=cash,
                        net=net,turnover=units,entries=entries,clocks=(trades!=9).sum()))
                    actions.append(pd.DataFrame(dict(week=week,day=day,anchor=anchor,rule=rule,available_ms=part.available_ms,
                        position=pd.array([None if v==9 else int(v) for v in trades],dtype="Int8"))))
    pd.DataFrame(parity).to_csv(path/"archival_parity.csv",index=False)
    if observed_ages:
        pd.DataFrame(observed_ages,columns=["week","family","history_position","minimum_age_ms","median_age_ms","known"]).to_csv(
            path/"input_times.csv",index=False)
    (path/"input_receipt.json").write_text(json.dumps(dict(base=len(base.manifest["feature_names"]),inputs=data.manifest["feature_names"],
        added=data.manifest["feature_names"][len(base.manifest["feature_names"]):],checked_clock_count=sum(x["clocks"] for x in parity),
        method=("179 fields bitwise equal to corrected, 36 reconstructed from eight raw delayed feeds." if family=="delayedfeed" else
                "Float32 exact including masks against corrected base, current raw facts and strictly past maturity ledger.")),indent=2))
    pd.DataFrame(records).to_csv(path/"daily.csv",index=False)
    pd.concat(actions,ignore_index=True).to_parquet(path/"actions.parquet",index=False,compression="zstd")


def compare():
    results=[]
    folders=sorted(OUT.glob("*/daily.csv"))
    seeds={31}
    for path in folders:
        seeds.add(int(path.parent.name.split("_seed")[1].split("_")[0]))
    baselines=[f"{prefix}_seed{seed}_oneway0.225" for seed in sorted(seeds) for prefix in ("exact","correctday")]
    for tag in baselines:
        f=DEST/"hysteresis"/tag
        if not (f/"continuous_daily.csv").exists():continue
        for anchor,filename,original in (("daily_10000","actor_daily.csv","start_10000"),("spell_10000","continuous_daily.csv","spell_start_10000")):
            d=pd.read_csv(f/filename).query("rt==0.25 and rule in ['fixed_0225','unmodified']")
            d=d[d.anchor.eq(original)].assign(anchor=anchor,model=tag).rename(columns={"spot":"net"})
            results.append(d[["model","anchor","rule","week","day","net","turnover","entries"]])
    for p in folders:
        results.append(pd.read_csv(p))
    d=pd.concat(results,ignore_index=True)
    d.to_csv(OUT/"scenarios.csv",index=False)
    dates=pd.read_csv(DEST/"fixed_daily.csv").query("model=='enriched_adaptive'")
    reference=set(dates.loc[dates.spot_rt_0.notna(),"day"])
    rows=[]
    for (anchor,rule),panel in d.groupby(["anchor","rule"]):
        models=panel.model.unique()
        for subset,part in (("all20",panel),("initial16",panel[panel.day.isin(reference)])):
            for count in (1,2,len(models)):
                for selected in combinations(models,count):
                    g=part[part.model.isin(selected)].pivot(index=["week","day"],columns="model",values="net").dropna()
                    dates_set=set(g.index.get_level_values("day"))
                    for model in selected:
                        s=g[model]
                        w=s.groupby(level=0).agg(["size","sum"])
                        weekly=w.loc[w["size"].eq(5),"sum"]
                        low,high=med_bounds(weekly,4)
                        metrics=part[part.model.eq(model)&part.day.isin(dates_set)]
                        rows.append(dict(scope=subset,anchor=anchor,rule=rule,joint_models="|".join(selected),model=model,
                            known_days=len(s),net=s.sum(min_count=1),positive_days=s.gt(1e-8).sum(),median_day=s.median(),
                            turnover=metrics.turnover.sum(),entries=metrics.entries.sum(),weeks=len(weekly),
                            calendar_median_low=low,calendar_median_high=high,without_best=s.sum(min_count=1)-s.max()))
    pd.DataFrame(rows).drop_duplicates().to_csv(OUT/"comparison.csv",index=False)
    source_period(d.model.unique(),reference)


def source_period(models,reference):
    offsets=pd.to_datetime(WEEKS)-pd.Timestamp(WEEKS[0])
    rows=[]
    for tag in models:
        path=RESULT/tag.removeprefix("exact_")
        if not (path/"turnover_days.parquet").exists():continue
        source=pd.read_parquet(path/"turnover_days.parquet").query("fee==0.225 and arm in ['parent','all_1']")
        full=pd.read_csv(path/"weekly_results.csv").query("policy=='enriched_adaptive' and full_calendar_week")
        for arm,g in source.groupby("arm"):
            w=g[g.week.isin(full.week)].groupby("week").pnl.sum()
            w.index=pd.to_datetime(w.index)
            subset=g[g.week.isin(WEEKS)]
            h=subset.pnl.sum()
            lattice=[w.loc[first+offsets].sum() for first in w.index if (first+offsets).isin(w.index).all()]
            rows.append(dict(model=tag,arm=arm,all20=h,same16=subset.loc[subset.day.isin(reference),"pnl"].sum(),
                median_week=subset.groupby("week").pnl.sum().median(),positive=subset.pnl.gt(0).sum(),
                full_weeks=len(w),matched_shapes=len(lattice),shapes_at_or_below=int((np.asarray(lattice)<=h+1e-8).sum())))
    pd.DataFrame(rows).to_csv(OUT/"source_candle_weeks.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("family",choices=["paperhistory","paperstate","paperratio","delayedfeed"])
    parser.add_argument("--seed",type=int,default=31)
    options=parser.parse_args()
    run(options.family,options.seed)
    compare()
