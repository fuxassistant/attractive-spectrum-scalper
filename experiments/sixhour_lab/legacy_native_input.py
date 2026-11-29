"""Run the old spot GRU after its dataset ends using only the selected GCZ6 quote stream."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .legacy import RESULT,SCRATCH
from .legacy_gc import day_tape,upstream
from .legacy_actor_gc import native
from .weekly import scores
from experiments.small_take_player.inputs import book


ROOT=RESULT/"native_input"
WORK=SCRATCH/"native_input"
NS=1000000000


def get_bars(day,source):
    dest=WORK/(day+".parquet")
    if dest.exists():
        return pd.read_parquet(dest)
    q=book(day)
    t=q.available_ns.to_numpy()
    b=q.bid_nano.to_numpy()/NS
    a=q.ask_nano.to_numpy()/NS
    mid=(a+b)/2
    valid=q.valid.to_numpy()&(b>0)&(a>b)&(q.bid_size.to_numpy()>0)&(q.ask_size.to_numpy()>0)
    ep=q.epoch.to_numpy()
    breaks=np.r_[True,(np.diff(t)>15*NS)|(ep[:-1]!=ep[1:])|(valid[:-1]!=valid[1:])]
    seg=np.where(valid,breaks.cumsum(),-1)
    floor=int(pd.Timestamp(day,tz="UTC").value)
    begins=floor+np.arange(1440)*60*NS
    ends=begins+60*NS
    left=t.searchsorted(begins,side="right")-1
    right=t.searchsorted(ends,side="left")-1
    l=np.maximum(0,left)
    r=np.maximum(0,right)
    ok=(left>=0)&(ends<=t[-1])&(begins>=int(source["selection_available_ns"]))
    ok&=(seg[l]>=0)&(seg[l]==seg[r])&(begins-t[l]<=15*NS)&(ends-t[r]<=15*NS)
    rows=[]
    for i in np.flatnonzero(ok):
        path=mid[l[i]:r[i]+1]
        rows.append(dict(timestamp_ms=begins[i]//1000000,open=path[0],low=path.min(),
            high=path.max(),close=path[-1],tick_volume=np.count_nonzero(np.diff(path))))
    result=pd.DataFrame(rows)
    result.to_parquet(dest,index=False)
    return result


def prepare():
    ROOT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True)
    from experiments.adaptive_poi_route.build import catalog
    history=catalog()
    history.update({r["date"]:r for r in json.loads((RESULT.parents[1]/"sixhour_forward/inputs/contract_census.json").read_text())})
    records={d:r for d,r in history.items() if r["symbol"]=="GCZ6"}
    if (ROOT/"inputs.parquet").is_file() and (ROOT/"execution.parquet").is_file():
        return
    days=sorted(records)
    with ThreadPoolExecutor(2) as pool:
        pieces=list(pool.map(lambda d:get_bars(d,records[d]),days))
    raw=pd.concat(pieces,ignore_index=True)
    if not raw.timestamp_ms.is_monotonic_increasing or not raw.timestamp_ms.is_unique:
        raise ValueError("GC quote bars not ordered")
    rep=WORK/"repr"
    # Initialize sibling modules and the permitted Numba cache before importing its builder.
    d=upstream()
    from market_repr.build import Builder
    from poi_strategy.cache import BASE,line_features
    from poi_strategy.enrichment import build_poi_features
    from poi_strategy.external import build_external
    if not (rep/"manifest.json").exists():
        src=WORK/"GCZ6.csv"
        raw.to_csv(src,index=False)
        Builder(src,rep).run()
    f=pd.concat([pd.read_parquet(p) for p in sorted((rep/"lines").glob("*.parquet"))],ignore_index=True)
    core,cn=line_features(f)
    poi,pn,_=build_poi_features(f[BASE],rep)
    all_clk=f.available_ms.to_numpy()
    use=all_clk%180000==0
    ix=np.flatnonzero(use)
    times=all_clk[ix]
    cfg=json.loads((RESULT/"seed31_oneway0.1/run_contract.json").read_text())["config"]
    ext,en,receipts=build_external(times,cfg["external"])
    y=core[ix,cn.index("price_return6_atr")]
    fac=ext[:,[en.index(f"external_{n}_return6") for n in ("fx","metals","equity","energy")]].astype(float)
    additional=[]
    for name,cols in (("all",[0,1,2,3]),("nonmetal",[0,2,3])):
        beta=np.array(d.manifest["expected_reaction"][name]["coefficients"])
        expected=beta[0]+fac[:,cols]@beta[1:]
        additional.extend([expected,y-expected])
        en.extend([f"external_expected_{name}_return6_atr",f"external_residual_{name}_return6_atr"])
    names=cn+pn+en
    assert names==d.manifest["feature_names"]
    x=pd.DataFrame(np.column_stack([core[ix],poi[ix],ext,*additional]).astype(np.float32),columns=names)
    x.insert(0,"available_ms",times)
    clock=pd.to_datetime(times,unit="ms",utc=True)
    x["day"]=clock.strftime("%Y-%m-%d")
    phase=f.target_phase.to_numpy()[ix].copy()
    ny=clock.tz_convert("America/New_York")
    minute=ny.hour*60+ny.minute
    phase[(minute>=16*60+57)&(minute<17*60)]=0
    x["phase"]=phase
    x["eligible"]=f.target_eligible.to_numpy(bool)[ix]&(phase>0)
    utc=f.timestamp_ms.to_numpy()//86400000
    first=np.maximum.accumulate(np.where(np.r_[True,np.diff(utc)!=0],np.arange(len(f)),0))
    close=f.close.to_numpy()
    atr=f.atr_prior20.to_numpy()
    x["correct_day_change"]=np.divide(close[ix]-close[first[ix]],atr[ix],out=np.full(len(ix),np.nan),where=atr[ix]>0)
    mask=(phase>0)|np.r_[False,phase[:-1]>0]
    x=x[mask].reset_index(drop=True)
    x.to_parquet(ROOT/"inputs.parquet",index=False)
    def slice_day(pair):
        day,g=pair
        return day_tape(day,records[day],g.available_ms.to_numpy())
    with ThreadPoolExecutor(2) as pool:
        cash=pd.concat(pool.map(slice_day,x.groupby("day",sort=True)),ignore_index=True)
    cash.to_parquet(ROOT/"execution.parquet",index=False)
    ref=pd.read_parquet(RESULT/"gc_transfer/schedule.parquet")
    common=cash.merge(ref,on="available_ms",suffixes=("_a","_b"))
    for c in ("dec_bid","dec_ask","fill_bid","fill_ask","fill_seg"):
        assert np.allclose(common[c+"_a"],common[c+"_b"],rtol=0,atol=1e-8,equal_nan=True)
    pd.DataFrame(dict(day=days,complete_minutes=[len(f) for f in pieces])).to_csv(ROOT/"coverage.csv",index=False)
    manifest=dict(contract="GCZ6",dates=days,minutes=len(raw),decisions=len(x),paired_native_clocks=len(common),
        source_bar="GC L1 received mid OHLC on continuous completed UTC minutes; tick_volume counts mid changes",
        train_fit=False,external_receipts=receipts,feature_names=names,cutoff="2026-09-10",
        post_dates=[date for date in days if date>"2026-09-10"],
        spot_data_last_ms=int(d.time[-1]),source_repr=str(rep))
    (ROOT/"manifest.json").write_text(json.dumps(manifest,indent=2))


def evaluate(key):
    target=ROOT/key
    target.mkdir(exist_ok=True)
    if (target/"scores.csv").exists():
        return
    d=upstream(key)
    import torch
    from poi_strategy.learner import ActionValue,embeddings,head_arrays
    names=d.manifest["feature_names"]
    raw_path=SCRATCH/key
    norm=json.loads((raw_path/"normalizer.json").read_text())
    model=ActionValue(names,range(len(names)),d.manifest["ordered_visit_features"],
        np.array(norm["mean"],np.float32),np.array(norm["std"],np.float32))
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model=model.to(device).eval()
    f=pd.read_parquet(ROOT/"inputs.parquet").merge(pd.read_parquet(ROOT/"execution.parquet").drop(
        columns=["day","symbol"]),on="available_ms",validate="one_to_one")
    strict_releases=key.startswith(("delayedfeed_","feecontext_","feecapcontrol_"))
    if strict_releases or key.startswith(("correctday_","cautious_")):
        f["day_prefix_change_atr"]=f.correct_day_change
    if strict_releases:
        from poi_strategy.external import build_external
        cfg=json.loads((RESULT/key/"run_contract.json").read_text())["config"]
        ext,en,_=build_external(f.available_ms.to_numpy()-100,cfg["external"])
        fac=ext[:,[en.index(f"external_{g}_return6") for g in ("fx","metals","equity","energy")]].astype(float)
        f[en]=ext
        for tag,cols in (("all",[0,1,2,3]),("nonmetal",[0,2,3])):
            beta=d.manifest["expected_reaction"][tag]["coefficients"]
            expected=beta[0]+fac[:,cols]@np.asarray(beta[1:])
            f[f"external_expected_{tag}_return6_atr"]=expected.astype(np.float32)
            f[f"external_residual_{tag}_return6_atr"]=(f.price_return6_atr-expected).astype(np.float32)
    if "expected_one_way_cost_level" in names:
        f["expected_one_way_cost_level"]=0.  # Central training scenario, 0.225 USD per side.
    external=[index for index,name in enumerate(names) if name.startswith("external_")]
    assert len(external)==36
    weeks=pd.read_csv(RESULT/key/"weekly_results.csv").query("policy=='enriched_adaptive'").sort_values("start_ms")
    marks=weeks.start_ms.to_numpy()
    out=[]
    for day,g in f.groupby("day",sort=True):
        t=g.available_ms.to_numpy()
        k=marks.searchsorted(t[0],side="right")-1
        w=weeks.iloc[k]
        model.load_state_dict(torch.load(raw_path/"weeks"/w.week/"adaptive.pt",weights_only=True,map_location=device))
        native_x=g[names].to_numpy(np.float32)
        i=np.asarray(d.time).searchsorted(t)
        i=np.clip(i,0,len(d.time)-1)
        match=d.time[i]==t
        quote=tuple(g[n].to_numpy() for n in ("dec_bid","dec_ask","fill_bid","fill_ask","dec_seg","fill_seg","fill_bsize","fill_asize"))
        # Paired controls are defined only on dates where every native decision
        # row exists in the original spot representation.
        variants={"native":native_x,"native_no_external":native_x.copy()}
        variants["native_no_external"][:,external]=np.nan
        if match.all():
            spot=np.array(d.X[i],copy=True)
            variants["spot"]=spot
            geo=spot.copy()
            geo[:,88:179]=native_x[:,88:179]
            variants["native_poi_on_spot"]=geo
        for variant,x in variants.items():
            enc=embeddings(model,SimpleNamespace(X=x),np.arange(len(x)))
            head=head_arrays(model)
            for m in (0.,1.):
                # Fixed one-unit contract. Each direct reversal first becomes
                # flat and can open in the other direction only at a later M3.
                pnl,orders,qty,breaks,thin,stale,spread,_=native(enc,*quote,g.eligible.to_numpy(),
                    g.phase.to_numpy(),*head,10000.,10000.,100.,2.,m,.225,False,None,None,True)
                out.append(dict(day=day,variant=variant,margin=m,week_checkpoint=w.week,training_cutoff=w.start_ms,
                    net=pnl if not(breaks or thin) else np.nan,top=pnl,orders=orders,turnover=qty,
                    held_breaks=breaks,thin=thin,stale=stale,half_spread=spread,steps=len(t),
                    external_coverage=np.isfinite(x[:,external]).mean(),
                    has_session_close=bool(g.phase.iloc[-1]==0),paired_spot_clocks=match.sum()))
    daily=pd.DataFrame(out)
    daily.to_csv(target/"days.csv",index=False)
    stats=[]
    for (variant,m),z in daily.groupby(["variant","margin"]):
        for split,left,right in (("pre","2026-07-01","2026-09-09"),("after","2026-09-11","2026-09-25")):
            g=z[z.day.between(left,right)].set_index("day")
            if g.empty:
                continue
            g.index=pd.to_datetime(g.index)
            for coverage,col in (("strict","net"),("stated_gap_policy","top")):
                stats.append(dict(variant=variant,margin=m,split=split,coverage=coverage,
                                  **scores(g[col],g.orders)))
    pd.DataFrame(stats).to_csv(target/"scores.csv",index=False)
    print(key,"native-only features",len(daily),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--until",required=True)
    arg=p.parse_args()
    due=datetime.fromisoformat(arg.until)
    prepare()
    for name in ("seed31_oneway0.1","seed31_oneway0.225","correctday_seed31_oneway0.225","seed73_oneway0.225"):
        while not (RESULT/name/"metrics.csv").is_file() and datetime.now(timezone.utc)<due:
            time.sleep(30)
        if datetime.now(timezone.utc)<due:
            evaluate(name)
