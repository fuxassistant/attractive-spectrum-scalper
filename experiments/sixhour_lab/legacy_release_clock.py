"""Test whether same-timestamp foreign M3 closes are essential to the original strategy."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .legacy import RESULT,SCRATCH
from .legacy_gc import upstream
from .legacy_turnover import replay


def aligned(data):
    dest=RESULT/"external_release_delay.parquet"
    if dest.is_file():
        return pd.read_parquet(dest)
    from poi_strategy.external import SYMBOLS,source_features
    ids=np.flatnonzero(data.valid & data.train_candidate & (data.time>=pd.Timestamp("2025-01-01",tz="UTC").value//1000000))
    t=data.time[ids]
    folder=Path(json.loads((RESULT/"seed31_oneway0.1/run_contract.json").read_text())["config"]["external"])
    name=data.manifest["feature_names"]
    delay={}
    for lag in (0,100):
        delay[lag]={}
    for family,spec in SYMBOLS.items():
        totals={lag:np.zeros((len(t),6)) for lag in delay}
        counts={lag:np.zeros((len(t),6)) for lag in delay}
        ages={lag:np.zeros(len(t)) for lag in delay}
        for filename,orientation in spec:
            raw=pd.read_csv(folder/filename,usecols=["timestamp_ms","close"])
            raw=raw[raw.timestamp_ms>=t.min()-10*86400000]
            ts=raw.timestamp_ms.to_numpy()
            p=raw.close.to_numpy()
            values=source_features(ts,p)
            values[:,0]*=orientation
            values[:,5]*=orientation
            available=ts+180000
            for lag in delay:
                i=available.searchsorted(t-lag,"right")-1
                j=np.maximum(i,0)
                age=t-lag-available[j]
                ok=(i>=0)&(age<=180000)
                v=values[j]
                good=ok[:,None]&np.isfinite(v)
                totals[lag]+=np.where(good,v,0.)
                counts[lag]+=good
                ages[lag]=np.maximum(ages[lag],np.where(ok,age/60000.,0.))
        for lag in delay:
            avg=np.divide(totals[lag],counts[lag],out=np.full_like(counts[lag],np.nan),where=counts[lag]>0)
            for j,suffix in enumerate(("return6","activity6","compression60","compression240","torsion12","position60")):
                delay[lag][f"external_{family}_{suffix}"]=avg[:,j]
            delay[lag][f"external_{family}_coverage"]=counts[lag][:,0]/len(spec)
            delay[lag][f"external_{family}_age_minutes"]=ages[lag]
    y=data.X[ids,name.index("price_return6_atr")]
    for lag,cols in delay.items():
        for label,groups in (("all",("fx","metals","equity","energy")),("nonmetal",("fx","equity","energy"))):
            beta=data.manifest["expected_reaction"][label]["coefficients"]
            z=np.column_stack([cols[f"external_{g}_return6"].astype(np.float32) for g in groups])
            v=beta[0]+z@np.array(beta[1:])
            cols[f"external_expected_{label}_return6_atr"]=v
            cols[f"external_residual_{label}_return6_atr"]=y-v
    names=name[179:215]
    original=np.column_stack([delay[0][k] for k in names]).astype(np.float32)
    actual=data.X[np.ix_(ids,np.arange(179,215))]
    ok=np.isclose(original,actual,atol=4e-5,rtol=1e-5,equal_nan=True)
    # Verify the recomputation on each field, allowing the numerical tolerance
    # already used by the prequential representation replay.
    report=dict(rows=len(t),baseline_mismatches=int((~ok).sum()),columns={n:int((~ok[:,j]).sum()) for j,n in enumerate(names)})
    (RESULT/"external_release_check.json").write_text(json.dumps(report,indent=2))
    assert ok.all(),report
    f=pd.DataFrame({n:delay[100][n].astype(np.float32) for n in names})
    f.insert(0,"available_ms",t)
    f.to_parquet(dest,index=False)
    return f


def run(key,tape):
    import torch
    data=upstream(key)
    from poi_strategy.learner import ActionValue,embeddings,head_arrays
    root=SCRATCH/key
    out=RESULT/key
    if (out/"publication_clock.csv").is_file():
        return
    costs=[.225]
    fields=data.manifest["feature_names"]
    norm=json.loads((root/"normalizer.json").read_text())
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    net=ActionValue(fields,range(len(fields)),data.manifest["ordered_visit_features"],
        np.array(norm["mean"],np.float32),np.array(norm["std"],np.float32)).to(device).eval()
    arms=[(regime,m,fee) for regime in ("archived","external_delayed_100ms") for m in (0.,1.) for fee in costs]
    states={k:(10000.,0) for k in arms}
    rows=[]
    for p in sorted((root/"weeks").iterdir()):
        if not p.is_dir():
            continue
        ref=pd.read_parquet(p/"enriched_adaptive_decisions.parquet",columns=["available_ms"])
        t=ref.available_ms.to_numpy()
        ix=data.time.searchsorted(t)
        match=tape.available_ms.searchsorted(t)
        assert np.array_equal(tape.available_ms.to_numpy()[match],t)
        net.load_state_dict(torch.load(p/"adaptive.pt",map_location=device,weights_only=True))
        head=head_arrays(net)
        x=np.array(data.X[ix],copy=True)
        orig=embeddings(net,SimpleNamespace(X=x),np.arange(len(x)))
        x[:,179:215]=tape.iloc[match,1:].to_numpy(np.float32)
        late=embeddings(net,SimpleNamespace(X=x),np.arange(len(x)))
        args=tuple(np.asarray(z[ix]) for z in (data.close,data.fill,data.next_close,
                                                data.fill_contiguous,data.eligible,data.phase))
        dtt=pd.to_datetime(t,unit="ms").normalize()
        for name,m,fee in arms:
            eq,pos=states[name,m,fee]
            eq,pos,pnl,opens,qty,_=replay(orig if name=="archived" else late,*args,*head,eq,pos,10000.,
                                              fee,100.,2.,10000.,m,False)
            states[name,m,fee]=eq,pos
            z=pd.DataFrame(dict(date=dtt,pnl=pnl,opens=opens,qty=qty)).groupby("date").sum()
            rows.extend(dict(day=date,week=p.name,clock=name,margin=m,cost=fee,pnl=r.pnl,opens=r.opens,
                             qty=r.qty) for date,r in z.iterrows())
    d=pd.DataFrame(rows)
    d.to_parquet(out/"publication_days.parquet",index=False)
    full=set(pd.read_csv(out/"weekly_results.csv").query("policy=='enriched_adaptive' and full_calendar_week").week)
    results=[]
    for key,g in d.groupby(["clock","margin","cost"]):
        w=g[g.week.isin(full)].groupby("week").pnl.sum()
        results.append(dict(clock=key[0],margin=key[1],cost=key[2],total=g.pnl.sum(),median=w.median(),
            positive=(w>0).sum(),weeks=len(w),orders=g.opens.sum(),two=(g.opens>=2).sum(),
            worst_day=g.pnl.min(),without_best3=g.pnl.sum()-g.pnl.nlargest(3).sum()))
    pd.DataFrame(results).to_csv(out/"publication_clock.csv",index=False)
    print(key,"publication clock complete",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--until",required=True)
    due=datetime.fromisoformat(p.parse_args().until)
    ready=aligned(upstream())
    for key in ("seed31_oneway0.1","seed31_oneway0.225","correctday_seed31_oneway0.225"):
        if datetime.now(timezone.utc)<due:
            run(key,ready)
