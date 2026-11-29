"""Separate quoted expected expense, realized expense and the extra action advantage required."""
import argparse
from datetime import datetime,timezone
import json
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .legacy import RESULT,SCRATCH
from .legacy_gc import upstream
from .legacy_turnover import replay
from .legacy_native_margin import run as native


def run(seed,due,key):
    folder=RESULT/key
    while not (folder/"metrics.csv").is_file() and datetime.now(timezone.utc)<due:
        time.sleep(25)
    if not (folder/"metrics.csv").is_file():
        return
    import torch
    data=upstream(key)
    from poi_strategy.learner import ActionValue,embeddings,head_arrays
    norm=json.loads((SCRATCH/key/"normalizer.json").read_text())
    names=data.manifest["feature_names"]
    assert names[-1]=="expected_one_way_cost_level" and norm["mean"][-1]==0. and norm["std"][-1]==1.
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model=ActionValue(names,range(len(names)),data.manifest["ordered_visit_features"],
                      np.array(norm["mean"],np.float32),np.array(norm["std"],np.float32)).to(device).eval()
    states={(cost,real,margin):(10000.,0) for cost in (.2,.225,.25) for real in (.2,.225,.25) for margin in (0.,1.)}
    rows=[]
    probes=[]
    for w in sorted((SCRATCH/key/"weeks").iterdir()):
        t=pd.read_parquet(w/"enriched_adaptive_decisions.parquet",columns=["available_ms"]).available_ms.to_numpy()
        ids=data.time.searchsorted(t)
        assert np.array_equal(data.time[ids],t)
        x=np.array(data.X[ids],copy=True)
        model.load_state_dict(torch.load(w/"adaptive.pt",map_location=device,weights_only=True))
        head=head_arrays(model)
        grouped=pd.to_datetime(t,unit="ms").normalize()
        heads=[]
        for cost in (.2,.225,.25):
            x[:,-1]=round((cost-.225)/.025,6)
            e=embeddings(model,SimpleNamespace(X=x),np.arange(len(x)))
            with torch.no_grad():
                emb=torch.tensor(e,device=device)
                pos=torch.zeros(len(e),device=device)
                q=model.account_q(emb,pos,torch.full_like(pos,10000.),10000.).cpu().numpy()
                heads.append(q[:,[0,2]]-q[:,1:2])
            for real in (.2,.225,.25):
                for margin in (0.,1.):
                    tag=cost,real,margin
                    eq,pos=states[tag]
                    for day in grouped.unique():
                        group=np.flatnonzero(grouped==day)
                        use=ids[group]
                        raw=tuple(v[use] for v in (data.close,data.fill,data.next_close,data.fill_contiguous,data.eligible,data.phase))
                        eq,pos,pnl,opens,qty,_=replay(e[group],*raw,*head,eq,pos,10000.,real,100.,2.,10000.,margin,False)
                        rows.append(dict(day=day,week=w.name,signal_cost=cost,actual_cost=real,gate=margin,
                                         net=pnl.sum(),orders=opens.sum(),sides=qty.sum()))
                    states[tag]=eq,pos
        a,b,c=heads
        eligible=data.eligible[ids]
        for j,side in enumerate(("short","long")):
            change=(c[:,j]-a[:,j])[eligible]
            probes.append(dict(week=w.name,side=side,n=len(change),decreased=(change<-1e-7).sum(),
                               increasing=(change>1e-7).sum(),average=change.mean(),median=np.median(change),
                               monotone_checks=((a[:,j]>=b[:,j]) & (b[:,j]>=c[:,j]))[eligible].sum()))
    raw=pd.DataFrame(rows)
    raw.to_parquet(folder/"fee_response_days.parquet",index=False)
    pd.DataFrame(probes).to_csv(folder/"fee_response_probes.csv",index=False)
    weeks=pd.read_csv(folder/"weekly_results.csv")
    eligible=set(weeks.loc[(weeks.policy=="enriched_adaptive")&weeks.full_calendar_week,"week"])
    summary=[]
    for tags,g in raw.groupby(["signal_cost","actual_cost","gate"]):
        w=g[g.week.isin(eligible)].groupby("week").net.sum()
        assert len(w)==87
        summary.append(dict(signal_cost=tags[0],actual_cost=tags[1],gate=tags[2],net=g.net.sum(),
                  median_week=w.median(),green=(w>0).sum(),worst=w.min(),orders=g.orders.sum(),
                  active_dates=(g.orders>=2).sum(),without_best3=g.net.sum()-g.net.nlargest(3).sum()))
    pd.DataFrame(summary).to_csv(folder/"fee_response_scores.csv",index=False)
    depth=RESULT.parents[1]/"sixhour_exit/legacy_depth/schedule_depth.parquet"
    for tag,signal in (("low",.20),("high",.25),("current_halfspread","quote")):
        native(seed,.225,due,depth_path=depth,tag="expected_fee_"+tag,source_key=key,account_mode="spell_clock",fee_signal=signal)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--until",required=True)
    p.add_argument("--seed",type=int,required=True)
    a=p.parse_args()
    run(a.seed,datetime.fromisoformat(a.until),f"feecontext_seed{a.seed}_oneway0.225")
