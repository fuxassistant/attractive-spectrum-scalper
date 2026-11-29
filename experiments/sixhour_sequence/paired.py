"""Paired moving-block uncertainty and return-versus-cash decomposition."""
import numpy as np
import pandas as pd

from .dataset import OUT
from .evaluate import select_account


def bootstrap_diffs(left,right):
    pair=pd.concat([left,right],axis=1).dropna().to_numpy()
    if not len(pair): return dict(n=0)
    n=len(pair); rng=np.random.default_rng(24983)
    # Within the measured period, resample contiguous pairs of observed complete weeks.
    starts=rng.integers(0,n,size=(3000,(n+1)//2))
    ix=np.stack([starts,(starts+1)%n],axis=-1).reshape(3000,-1)[:,:n]
    p=pair[ix]
    diff=np.median(p[:,:,0],axis=1)-np.median(p[:,:,1],axis=1)
    avg=(p[:,:,0]-p[:,:,1]).mean(1)
    return dict(n=n,median_left=np.median(pair[:,0]),median_right=np.median(pair[:,1]),
                diff=np.median(pair[:,0])-np.median(pair[:,1]),lo=np.quantile(diff,.025),hi=np.quantile(diff,.975),
                mean_diff=(pair[:,0]-pair[:,1]).mean(),mean_lo=np.quantile(avg,.025),mean_hi=np.quantile(avg,.975))


def compare(section):
    week=pd.read_csv(OUT/(section+"_weekly.csv"))
    week=week[week.full_calendar&week.arm.astype(str).eq("4")].copy()
    out=[]
    for (scope,split),g in week.groupby(["scope","split"]):
        pivot=g.pivot(index="week",columns=["mode","strategy","gate"],values="cash")
        for freq in ["frozen","weekly","daily"]:
            for gate in ["returned_q25","returned_q75","cap4_q25"]:
                candidate=("gru",freq,gate)
                if candidate not in pivot:continue
                for benchmark in [("gru",freq,"unfiltered"),("geometry",freq,gate),("snapshot",freq,gate),
                                  ("set",freq,gate),("gru","frozen",gate)]:
                    if benchmark not in pivot or benchmark==candidate: continue
                    out.append(dict(scope=scope,split=split,frequency=freq,gate=gate,baseline="/".join(benchmark),
                                    **bootstrap_diffs(pivot[candidate],pivot[benchmark])))
    pd.DataFrame(out).to_csv(OUT/(section+"_paired.csv"),index=False)


def components(rows,scores,dates,section):
    merged=rows.merge(scores,on=["id","n","day","signal","split"],validate="one_to_many")
    out=[]
    for (split,strategy),g in merged[merged["mode"].eq("gru")].groupby(["split","strategy"]):
        for scope in ["first","all"]:
            v=g[g.n==1] if scope=="first" else g
            for name,pick in [("all",v),("q25",v[v.returned>=v[scope+"_returned_q25"]]),
                              ("q75",v[v.returned>=v[scope+"_returned_q75"]])]:
                ledger,_=select_account(pick,dates.loc[dates.split.eq(split),"day"])
                matched=ledger.merge(v[["id","ret","pnl4","pnl_inf","kind4","remain","minutes"]],on="id",validate="one_to_one")
                for kind,h in matched.groupby(matched.ret.fillna(-1)):
                    out.append(dict(split=split,strategy=strategy,scope=scope,gate=name,returned=kind,admitted=len(h),
                                    known=h.cash.count(),cash=h.cash.sum(min_count=1),mean=h.cash.mean(),net_positive=h.cash.gt(0).sum(),
                                    stopped=h.kind4.eq(2).sum(),touched=h.kind4.eq(1).sum(),clock=h.kind4.eq(0).sum(),
                                    same_ids_uncapped=h.pnl_inf.sum(min_count=1),median_goal=h.remain.median(),median_minutes=h.minutes.median()))
    pd.DataFrame(out).to_csv(OUT/(section+"_components.csv"),index=False)


if __name__=="__main__":
    import argparse
    from .dataset import RES
    parser=argparse.ArgumentParser();parser.add_argument("section",choices=["historical","forward","forward_adaptive"])
    section=parser.parse_args().section;compare(section)
    if section=="historical":
        rows=pd.read_parquet(OUT/"rows.parquet")
        scores=pd.read_parquet(OUT/"gru_predictions.parquet")
        components(rows,scores,pd.read_csv(RES/"session_poi_profile/sessions.csv"),section)
    if section=="forward_adaptive":
        rows=pd.read_parquet(OUT/"forward_all_rows.parquet")
        scores=pd.read_parquet(OUT/"forward_adaptive_predictions.parquet")
        dates=pd.read_parquet(RES/"sixhour_forward/inputs/origin_slots.parquet",columns=["day"]).drop_duplicates().assign(split="forward")
        components(rows,scores,dates,section)
