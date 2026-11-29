"""Replay the already observed Asian tape as a shadow diagnostic at London open."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from experiments.poi_return_trend.events import select_maps
from experiments.adaptive_poi_route.build import catalog,read_births,eligible_births
from experiments.adaptive_poi_route.replay import evaluate_arm
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.calendar import market_clocks
from experiments.landmark_level_routes.paths import LAT,index_at
from .build import OUT,MIN,boundaries,cycles
from .study import ridge,week_interval


def asia(day,source,births):
    midnight,london=boundaries(day)[:2]
    assert int(source["selection_available_ns"])<=london
    data=tape(day); raw,t,b,a,seg=data
    mid=(b+a)/20.
    bank=eligible_births(day,source["symbol"],births)
    bank=bank[bank.bank=="clock"]
    clocks=[s for s,_ in market_clocks(day) if midnight<=s<london]+[london]
    rows=[]
    for start,end in zip(clocks,clocks[1:]):
        origin=start+5*MIN
        horizon=min(end,london-LAT-1)
        i=index_at(raw,t,seg,origin)
        if i<0 or origin+LAT>=horizon: continue
        for pick in select_maps(bank,mid[i],origin):
            center=pick["center"]
            for j,depart,side,*_ in cycles(t,mid,seg,i,t.searchsorted(horizon),origin,center):
                stamp=max(t[j],origin)
                if stamp+LAT>=horizon: continue
                row=dict(day=day,stage="leave" if depart else "touch",signal=stamp,center=center)
                for arm,d in (("fade",-side),("push",side)):
                    target=mid[j]+d*(abs(mid[j]-center)-.5) if depart else center+d*2.
                    out=evaluate_arm(data,stamp,d,horizon,target=target,stop=None if depart else center-d*2.)
                    if out["known"]: assert out["exit_ns"]<london
                    row[arm]=out["pnl"]
                rows.append(row)
    return rows


def score(rows):
    f=pd.read_parquet(OUT/"known_states.parquet")
    daily=rows.dropna(subset=["fade","push"]).groupby(["day","stage"]).agg(
        asia_fade=("fade","mean"),asia_push=("push","mean"),n=("signal","size")).reset_index()
    f=f.groupby(["day","phase","stage","split"]).agg(later_fade=("fade","mean"),later_push=("push","mean"),
                    Asia_move=("Asia_move","first"),Asia_range=("Asia_range","first")).reset_index().merge(
                    daily,on=["stage","day"],how="left",validate="many_to_one")
    f["actual"]=f.later_fade-f.later_push
    scores=[]
    for (phase,stage),g in f.groupby(["phase","stage"]):
        g=g.reset_index(drop=True)
        train=g.split.eq("train")
        b=g.loc[train,"actual"].mean()
        models=dict(constant=np.repeat(b,len(g)),asia_price=ridge(g[["Asia_move","Asia_range"]],g.actual,train),
                    price_and_probes=ridge(g[["Asia_move","Asia_range","asia_fade","asia_push","n"]],g.actual,train),
                    repeat_asia=(g.asia_fade-g.asia_push).fillna(b).to_numpy())
        for split in ("cal","test"):
            ix=g.split.eq(split)&g.actual.notna()
            yy=g.loc[ix,"actual"]
            for name,p in models.items():
                good=(p[ix]>0)==(yy>0)
                base=(b>0)==(yy>0)
                lo,hi,_=week_interval(pd.Series((good.astype(float)-base).to_numpy(),index=g.day[ix]))
                scores.append(dict(phase=phase,stage=stage,split=split,model=name,n=ix.sum(),
                    with_observed_asia=(ix & g.n.notna()).sum(),accuracy=good.mean(),constant_accuracy=base.mean(),
                    mae=np.abs(p[ix]-yy).mean(),low=lo,hi=hi))
    pd.DataFrame(scores).to_csv(OUT/"asia_shadow_scores.csv",index=False)
    daily.to_csv(OUT/"asia_shadow_daily.csv",index=False)


def run():
    sources=catalog(); births=read_births(sources)
    with ThreadPoolExecutor(3) as pool:
        records=[r for block in pool.map(lambda d:asia(d,sources[d],births),sorted(sources)) for r in block]
    f=pd.DataFrame(records)
    f.to_parquet(OUT/"asia_shadows.parquet",index=False)
    score(f)


if __name__=="__main__":
    run()
