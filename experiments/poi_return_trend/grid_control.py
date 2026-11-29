"""Same-clock symmetric controls for named POI, from the archived half-dollar grid."""
import numpy as np
import pandas as pd

from experiments.adaptive_poi_route.build import catalog, eligible_births, read_births
from experiments.landmark_level_routes.build import OUT as GRID
from experiments.landmark_regimes.events import week_interval
from .events import OUT


def run():
    events=pd.read_parquet(OUT/"events.parquet").query("bank=='clock'")
    births=read_births(catalog())
    result=[]
    for day,frame in events.groupby("day"):
        grid=pd.read_parquet(GRID/"grid"/(day+".parquet"))
        if grid.empty: continue
        daymap=eligible_births(day,frame.symbol.iloc[0],births)
        daymap=daymap[daymap.bank=="clock"]
        keys=["now","deadline","side","bin"]
        grid=grid.set_index(keys)[["touch","reject"]].to_dict("index")
        for e in frame.itertuples():
            center=round(e.center*2)
            levels=set(daymap.loc[daymap.published<=e.origin_ns,"bin"])
            for label,guard,first in (("unpublished_center",0,1),("disjoint_bands",2,3)):
                # Both controls have the same initial side and identical interval.
                # +/- k half-dollar ticks yields the exact mean target distance.
                for gap in range(first,21):
                    left,right=center-gap,center+gap
                    if any((p+offset) in levels for p in (left,right) for offset in range(-guard,guard+1)):
                        continue
                    key=(e.origin_ns,e.deadline_ns,e.side)
                    low,high=grid.get((*key,left)),grid.get((*key,right))
                    if low is None or high is None: continue
                    a=1 if e.approach_status=='TOUCH' else 0 if e.approach_status=='MISS' else np.nan
                    b=1 if e.depart_status=='PASS' else 0 if e.depart_status=='BOUNCE' else np.nan
                    touched=np.mean([low["touch"],high["touch"]]) if min(low["touch"],high["touch"])>=0 else np.nan
                    through=1-np.mean([low["reject"],high["reject"]]) if min(low["reject"],high["reject"])>=0 else np.nan
                    result.append(dict(event_id=e.event_id,day=day,split=e.split,kind=e.kind,
                        control=label,neighbor_gap=gap*.5,center=e.center,distance=e.distance,
                        touch=a,pass_through=b,control_touch=touched,control_pass_through=through))
                    break
    pairs=pd.DataFrame(result)
    pairs.to_parquet(OUT/"ordinary_grid_pairs.parquet",index=False)
    summaries=[]
    for scope,groups in (("all",["split","control"]),("kind",["split","control","kind"])):
        for k,g in pairs.groupby(groups):
            tags=dict(zip(groups,k))
            for outcome in ("touch","pass_through"):
                v=g.dropna(subset=[outcome,"control_"+outcome])
                delta=v[outcome]-v["control_"+outcome]
                lo,hi=week_interval(delta,v.day)
                summaries.append(dict(**tags,scope=scope,outcome=outcome,eligible_triplets=len(g),known=len(v),
                    days=v.day.nunique(),mean_named=v[outcome].mean(),mean_control=v["control_"+outcome].mean(),
                    diff=delta.mean(),low95=lo,high95=hi,gap_median=v.neighbor_gap.median()))
    pd.DataFrame(summaries).to_csv(OUT/"ordinary_grid_control.csv",index=False)


if __name__=="__main__":
    run()
