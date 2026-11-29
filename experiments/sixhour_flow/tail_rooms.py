"""How a short activity forecast changes reachable large excursions under different clocks."""
import numpy as np
import pandas as pd
from .features import OUT
from .models import partition
from .risk_paths import RISK


def run():
    cols=[side+"_"+span+"_mfe" for span in ("30s","120s","event") for side in ("with","against")]
    frames=[pd.read_parquet(p,columns=["uid",*cols]).assign(date=p.stem) for p in sorted(RISK.glob("*.parquet"))]
    p=pd.read_parquet(OUT/"micro_predictions.parquet",columns=["uid","full_swing30_day"])
    f=p.merge(pd.concat(frames),on="uid",validate="one_to_one");f["split"]=f.date.map(partition)
    th=np.quantile(f.loc[f.split=="cal","full_swing30_day"],[.25,.75])
    f["band"]=np.searchsorted(th,f.full_swing30_day);rows=[]
    for (split,band),g in f[f.split!="cal"].groupby(["split","band"]):
        for span in ("30s","120s","event"):
            pair=g[[s+"_"+span+"_mfe" for s in ("with","against")]].dropna().to_numpy();a,b=pair.T
            best=np.maximum(a,b)
            for dollars in (2.,4.,8.,12.,20.):
                hit=best>=dollars-1e-8
                rows.append(dict(split=split,band=band,span=span,dollars=dollars,n=len(best),hits=hit.sum(),any_side=hit.mean(),
                         with_brick=(a>=dollars-1e-8).mean(),against_brick=(b>=dollars-1e-8).mean(),
                         both=((a>=dollars-1e-8)&(b>=dollars-1e-8)).mean(),median=round(np.median(best),4),q90=np.quantile(best,.9)))
    pd.DataFrame(rows).to_csv(OUT/"large_room_by_clock.csv",index=False)


if __name__=="__main__":run()
