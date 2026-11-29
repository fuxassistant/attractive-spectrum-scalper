import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .study import OUT,design,ridge,week_interval,CUT


def run():
    f=pd.read_parquet(OUT/"known_states.parquet").query("stage=='leave'").merge(
        pd.read_parquet(OUT/"magnitudes.parquet"),on="id",validate="one_to_one")
    train=f.split.eq("train")&(f.deadline+100_000_000<CUT)
    rows=[]
    common_rows=[]
    for horizon in (5,15,30,60):
        y=f["room"+str(horizon)]
        local=ridge(design(f,"local"),y,train)
        advantage=f["edge"+str(horizon)]
        predicted_edge=ridge(design(f,"local"),advantage,train)
        for split in ("cal","test"):
            supported=f.split.eq(split)&f.room60.notna()&y.notna()
            common_rows.append(dict(split=split,horizon=horizon,origins=supported.sum(),
                size_rank=y[supported].corr(pd.Series(local,index=y.index)[supported],method="spearman"),
                side_rank=advantage[supported].corr(pd.Series(predicted_edge,index=y.index)[supported],method="spearman")))
        for name,p in [("train_median",np.repeat(y[train].median(),len(f))),
                       ("range5_only",ridge(f[["range5"]],y,train)),
                       ("range5_30",ridge(f[["range5","range30"]],y,train))]:
            for split in ("cal","test"):
                take=f.split.eq(split)&y.notna()
                truth=y[take]
                ref=np.abs(truth-p[take]); mae=np.abs(truth-local[take])
                daily=pd.Series((ref-mae).to_numpy(),index=f.day[take]).groupby(level=0).mean()
                lo,hi,_=week_interval(daily)
                rows.append(dict(split=split,horizon=horizon,reference=name,n=take.sum(),reference_mae=ref.mean(),
                            local_mae=mae.mean(),daily_gain=daily.mean(),lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(OUT/"room_controls.csv",index=False)
    pd.DataFrame(common_rows).to_csv(OUT/"same_origin_horizons.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        run()
