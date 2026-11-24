"""Same-week improvement against the mechanic/session prior, across strict-label forecasts."""
from pathlib import Path
import numpy as np
import pandas as pd
from labels import HERE


def main():
    m=pd.read_csv(HERE/"metrics.csv")
    m=m[m.week.ne("all")]
    result=[]
    rng=np.random.default_rng(18237)
    starts=rng.integers(44,size=(4000,11))
    idx=((starts[:,:,None]+np.arange(4))%44).reshape(-1,44)
    for task in ["reach","direction_on_live_hits"]:
        for metric in ["auc","brier","loss"]:
            h=m[m.task.eq(task)].pivot(index="week",columns="model",values=metric)
            h.index=h.index.astype(int);h=h.sort_index()
            assert len(h)==44 and h.notna().all().all()
            for new,ref in [("live_lstm","mechanic_session"),("live_ssd","mechanic_session"),
                            ("live_lstm","old_lstm"),("live_ssd","old_ssd"),("live_lstm","live_ssd"),
                            ("live_lstm","mechanic_session_stretch"),("live_ssd","mechanic_session_stretch")]:
                signed=1 if metric=="auc" else -1
                diff=signed*(h[new]-h[ref]).to_numpy()
                lo,hi=np.quantile(diff[idx].mean(1),[.025,.975])
                result.append(dict(task=task,metric=metric,challenger=new,reference=ref,
                    mean_improvement_at_equal_weeks=diff.mean(),lo=lo,hi=hi,improved_weeks=(diff>0).sum()))
    pd.DataFrame(result).to_csv(HERE/"paired.csv",index=False)


if __name__=="__main__":main()
