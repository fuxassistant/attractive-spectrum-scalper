"""Two illustrative paths using the same named price references; descriptive comparison."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from . import context
from .engine import OUT

def run():
    a=pd.read_parquet(OUT/"anchors.parquet")
    q=a[a.eligible & (a.pair=="0|1") & (a.date>="2026-08-27")]
    replay=pd.read_parquet(OUT/"outcomes.parquet").query("rule=='center22'").set_index("anchor_ns")
    first=q[q.activity.eq(1)].iloc[0]
    fail=q[q.activity.eq(0)&q.break_side.ne(0)&q.date.ne(first.date)].copy()
    second=fail.loc[(fail.width_ticks-first.width_ticks).abs().idxmin()]
    fig,axs=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for ax,r,title in zip(axs,[first,second],["Полный оборот до пробоя","Пробой до полного оборота"]):
        d=context.load_day(r.date)
        i=int(r.row_idx)
        n=int(r.observed_seconds)
        if r.break_side==0:
            n=min(n,540)
        mid=d["mid"][i:i+n];dt=np.arange(len(mid))
        ax.fill_between(dt,d["bid"][i:i+n],d["ask"][i:i+n],color="#9ab9ce",alpha=.45,label="Bid–ask")
        ax.plot(dt,mid,color="#223c54",label="Середина котировки")
        ax.axhline(r.lower,color="#308466",lw=1.4,label="B: VWAP 5 мин − σ")
        ax.axhline(r.upper,color="#9c4c32",lw=1.4,label="C: VWAP 5 мин")
        ax.axhline((r.upper+r.lower)/2,color="#969898",ls=":",label="Центр коридора")
        ax.set_title(title+"\n"+str(pd.Timestamp(r.anchor_ns,unit="ns",tz="UTC"))[:19]+" UTC",fontsize=10)
        ax.set_xlabel("Секунды от фиксации B и C");ax.set_ylabel("USD/oz")
        ax.ticklabel_format(style="plain",axis="y",useOffset=False)
        ax.legend(fontsize=8)
    fig.savefig(OUT/"same_landmarks.png",dpi=150)
    plt.close(fig)
if __name__=="__main__": run()
