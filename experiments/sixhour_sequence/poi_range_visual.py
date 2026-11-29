"""Show a completed pair and the largest residual on the same stated range policy."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import NS
from .dataset import OUT


def run():
    ledger=pd.read_parquet(OUT/"poi_range_ledger.parquet")
    f=ledger[(ledger.stage=="initial")&(ledger.horizon=="landmark")&
             (ledger.method=="market")&(ledger.gate=="both_q75")]
    full=f[f.status.eq(2)].sort_values(["cash","signal"])
    winner=full.iloc[len(full)//2]
    single=f[f.status.eq(1)].sort_values(["cash","signal"]).iloc[0]
    raw=pd.read_parquet(OUT/"poi_range_pairs.parquet")
    source=raw[(raw.stage=="initial")&(raw.horizon=="landmark")&(raw.method=="market")].set_index("id")
    fig,axes=plt.subplots(1,2,figsize=(12.5,4.8),constrained_layout=True)
    desc=[]
    for ax,r,title in zip(axes,[winner,single],["Замкнутый цикл","Одна исполненная сторона"]):
        event=source.loc[r.id]
        signal=int(r.signal);finish=int(r.endX)
        _,t,b,a,_=tape(r.day)
        i=t.searchsorted(signal,"right")-1;j=t.searchsorted(finish,"right")
        stamps=t[i:j];mid=(a[i:j]+b[i:j])/20.
        base=mid[0]
        step=max(NS,int((finish-signal)/1000))
        groups=np.maximum(0,(stamps-signal)//step)
        cuts=np.r_[0,np.flatnonzero(np.diff(groups)!=0)+1,len(stamps)]
        times=(stamps[cuts[1:]-1]-signal)/(60*NS)
        last=mid[cuts[1:]-1]-base
        lo=np.minimum.reduceat(mid,cuts[:-1])-base
        hi=np.maximum.reduceat(mid,cuts[:-1])-base
        ax.fill_between(times,lo,hi,color="#92a8b3",alpha=.55)
        ax.plot(times,last,lw=1.,color="#365569")
        ax.axhline(event.upper-base,color="#86823e",linestyle="--",lw=1)
        ax.axhline(event.lower-base,color="#86823e",linestyle="--",lw=1)
        for stamp,px,leg,color in [(r.entry,r.opening,"Вход","#a35937"),(r.endX,r.closing,"Выход","#3b7c64")]:
            ax.scatter((int(stamp)-signal)/(60*NS),px-base,s=45,color=color,zorder=5,label=leg)
        ax.set_title(f"{title} · {r.day}\n{r.cash:+.2f} USD за унцию")
        ax.set_xlabel("Минуты от постановки диапазона")
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
        desc.append(dict(id=r.id,day=r.day,cash=r.cash,signal=signal,entry=r.entry,end=r.endX,
                         chosen="median_completed" if r.status==2 else "worst_residual"))
    axes[0].set_ylabel("Изменение относительно исходного midpoint, USD")
    axes[0].legend(frameon=False,loc="best")
    fig.suptitle("Одинаковые границы ±3 USD при высокой оценке посещения обеих\nМедианный замкнутый цикл и крупнейший убыток оставшейся позиции",fontsize=13)
    fig.savefig(OUT/"poi_range_pair_examples.png",dpi=145)
    plt.close(fig)
    pd.DataFrame(desc).to_csv(OUT/"poi_range_visual_cases.csv",index=False)


if __name__=="__main__":run()
