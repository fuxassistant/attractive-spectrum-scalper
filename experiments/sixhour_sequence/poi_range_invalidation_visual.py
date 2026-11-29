"""Reopen the same two preselected range examples with outer-boundary exits marked."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import NS
from .dataset import OUT


def run():
    picked=pd.read_csv(OUT/"poi_range_visual_cases.csv")
    raw=pd.read_parquet(OUT/"poi_range_pairs.parquet").query("stage=='initial' and method=='market' and horizon=='landmark'").set_index("id")
    decisions=pd.read_parquet(OUT/"poi_range_invalidation.parquet").query("stage=='initial' and method=='market'")
    fig,axes=plt.subplots(1,2,figsize=(12.2,4.7),constrained_layout=True)
    for ax,r in zip(axes,picked.itertuples()):
        event=raw.loc[r.id];native=tape(r.day);_,t,b,a,_=native
        center=(event.lower+event.upper)/2.
        begin=int(r.signal);done=int(r.end)
        i=t.searchsorted(begin,"right")-1;j=t.searchsorted(done,"right")
        ts=t[i:j];mid=(a[i:j]+b[i:j])/20.-center
        code=np.maximum(0,(ts-begin)//max(NS,(done-begin)//1200))
        cells=np.r_[0,np.flatnonzero(np.diff(code)!=0)+1,len(ts)]
        x=(ts[cells[1:]-1]-begin)/(60*NS)
        ax.plot(x,mid[cells[1:]-1],color="#3d5a6a",lw=1.)
        ax.fill_between(x,np.minimum.reduceat(mid,cells[:-1]),np.maximum.reduceat(mid,cells[:-1]),color="#9bb1bc",alpha=.5)
        ax.scatter((event.entry-begin)/(60*NS),event.opening-center,color="#7b513a",label="Вход",zorder=4)
        ax.scatter((event.endX-begin)/(60*NS),event.closing-center,color="#398268",label="Исходный выход",zorder=4)
        labels=[]
        for q in decisions[decisions.id.eq(r.id)].sort_values("multiple").itertuples():
            color="#bc554f" if q.multiple==1 else "#8b78ae"
            label=f"Ещё {3*q.multiple} USD"
            labels.append(f"{3*q.multiple} USD · {q.pnlX:+.2f}")
            outer=event.lower-3*q.multiple if event.side==1 else event.upper+3*q.multiple
            ax.axhline(outer-center,color=color,ls=":",lw=1)
            if q.reason=="outside":
                px=event.opening+event.side*q.pnlX
                ax.scatter((q.endX-begin)/(60*NS),px-center,color=color,marker="X",s=60,label=label,zorder=6)
        ax.set_title(f"{r.day} · исходно {event.pnlX:+.2f}\n"+", ".join(labels))
        ax.set_xlabel("Минуты от постановки пары")
        ax.grid(axis="y",alpha=.2);ax.spines[["top","right"]].set_visible(False)
        ax.legend(frameon=False,fontsize=8)
    axes[0].set_ylabel("USD от начальной середины диапазона")
    fig.suptitle("Внешняя граница может спасти остаток и закрыть будущий выигрыш\nТе же два примера, которые были выбраны до расчёта остановки",fontsize=13)
    fig.savefig(OUT/"poi_range_invalidation_examples.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":run()
