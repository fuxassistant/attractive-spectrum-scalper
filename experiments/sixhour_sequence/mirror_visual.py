"""The same four initial blind examples with both equal-distance boundaries revealed."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .dataset import OUT,NS
from .visual import cases
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at


def run():
    f=pd.read_parquet(OUT/"mirror_paths.parquet").set_index("origin")
    fig,axes=plt.subplots(2,2,figsize=(11,6.6),layout="constrained")
    records=[]
    for ax,r in zip(axes.flat,cases().itertuples()):
        v=f.loc[r.id]
        raw,t,b,a,seg=tape(r.day)
        i=index_at(raw,t,seg,r.signal);last=t.searchsorted(r.deadline_ns,"left")
        ix=np.arange(i,last)
        ok=seg[ix]==seg[i]
        if not ok.all():ix=ix[:np.flatnonzero(~ok)[0]]
        x=(np.maximum(t[ix],r.signal)-r.signal)/60/NS
        move=r.side*((b[ix]+a[ix])/20-v.mid)
        center=abs(v.center-v.mid)
        ax.axhspan(center-.5,center+.5,color="#72b597",alpha=.30,label="Исходный POI")
        ax.axhspan(-center-.5,-center+.5,color="#dbab65",alpha=.34,label="Равноудалённая сторона")
        ax.plot(x,move,color="#36556c",lw=.72)
        ax.axhline(0,color="#777",lw=.75,ls=":")
        times=[]
        for sign,color in [(1,"#207a52"),(-1,"#b87c28")]:
            h=np.flatnonzero(np.abs(move-sign*center)<=.5+1e-8)
            when=float(x[h[0]]) if len(h) else np.nan
            times.append(when)
            if len(h):ax.scatter([when],[move[h[0]]],s=37,color=color,zorder=4)
        direction="покупка к POI" if r.side==1 else "продажа к POI"
        ax.set_title(f"{r.day} · {direction}\nСтоп 4: к POI {v.pnl4:+.2f}, от POI {v.away_pnl4:+.2f}",
                     loc="left",fontsize=10)
        ax.set_xlabel("Минуты от сигнала",fontsize=8);ax.set_ylabel("USD/oz в сторону POI",fontsize=8)
        ax.grid(alpha=.12);ax.spines[["right","top"]].set_visible(False)
        records.append(dict(day=r.day,id=r.id,minutes_to_poi=times[0],minutes_to_mirror=times[1],
                            toward_pnl4=v.pnl4,away_pnl4=v.away_pnl4))
    axes[0,0].legend(fontsize=8,loc="best")
    fig.suptitle("Какую из двух одинаково далёких областей цена посещает первой",fontsize=15,fontweight="bold")
    fig.savefig(OUT/"mirror_four_weeks.png",dpi=145);plt.close(fig)
    pd.DataFrame(records).to_csv(OUT/"mirror_four_weeks.csv",index=False)


if __name__=="__main__":run()
