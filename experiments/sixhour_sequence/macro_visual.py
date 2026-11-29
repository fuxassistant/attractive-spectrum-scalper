"""Show each scheduled release's 10-second price range beside its temporal placebos."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .dataset import OUT
from .macro_schedule import DISCOVERY


def run():
    q=pd.read_csv(OUT/"macro_market_paired_dates.csv")
    d=q[(q.control=="same_clock_week")&(q.period=="after")&(q.span==10)]
    fig,axes=plt.subplots(1,2,figsize=(12.,7.6),sharey=True,layout="constrained")
    colors={"FOMC":"#5d4c94","Employment Situation":"#287870"}
    for ax,metric,name in zip(axes,["midrange","max_spread"],["Амплитуда midpoint","Максимальный спред"]):
        g=d[d.metric.eq(metric)].sort_values("source_day").reset_index(drop=True)
        y=np.arange(len(g))
        ax.hlines(y,np.minimum(g.actual,g.placebo),np.maximum(g.actual,g.placebo),color="#abb2b5",lw=1)
        for fam,clr in colors.items():
            m=g.family.eq(fam)
            ax.scatter(g.actual[m],y[m],s=41,color=clr,label=fam,zorder=3)
        ax.scatter(g.placebo,y,s=32,facecolor="white",edgecolor="#56646a",label="Медиана временных плацебо",zorder=4)
        labels=[v+(" *" if v in DISCOVERY else "") for v in g.source_day]
        ax.set_yticks(y,labels)
        ax.set_xlabel("USD за унцию")
        ax.set_title(name)
        ax.grid(axis="x",alpha=.2)
    axes[0].invert_yaxis()
    axes[1].legend(loc="lower right",fontsize=8)
    fig.suptitle("Первые 10 секунд после объявленного времени\nПлацебо в тот же час и день недели, звёздочкой отмечены две исходные потери",fontsize=13)
    fig.savefig(OUT/"macro_market.png",dpi=140)
    plt.close(fig)


if __name__=="__main__":run()
