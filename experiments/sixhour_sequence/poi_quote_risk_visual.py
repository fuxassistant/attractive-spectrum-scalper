"""Plot the observed stress of all later POI signals at frozen, past-defined score intervals."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .dataset import OUT
from .poi_quote_risk_fit import FLOOR, TARGETS


def run():
    data=pd.read_parquet(OUT/"poi_quote_risk_predictions.parquet")
    preds=data[data.cadence.eq("frozen") & data.model.eq("main")]
    fig,axes=plt.subplots(1,2,figsize=(11.6,4.65),sharey=True,constrained_layout=True)
    stats=[]
    for ax,(stage,title) in zip(axes,[("initial","Вход после 4→2"),("touch","Первое повторное касание")]):
        rows=preds[preds.stage.eq(stage)]
        primary=rows[rows.target.eq(TARGETS[0])][["id","day","p","actual","boundary"]]
        other=rows[rows.target.eq(TARGETS[1])][["id","actual"]].rename(columns={"actual":"order"})
        current=primary.merge(other,on="id",validate="one_to_one")
        history=current[current.day.lt(FLOOR)]
        cuts=np.nanquantile(history.p,[.2,.4,.6,.8])
        tested=current[current.day.ge(FLOOR) & current.p.notna()].copy()
        tested["bucket"]=np.searchsorted(cuts,tested.p,side="right")+1
        bins=tested.groupby("bucket").agg(upper=("actual","mean"),executed=("order","mean"),
                 n=("actual","count"),orders=("order","count"),mean_p=("p","mean")).reset_index()
        stats.extend(bins.assign(stage=stage).to_dict("records"))
        ax.plot(bins.bucket,bins.upper,marker="o",color="#275b84",linewidth=2.2,label="Опасный момент в следующие 10 с")
        ax.plot(bins.bucket,bins.executed,marker="s",color="#aa512e",linewidth=2.1,label="Дорогой вход и выход через 100 мс")
        ax.plot(bins.bucket,bins.mean_p,color="#68757e",linestyle=":",label="Прогноз десятисекундного риска")
        for b in bins.itertuples():
            ax.annotate(str(b.n),(b.bucket,b.upper),xytext=(0,8),textcoords="offset points",ha="center",fontsize=8)
        ax.set_title(title)
        ax.set_xlabel("Группа по прогнозу, границы заданы до апреля")
        ax.set_xticks([1,2,3,4,5])
        ax.set_xlim(.67,5.33)
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Доля наблюдений выше прежнего 90-го процентиля")
    ylim=max(x["upper"] for x in stats)
    ylim=max(ylim,max(x["executed"] for x in stats),max(x["mean_p"] for x in stats))
    axes[0].set_ylim(0,min(1.,max(.3,ylim*1.18)))
    axes[0].legend(loc="upper left",frameon=False,fontsize=8)
    fig.suptitle("Насколько заранее виден дорогой рынок у POI\nЦифры у точек — количество наблюдений с апреля по сентябрь",fontsize=13)
    fig.savefig(OUT/"poi_quote_risk.png",dpi=150)
    plt.close(fig)
    pd.DataFrame(stats).to_csv(OUT/"poi_quote_risk_bins.csv",index=False)


if __name__=="__main__":
    run()
