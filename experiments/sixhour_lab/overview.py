"""Figures for the research report. All points come from stored market replays."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .weekly import OUT,weeks


def run():
    fig,axs=plt.subplots(2,1,figsize=(10.2,7.7),layout="constrained",gridspec_kw={"height_ratios":[1.1,1]})
    x=pd.read_csv(OUT/"daily.csv",parse_dates=["day"]).set_index("day").loc["2026-06-01":"2026-09-01"]
    w=weeks(x[["q0.25_capinf","q0.25_cap4"]])
    ax=axs[0]
    idx=np.arange(len(w))
    navy="#245371";orange="#b45a2b"
    ax.bar(idx-.2,w.iloc[:,0],width=.38,color=navy,label="До касания или часового события")
    ax.bar(idx+.2,w.iloc[:,1],width=.38,color=orange,label="С защитой 4 USD")
    ax.axhline(0,color="#3c4750",lw=1)
    ax.set_xticks(idx,w.index.strftime("%d.%m"),rotation=35,ha="right")
    ax.set_ylabel("USD на унцию за неделю")
    ax.set_title("GC · одинаковый фильтр входа, разная защита",loc="left",fontweight="bold")
    ax.set_xlabel("Понедельник недели. Последняя неделя содержит 2 даты.")
    ax.set_ylim(-30,60)
    ax.legend(loc="upper left",fontsize=9,ncol=2)
    ax=axs[1]
    rates=pd.read_csv(OUT.parent/"sixhour_forward/spot/m1/scale/summary.csv")
    rates=rates[(rates.bank=="clock")&(rates.plan=="wide")]
    order=["2013_2024","2025JanSep","GC_calendar"]
    for name,label,color,move in (("dollars","Пороги в долларах",orange,-.1),("prior_median_range","Пороги в единицах прошлой волатильности",navy,.1)):
        g=rates[rates.scale==name].set_index("period").loc[order]
        pos=np.arange(3)+move
        y=(g.rate_lower+g.rate_upper)*50
        dy=(g.rate_upper-g.rate_lower)*50
        ax.errorbar(pos,y,yerr=dy,fmt="o-",color=color,capsize=6,label=label)
        for xx,yy,n in zip(pos,y,g.n):
            ax.annotate(f"{int(n):,}".replace(","," "),(xx,yy),xytext=(0,9 if move>0 else -22),
                textcoords="offset points",ha="center",fontsize=8,color=color)
    ax.set_xticks(range(3),["2013–2024","янв.–сен. 2025","окт. 2025 – сен. 2026"])
    ax.set_xlim(-.4,2.4);ax.set_ylim(32,92)
    ax.set_ylabel("Физические возвраты, %")
    ax.set_title("cTrader M1 · размер порога меняет исторический смысл возврата",loc="left",fontweight="bold")
    ax.legend(loc="upper left",fontsize=9)
    ax.set_xlabel("Цифры у точек — число сигналов. Интервал отражает неопределённость пути внутри свечи.")
    for ax in axs:
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
    fig.savefig(OUT/"weekly_and_scale.png",dpi=165)
    plt.close(fig)


if __name__=="__main__":run()
