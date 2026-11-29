import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import pandas as pd

from .events import OUT


def run():
    distances = pd.read_csv(OUT/"distance_rates.csv").query("bank=='clock' and split=='test'")
    profiles = pd.read_csv(OUT/"profiles.csv").query("bank=='clock' and split=='test'")
    fig,(left,right) = plt.subplots(1,2,figsize=(11,4.3))
    for horizon,name,color in [("clock_result","До следующего события","#3469a4"),
                               ("ten_min","За следующие 10 минут","#a95932")]:
        group = distances[distances.horizon==horizon]
        left.plot(group.radius,100*group.known_rate,"o-",color=color,lw=2,label=name)
        for row in group.itertuples():
            offset = 7 if horizon=="clock_result" else -16
            left.annotate(f"{100*row.known_rate:.0f}%  (n={row.RETURN+row.NO_RETURN})",
                          (row.radius,100*row.known_rate),xytext=(0,offset),textcoords="offset points",
                          fontsize=8,ha="center",color=color)
    left.set(xlim=(.6,9.5),ylim=(0,100),xticks=[2,4,8],xlabel="Первый отход от центра зоны, USD/oz",
             ylabel="Вернулась в зону, %",title="Возврат после ухода")
    left.legend(frameon=False,fontsize=9,loc="lower left")
    xticks = ["Дошла\nдо зоны","Прошла при\nкасании","Вернулась\nпосле ухода","Потеряла роль\nпри ретесте"]
    for kind,name,color,offset in [("low","Минимум","#936640",-.16),("dwell","Долгая стоянка","#197d6c",0),
                                 ("high","Максимум","#63579c",.16)]:
        group=profiles[(profiles.feature=="kind") & (profiles.value==kind)].set_index("stage")
        y=[100*group.loc[s,"rate"] for s in ("arrival","pass","return","loss")]
        right.bar([j+offset for j in range(4)],y,width=.16,color=color,label=name)
    right.set(xticks=range(4),xticklabels=xticks,ylim=(0,100),ylabel="Частота среди известных исходов, %",
              title="Что меняет происхождение зоны")
    right.legend(frameon=False,fontsize=8,ncol=3,loc="upper center")
    for ax in (left,right):
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.18)
        ax.set_axisbelow(True)
    fig.suptitle("Нативные котировки GC · 1 июня — 1 сентября 2026", x=.065,ha="left",fontsize=14)
    fig.tight_layout(rect=(0,0,1,.94))
    fig.savefig(OUT/"return_profile.png",dpi=150,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    run()
