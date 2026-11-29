"""Show achieved reach by out-of-week score and which forecast benefits from each feature family."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from train import OUT


def main():
    ranks=pd.read_csv(OUT/"skill.csv")
    curves=pd.read_csv(OUT/"time_profiles.csv")
    curves=curves[(curves.model=="map") & (curves.level==8)]
    days=["context_prior","base","reversal","timing","map"]
    short_labels=["Частоты","База","+ разворот","+ время","+ карта"]
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11.3,4.6))
    for head,label,color in [("long","Лонг +8","#007878"),("short","Шорт +8","#b95739"),
                              ("first","Первым лонг, если цель достигнута","#56658b")]:
        data=ranks[ranks["head"]==head].set_index("model").loc[days]
        ax.plot(range(len(days)),data.auc,marker="o",label=label,color=color)
    ax.set_ylabel("AUC на следующих неделях")
    ax.set_xticks(range(len(days)),short_labels,rotation=21)
    ax.axhline(.5,color="#444444",ls="--",lw=.8)
    ax.set_title("Что различает модель",loc="left")
    ax.legend(frameon=False,fontsize=8)
    for head,side,color in [("long","Лонг","#007878"),("short","Шорт","#b95739")]:
        for quartile,line,label in [(4,"-","верхняя четверть"),(1,"--","нижняя четверть")]:
            sub=curves[(curves["head"]==head)&(curves.quartile==quartile)].sort_values("horizon")
            bx.plot(sub.horizon,100*sub.actual,color=color,linestyle=line,marker="o",label=f"{side}, {label}")
    bx.set_title("Фактически достигли +8 USD/oz",loc="left")
    bx.set_xticks([5,15,30])
    bx.set_xlabel("Минуты от исполнения")
    bx.set_ylabel("Доля известных исходов, %")
    bx.legend(frameon=False,fontsize=8)
    for a in (ax,bx):
        a.grid(axis="y",alpha=.2)
        a.spines[["right","top"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT/"predictability.png",dpi=160,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()
