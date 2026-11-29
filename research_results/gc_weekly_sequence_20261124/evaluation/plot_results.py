"""Weekly held-forward trajectories for the two main encoders on a single frozen account."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ledger import HERE


def load(name,kind,variant):
    rows=pd.read_parquet(HERE/f"{name}_{kind}.parquet")
    rows=rows[(rows.account=="common")&rows.week.str.match(r"^\d{4}-\d{2}-\d{2}$")&rows.variant.eq(variant)].copy()
    rows["week"]=pd.to_datetime(rows.week)
    return rows.sort_values("week")


def main():
    fig,axs=plt.subplots(2,2,figsize=(13.4,7.0),layout="constrained")
    styles=[("lstm","base","LSTM","#167965"),("mamba","mamba_core","Mamba-2","#914a87")]
    for family,variant,legend,color in styles:
        metric=load(family+"_primary","teachers",variant)
        money=load(family+"_primary","economics",variant)
        side=money[money.rule.eq("side50")]
        for ax,head,title in [(axs[0,0],"direction15","1. Сторона первого хода на 4 USD/oz"),
                              (axs[0,1],"break15","2. Встречный кирпич до 15 минут")]:
            h=metric[metric["head"].eq(head)]
            assert len(h)==44
            ax.plot(h.week,h.auc,color=color,alpha=.19,lw=.9)
            ax.plot(h.week,h.auc.rolling(4,min_periods=1).mean(),color=color,lw=2,label=legend)
            ax.set_title(title,loc="left")
        axs[1,0].plot(side.week,side.net.cumsum(),label=legend,color=color,lw=2)
        y=(side["weighted_side_accuracy"]-side["breakeven_weighted_accuracy"])*100
        axs[1,1].plot(side.week,y.rolling(4,min_periods=1).mean(),label=legend,color=color,lw=2)
    b=load("baseline","economics","control")
    base=b[b.rule.eq("mechanical")]
    axs[1,0].plot(base.week,base.net.cumsum(),label="механика",c="#6c737b",ls="--",lw=1.2)
    axs[1,0].set(ylabel="Сумма известных закрытий, USD/oz")
    axs[1,0].set_title("3. Денежный результат с начала проверки",loc="left")
    axs[1,1].set(ylabel="Разность, процентные пункты")
    axs[1,1].set_title("4. Денежная точность сверх порога окупаемости",loc="left")
    for a in axs[0]:
        a.axhline(.5,lw=1,ls="--",color="#55575b")
        a.set(ylabel="ROC AUC")
    axs[1,1].axhline(0,c="#55575b",ls="--",lw=1)
    for ax in axs.ravel():
        ax.grid(axis="y",linewidth=.7,alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m.%y"))
        ax.legend(fontsize=8,frameon=False,loc="best")
    fig.suptitle("GC · 44 недельные проверки после первого месяца обучения",fontsize=16,fontweight="bold")
    fig.supxlabel("Основная очередь, один слот. На 1, 2 и 4 — среднее за последние четыре недели. Последняя неделя включает два дня.",fontsize=9)
    fig.savefig(HERE/"weekly_learning.png",dpi=150)
    plt.close(fig)


if __name__=="__main__": main()
