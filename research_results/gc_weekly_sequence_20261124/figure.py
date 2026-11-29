"""Publication-size summary of held-forward weekly predictions on the same one-slot schedule."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.dates import MonthLocator,DateFormatter

HERE=Path(__file__).resolve().parent


def main():
    evaluation=HERE/"evaluation"
    ref=pd.read_parquet(evaluation/"baseline_economics.parquet")
    w=ref[(ref.variant=="control")&(ref.account=="common")&(ref.rule=="mechanical")&ref.week.str.match(r"^20")].sort_values("week")
    dates=pd.DatetimeIndex(pd.to_datetime(w.week))
    assert len(dates)==44
    colors={"Mamba-2":"#147377","LSTM":"#b84f27"}
    fig,axes=plt.subplots(3,1,figsize=(11.,8.3),sharex=True,gridspec_kw={"height_ratios":[1,1,1.15]})
    for title,family,variant in [("Mamba-2","mamba","mamba_core"),("LSTM","lstm","base")]:
        teacher=pd.read_parquet(evaluation/f"{family}_primary_teachers.parquet")
        cash=pd.read_parquet(evaluation/f"{family}_primary_economics.parquet")
        for axis,head in zip(axes[:2],["break15","direction15"]):
            q=teacher[(teacher.variant==variant)&(teacher.account=="common")&(teacher["head"]==head)&teacher.week.str.match(r"^20")].sort_values("week")
            if len(q)!=44:
                raise RuntimeError(f"Missing held-forward heads for {family}: {teacher.variant.unique()}")
            axis.plot(dates,q.auc,color=colors[title],lw=1.3,label=title)
        q=cash[(cash.variant==variant)&(cash.account=="common")&(cash.rule=="side50")&cash.week.str.match(r"^20")].sort_values("week")
        assert len(q)==44
        axes[2].plot(dates,q.net.cumsum(),color=colors[title],lw=1.8,label=title)
    axes[2].plot(dates,w.net.cumsum(),color="#555d66",lw=1.4,ls="--",label="Сторона механики")
    axes[2].axhline(0.,color="#555d66",ls=":",lw=.9)
    axes[1].axhline(.5,color="#555d66",ls=":",lw=1,label="0,50")
    for ax,label in zip(axes,["AUC встречного кирпича до 15 минут",
                   "AUC стороны первого хода ±4 USD/oz при достижении",
                   "Накопленный результат выбора стороны при полном участии, USD/oz"]):
        ax.set_title(label,loc="left",fontsize=12.,fontweight="semibold",pad=7)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",color="#becacc",lw=.55,alpha=.6)
        ax.margins(x=.01)
    axes[0].legend(frameon=False,loc="lower left",ncol=2,fontsize=9)
    axes[2].legend(frameon=False,loc="lower left",ncol=3,fontsize=8)
    axes[2].xaxis.set_major_locator(MonthLocator(interval=1));axes[2].xaxis.set_major_formatter(DateFormatter("%m.%y"))
    axes[2].set_xlabel("Неделя прогноза, с ноября 2025 по 1 сентября 2026")
    fig.suptitle("Что перенеслось на следующую неделю",fontsize=20,fontweight="bold",x=.095,y=.985,ha="left")
    fig.text(.095,.942,"Один первоначальный месяц обучения  ·  44 будущие недели  ·  Общая очередь GC с одной позицией",
             fontsize=10,color="#35535b")
    fig.subplots_adjust(left=.095,right=.98,top=.88,bottom=.08,hspace=.50)
    fig.savefig(HERE/"weekly_chart.png",dpi=150,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":main()
