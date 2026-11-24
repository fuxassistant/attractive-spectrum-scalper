from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent

def main():
    weekly=pd.read_csv(HERE/"weekly_metrics.csv")
    base=weekly[weekly.variant.eq("base")].copy()
    ep=pd.read_csv(HERE/"epoch_metrics.csv")
    ep=ep[ep.recipe.eq("base")&ep.fold.isin(base.fold)].copy()
    fig,axes=plt.subplots(2,1,figsize=(12,7.2),layout="constrained",height_ratios=[1.8,1])
    dates=pd.to_datetime(base.fold)
    colors=["#a84b27","#1e7465","#386dba"]
    for field,label,color in zip(["dir15_auc","reach_auc","break_auc"],
                  ["Сторона первого хода","Касание любой стороны","Встречный кирпич"],colors):
        axes[0].plot(dates,base[field],color=color,alpha=.25,linewidth=.8)
        axes[0].plot(dates,base[field].rolling(4,min_periods=1).mean(),color=color,label=label,linewidth=2.1)
    axes[0].axhline(.5,color="#626262",lw=1,ls=":")
    axes[0].set_ylabel("Недельная ROC AUC")
    axes[0].set_title("Что LSTM переносит на следующую неделю",loc="left",fontweight="bold")
    axes[0].legend(loc="upper left",ncols=3)
    axes[0].set_xlabel("Начало проверочной недели • жирно — среднее по 4 неделям")
    x=np.arange(3)
    for i,(col,label,color) in enumerate(zip(["side15_ll","reach15_ll","break_ll"],
                    ["Сторона","Касание","Разворот"],colors)):
        # Show median across weeks of within-week proportional change versus ep2.
        all_err=ep.pivot(index="fold",columns="epoch",values=col)
        dif=100*(all_err.div(all_err[2],axis=0)-1)
        y=dif.median().to_numpy()
        axes[1].plot(x,y,color=color,marker="o",label=label,linewidth=2.)
    axes[1].axhline(0,color="#828282",ls=":",lw=1)
    axes[1].set_xticks(x,["2","4","6"]);axes[1].set_xlabel("Число эпох")
    axes[1].set_ylabel("Изменение ошибки, %")
    axes[1].set_title("Один и тот же внешний тест после разного числа эпох",loc="left",fontweight="bold")
    axes[1].legend(loc="lower left",ncols=3)
    for ax in axes:
        ax.grid(axis="y",alpha=.17)
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(HERE/"learning.png",dpi=145)
    plt.close(fig)

if __name__=="__main__": main()
