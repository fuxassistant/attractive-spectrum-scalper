from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import pandas as pd

HERE=Path(__file__).resolve().parent
STYLE={"long_curve_base":("#215890","Постоянный 0,001"),
       "long_curve_low":("#40816b","Постоянный 0,0003"),
       "long_curve_step":("#b5572e","0,001 с понижением")}
TASKS=[("side","Сторона при касании"),("break","Встречный кирпич"),("reach","Достижение ±4")]


def main():
    curves=pd.read_csv(HERE/"long_curves.csv")
    cb=pd.read_csv(HERE/"long_curve_summary.csv")
    full_dates=sorted(g.week.iloc[0] for _,g in cb.groupby("week") if len(g)==len(TASKS)*len(STYLE))
    if not full_dates: return
    fig,axs=plt.subplots(len(TASKS),len(full_dates),figsize=(15,8.2),squeeze=False)
    fig.subplots_adjust(left=.085,right=.987,bottom=.11,top=.835,hspace=.44,wspace=.32)
    fig.suptitle("Обучение до 30 эпох на одних и тех же будущих неделях",x=.085,y=.98,ha="left",size=19,weight="bold")
    for row,(key,label) in enumerate(TASKS):
        for col,week in enumerate(full_dates):
            ax=axs[row,col]
            for name,(color,_) in STYLE.items():
                part=curves[(curves.week==week)&(curves.recipe==name)&(curves.label==key)].sort_values("epoch")
                state=cb[(cb.week==week)&(cb.recipe==name)&(cb.label==key)].iloc[0]
                ax.plot(part.epoch,part.test_ll,lw=1.8,color=color)
                ax.scatter([state.chosen_epoch],[state.out_of_week_ll],s=54,marker="^",color=color,edgecolors="white",lw=.6,zorder=4)
                ax.scatter([state.test_oracle_epoch],[state.test_oracle_ll],s=63,marker="o",facecolors="none",edgecolors=color,lw=1.5,zorder=5)
            if row==0: ax.set_title(week,loc="left",weight="bold",size=12)
            if col==0: ax.set_ylabel(label+"\nОшибка BCE",size=10)
            if row==len(TASKS)-1: ax.set_xlabel("Эпохи")
            ax.set_xticks([2,6,12,20,30]);ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.ticklabel_format(axis="y",style="plain",useOffset=False)
            ax.tick_params(labelsize=8.5);ax.grid(axis="y",lw=.6,alpha=.22)
            ax.spines[["top","right"]].set_visible(False)
    handles=[Line2D([0],[0],color=c,lw=2,label=v) for c,v in STYLE.values()]
    handles.extend([Line2D([0],[0],color="#333",marker="^",ls="none",label="Выбор предшествующей недели",ms=7),
                    Line2D([0],[0],color="#333",marker="o",ls="none",mfc="none",label="Минимум на раскрытой неделе",ms=7)])
    fig.legend(handles=handles,ncols=5,loc="upper left",bbox_to_anchor=(.08,.935),frameon=False,fontsize=10)
    fig.text(.085,.028,"Меньше ошибка — точнее вероятности. Вертикальная шкала своя у каждой панели. Точки обучения одинаковы для трёх кривых.",fontsize=10)
    fig.savefig(HERE/"long_learning.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":main()
