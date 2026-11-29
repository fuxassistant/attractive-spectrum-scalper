import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .build import OUT


def run():
    phase=pd.read_csv(OUT/"phase_scores.csv").query("split=='test' and target=='range'")
    room=pd.read_csv(OUT/"amplitude_quartiles.csv").query("split=='test' and stage=='leave'")
    cash=pd.read_csv(OUT/"matched_activity.csv").query("split=='test' and stage=='leave'")
    fig,axes=plt.subplots(1,3,figsize=(14,4.5))
    left,mid,right=axes
    colors=["#c1c8cb","#327e7d"]
    references=pd.read_csv(OUT/"phase_controls.csv").query("split=='test' and target=='range' and reference=='train_median'")
    for k,(model,name) in enumerate([("median","Медиана из обучения"),("earlier","По части текущего дня")]):
        y=(references.set_index("phase").reference_mae if model=="median" else
           phase[phase.model==model].set_index("phase").mae).loc[["London","Overlap","NY"]]
        left.bar(np.arange(3)+(.16 if k else -.16),y,.31,color=colors[k],label=name)
    left.set(title="Ошибка прогноза размаха",ylabel="Средняя ошибка, USD/oz",
             xticks=range(3),xticklabels=["Лондон","Пересечение","После Лондона"])
    left.legend(frameon=False,fontsize=8)
    h=mid.bar(room.quartile,room.realized,color="#568099",width=.65)
    mid.bar_label(h,fmt="%.1f",padding=3)
    mid.set(title="Доступный ход за 15 минут",xlabel="Группа по прогнозу до сделки",ylabel="Медиана лучшего хода, USD/oz",
            xticks=[1,2,3,4],ylim=(0,18))
    for j,(col,name) in enumerate([("actual","По двум убыткам"),("null_mean","Случайный момент")]):
        y=cash.set_index("mode").loc[["pause","rotate"],col]
        right.bar(np.arange(2)+(.17 if j else -.17),y,.32,color=["#93534d","#c1c8cb"][j],label=name)
    right.set(title="После серии теневых убытков",ylabel="Результат за 64 общих дня, USD",
              xticks=[0,1],xticklabels=["Пропустить","Сменить сторону"])
    right.legend(frameon=False,fontsize=8,loc="lower left",bbox_to_anchor=(0,-.28))
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False); ax.set_axisbelow(True); ax.grid(axis="y",alpha=.15)
    fig.suptitle("GC · последующие даты с 1 июня по 1 сентября 2026 года",x=.055,ha="left",fontsize=14)
    fig.tight_layout(rect=[0,0,1,.93])
    fig.savefig(OUT/"session_profile.png",dpi=140,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    run()
