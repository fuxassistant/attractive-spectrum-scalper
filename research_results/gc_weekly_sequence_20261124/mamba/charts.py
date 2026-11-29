"""Summarize prequential selection and hyperparameters without test-driven smoothing."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent


def main():
    weekly=pd.read_csv(HERE/"weekly.csv")
    paired=pd.read_csv(HERE/"paired.csv").set_index("variant")
    summary=pd.read_csv(HERE/"summary.csv").set_index("variant")
    fig,(left,right)=plt.subplots(1,2,figsize=(13,5.3),gridspec_kw={"width_ratios":[1.1,1]})
    choices=[("core","Постоянный lr 0,001","#244965"),("decay_cycle","Снижение lr по эпохам","#c05b29"),
             ("lr_low","Постоянный lr 0,0003","#168074"),("two_layers","Два слоя","#9259a8")]
    for name,label,color in choices:
        d=pd.read_csv(HERE/"runs"/name/"inner_october.csv")
        left.plot(d.epoch,d.inner_dir_ll,marker="o",ms=3,label=label,color=color)
    left.axhline(np.log(2),color="grey",ls="--",lw=.9,label="Равные шансы 0,5")
    left.set_title("Первая проверка внутри октября",loc="left",fontsize=12,weight="bold")
    left.set_xlabel("Эпоха обучения на 1–24 октября")
    left.set_ylabel("Log loss стороны на 27–31 октября")
    left.legend(fontsize=8)
    labels=[("no_break","Без признака слома"),("mixture","Две ветви с p слома"),("decay_cycle","Снижение lr внутри цикла"),
            ("decay_calendar","Снижение lr по неделям"),("two_layers","Два слоя"),("batch256","Батч 256"),
            ("dropout25","Dropout 0,25"),("lighter_aux","Меньше веса доп. целей"),("recent_only","Только свежая неделя"),
            ("fresh","Обучение заново"),("bricks","24 пакета Renko"),("hybrid","Минуты и Renko"),("ssl","Предсказание следующей минуты")]
    pairs=[(label,paired.loc["mamba_"+name]) for name,label in labels if "mamba_"+name in paired.index]
    ypos=np.arange(len(pairs))
    v=np.array([r.delta_weekly_ll_vs_core for _,r in pairs])
    low=np.array([r.lo for _,r in pairs]);high=np.array([r.hi for _,r in pairs])
    right.errorbar(v,ypos,xerr=[v-low,high-v],fmt="o",color="#137e71",ecolor="#75a7a2",capsize=2,ms=4)
    right.set_yticks(ypos,[s for s,_ in pairs],fontsize=8)
    right.invert_yaxis();right.axvline(0,color="grey",lw=.8)
    right.set_title("Парная разница против основной Mamba-2",loc="left",fontsize=12,weight="bold")
    right.set_xlabel("Изменение недельной log loss стороны · меньше лучше")
    fig.suptitle("Как менялось обучение направления на одних и тех же сигналах GC",x=.08,ha="left",
                 weight="bold",fontsize=15)
    fig.text(.08,.02,"Справа — 95%-е интервалы повторной выборки последовательных блоков по четыре недели. "
                      "Денежный результат проверяется отдельно.",fontsize=8,color="#484e50")
    for ax in [left,right]:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="x" if ax is right else "y",color="#dde3e1",linewidth=.6)
    fig.tight_layout(rect=[0,.07,1,.94])
    fig.savefig(HERE/"learning.png",dpi=145,bbox_inches="tight")
    plt.close(fig)
    draw_generations()


def draw_generations():
    age=pd.read_csv(HERE/"generation_age_weeks.csv")
    pivot=age.set_index(["fold_id","variant"])
    folds=json.loads((HERE.parent/"data/folds.json").read_text(encoding="utf-8"))
    labels={i:pd.Timestamp(folds[i]["test_start"]).strftime("%d.%m.%y") for i in [0,8,13,21,30,39,43]}
    figure,axes=plt.subplots(3,1,sharex=True,figsize=(10,6.5))
    for ax,key,title in zip(axes,["bow_ll","reach_ll","dir_ll"],
         ["Прогноз встречного кирпича","Достижение ±4 доллара за 15 минут","Первая сторона движения среди достижений"]):
        for name,label,color in [("mamba_age_current","Недельные обновления","#067e73"),
                  ("mamba_age_frozen_oct","Замороженный октябрь","#bf612d")]:
            s=pivot.xs(name,level="variant")[key].sort_index().rolling(4,min_periods=1).mean()
            ax.plot(s.index,s,color=color,label=label,lw=1.8)
        ax.set_title(title,fontsize=10,loc="left",weight="bold")
        ax.grid(axis="y",color="#dce3e0",lw=.5)
        ax.spines[["top","right"]].set_visible(False)
        ax.set_ylabel("Log loss")
    axes[0].legend(loc="lower left",fontsize=8)
    axes[-1].axhline(np.log(2),ls="--",lw=.7,color="grey",label="Вероятность 0,5 для каждого входа")
    line=axes[-1].lines[-1]
    axes[-1].legend(handles=[line],loc="upper right",fontsize=7)
    axes[-1].set_xticks(list(labels),list(labels.values()))
    axes[-1].set_xlabel("Начало проверочной недели")
    figure.suptitle("Что менялось при еженедельном обновлении одной и той же сети",x=.075,ha="left",
                    fontsize=14,weight="bold")
    figure.text(.075,.016,"Только будущие для данных весов недели. Линии показывают среднее по четырём последним доступным неделям.",
                fontsize=8,color="#484e50")
    figure.tight_layout(rect=[0,.045,1,.95])
    figure.savefig(HERE/"generations.png",dpi=145,bbox_inches="tight")
    plt.close(figure)


if __name__=="__main__":main()
