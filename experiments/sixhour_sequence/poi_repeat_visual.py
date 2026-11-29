"""Show frequency gained and weekly cash at each predeclared repeat depth."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .dataset import OUT


def run():
    data=pd.read_csv(OUT/"poi_repeat_accounts.csv")
    scores=data[data.split.eq("all") & data.rule.eq("daily20")]
    order=["first","up_to_two","up_to_three","all","repeat_only"]
    names=["Первый","Первые 2","Первые 3","Все","Только повторы"]
    fig,axes=plt.subplots(1,2,figsize=(12.4,4.6),constrained_layout=True)
    series=[("mechanical","Механические входы","#39708c"),("gru","Прошёл фильтр GRU","#a15932")]
    for i,(entry,label,color) in enumerate(series):
        s=scores[scores.entry.eq(entry)].set_index("scope").loc[order]
        x=np.arange(len(order))+(i-.5)*.28
        for ax,key in [(axes[0],"median_daily_orders"),(axes[1],"week_median")]:
            ax.bar(x,s[key],width=.27,color=color,label=label)
    for ax,title in zip(axes,["Исполнений в медианный день","Результат в медианную полную неделю"]):
        ax.set_title(title)
        ax.set_xticks(range(len(order)),names,rotation=15)
        ax.axhline(0,color="#3a4650",linewidth=.8)
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Количество")
    axes[1].set_ylabel("USD за унцию")
    axes[0].legend(frameon=False,fontsize=8,loc="upper left")
    fig.suptitle("Что добавляют повторные 4→2 на тех же датах\nВ обоих случаях риск сравнивается с предыдущими 20 сессиями",fontsize=13)
    fig.savefig(OUT/"poi_repeat.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":run()
