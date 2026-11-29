"""Physical recovery, remaining barrier geometry, and incremental trader value at the same state."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .features import OUT


def run():
    f=pd.read_csv(OUT/"recovery_probability_value.csv")
    g=f[(f.stage=="bounce")&(f["head"]=="flow_success")&f.band.isin(["low","high"])].copy()
    g["rank"]=g.split.map({"test":0,"sep":2})+g.band.map({"low":0,"high":1});g=g.sort_values("rank")
    assert len(g)==4
    fig,ax=plt.subplots(1,3,figsize=(13.1,4.6),layout="constrained")
    x=np.array([0,.85,2,2.85]);labels=["Лето\nнизкая","Лето\nвысокая","Сент.\nнизкая","Сент.\nвысокая"]
    specs=[("success","driftless",100.,"Наблюдавшийся возврат","Оценка по дистанциям","Доля возвратов, %","Вероятность возврата"),
           ("distance","stop_room",1.,"До первоначальной оплаты","До защитной границы","USD на унцию","Оставшиеся расстояния"),
           ("add","hold_gain",1.,"Открыть новую унцию","Удержать открытую унцию","USD на унцию","Средняя последующая выплата")]
    for axis,(left,right,m,a,b,units,title) in zip(ax,specs):
        axis.bar(x-.17,m*g[left],.33,color="#396b7a",label=a)
        axis.bar(x+.17,m*g[right],.33,color="#c28e5a",label=b)
        axis.axhline(0,color="#555",lw=.8);axis.grid(axis="y",alpha=.15)
        axis.set_xticks(x,labels,fontsize=9);axis.set_ylabel(units);axis.set_title(title,fontsize=12,loc="left")
        axis.legend(loc="upper center",bbox_to_anchor=(.5,-.16),fontsize=8,frameon=False)
    fig.suptitle("После наблюдаемого отката на половину единицы риска",fontsize=14,x=.06,ha="left")
    fig.savefig(OUT/"recovery_probability_and_value.png",dpi=145);plt.close(fig)


if __name__=="__main__":run()
