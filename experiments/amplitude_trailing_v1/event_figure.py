"""Two independent research outcomes for the same matched spot-gold release windows."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(study):
    x=pd.read_csv(study/"release_effects.csv")
    rob=pd.read_csv(study/"month_cluster_sensitivity.csv")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,(range_ax,cash_ax)=plt.subplots(1,2,figsize=(9.0,4.4))
    colors=["#28716a","#cc8759"];cats=["cpi","jobs"];labels=["Инфляция CPI","Занятость США"]
    pos=np.arange(2);wid=.32
    r=x[x.metric.eq("post_range_bps")].set_index("release").loc[cats]
    for i,(key,label,col) in enumerate([("control_mean","Сопоставимые дни","#a7bdc9"),("event_mean","Дни публикации","#28716a")]):
        b=range_ax.bar(pos+(i-.5)*wid,r[key],wid,label=label,color=col)
        range_ax.bar_label(b,fmt="%.1f",padding=3,fontsize=9)
    range_ax.set_title("Размах следующих 9 минут",loc="left",fontweight="bold")
    range_ax.set_ylabel("Базисные пункты цены XAUUSD");range_ax.set_xticks(pos,labels)
    range_ax.set_ylim(0,max(r.event_mean)*1.24);range_ax.legend(frameon=False,fontsize=8,loc="upper left")
    z=rob[(rob.market_measure=="cash")&(rob.cohort=="all")&(rob.contrast=="at_release")].set_index("release").loc[cats]
    for i,row in enumerate(z.itertuples()):
        cash_ax.errorbar(row.mean,i,xerr=[[row.mean-row.lo],[row.hi-row.mean]],fmt="o",ms=8,color=colors[i],capsize=5)
    cash_ax.axvline(0,color="#68767c",lw=1,ls="--");cash_ax.set_yticks(pos,labels);cash_ax.set_ylim(-.55,1.55)
    cash_ax.set_xlabel("Разница с сопоставимыми днями, USD/oz")
    cash_ax.set_title("Деньги одного правила входа",loc="left",fontweight="bold")
    fig.suptitle("Золото в момент публикации в 08:30 Нью-Йорка",fontsize=16,fontweight="bold",x=.07,ha="left",y=.98)
    fig.subplots_adjust(left=.08,right=.98,top=.80,bottom=.22,wspace=.62)
    fig.text(.07,.07,"Закрытые M1, окно 24 мин, вход после возврата, до 9 мин в позиции. Расчётные издержки 0,50 USD/oz.",fontsize=8.3,color="#44515a")
    fig.text(.07,.025,"Интервалы справа получены повторной выборкой календарных месяцев. Даты публикаций из исторических расписаний BLS.",fontsize=8.3,color="#44515a")
    fig.savefig(study/"range_and_cash.png",dpi=190,facecolor="white");plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("study",type=Path);plot(p.parse_args().study)
