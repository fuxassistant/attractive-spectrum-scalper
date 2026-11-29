"""Standalone research figure for the pre-March conditional-risk, execution and forecasting results."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from .profit_sequence_data import DEST


def fmt(v):
    return format(int(v),",").replace(","," ")


def render(root):
    budget=pd.read_csv(root/"development_risk_prefix"/"budgets.csv").set_index("risk_budget_at_gate")
    stage=pd.read_csv(root/"development_activation"/"physical_stages.csv")
    q=pd.read_csv(root/"development_binary_calibration"/"sign_cash_calibration.csv")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,
        "axes.spines.left":False,"axes.spines.bottom":False,"axes.labelcolor":"#313b42","xtick.color":"#445057",
        "ytick.color":"#313b42","axes.titlelocation":"left"})
    fig,axes=plt.subplots(3,1,figsize=(9.5,10.7),dpi=155,gridspec_kw={"height_ratios":[.88,1.4,1.]})
    fig.subplots_adjust(left=.34,right=.93,top=.815,bottom=.085,hspace=.88)
    fig.text(.055,.955,"Что могла изменить защита после первых +0,25R",fontsize=17,fontweight="bold",color="#16384a")
    fig.text(.055,.921,"Фьючерс GC  ·  102 сессии, октябрь 2025 — февраль 2026  ·  USD на унцию",fontsize=10.5,color="#4b5d68")
    def title(ax,header,subtitle):
        ax.text(-.49,1.40,header,transform=ax.transAxes,fontsize=13.2,fontweight="bold",color="#18394b",va="bottom")
        ax.text(-.49,1.23,subtitle,transform=ax.transAxes,fontsize=9.25,color="#4a5962",va="bottom")
    ax=axes[0]
    title(ax,"Какой запас риска оставался на момент решения","41 116 позиций достигли порога. Израсходованный до этого момента лимит риска уже нельзя восстановить.")
    parts=[("Оба критерия ещё возможны","both_budgets_left","#397992"),
        ("Остался только favorable","only_favorable_budget_left","#b98536"),("Оба лимита израсходованы","neither_risk_budget_left","#a45e60")]
    ny=np.arange(len(parts))
    vv=np.array([budget.loc[k,"gates"] for _,k,_ in parts])
    pct=100*vv/vv.sum()
    ax.barh(ny,pct,color=[v[2] for v in parts],height=.53)
    ax.set_yticks(ny,[v[0] for v in parts])
    ax.invert_yaxis()
    for y,n,p in zip(ny,vv,pct):ax.text(p+.7,y,f"{p:.1f}%   ({fmt(n)})".replace(".",","),va="center",fontsize=9,color="#273c48")
    ax.set_xlim(0,69)
    ax.set_xticks([])
    ax.tick_params(axis="y",length=0,pad=8)
    ax=axes[1]
    title(ax,"Чем закончился запрос включить TIGHT","40 770 позиций с полными парными исходами. Тот же вход, цель, исходный стоп и максимальное время.")
    groups=[("Порог +0,50R не достигнут",["threshold_not_marked"],"#92a2a9"),
       ("Порог отмечен, перенос не принят",["threshold_marked_without_amendment"],"#8999a0"),
       ("Перенос принят, сумма совпала",["active_same_exit","active_same_net_different_time"],"#788c94"),
       ("Чистый результат ухудшился",["active_harmed"],"#b55a58"),("Чистый результат улучшился",["active_improved"],"#3e806e")]
    for y,(label,classes,color) in enumerate(groups):
        v=stage[stage.phase.isin(classes)]
        n=int(v.n.sum())
        delta=np.average(v.mean_delta,weights=v.n)
        count=f"{fmt(n)}"
        if abs(delta)>.01:count+="   "+f"Δ {delta:+.2f} USD".replace(".",",")
        ax.barh(y,n,color=color,height=.52)
        ax.text(n+220,y,count,va="center",fontsize=9,color="#2c404c")
    ax.set_yticks(range(len(groups)),[i[0] for i in groups])
    ax.invert_yaxis()
    ax.set_xlim(0,18900)
    ax.set_xticks([])
    ax.tick_params(axis="y",length=0,pad=8)
    ax=axes[2]
    title(ax,"Что различают прогнозы HARD / TIGHT","Декабрь — февраль, 61 сессия с прогнозом строго по прошлым данным. AUC = 0,50 соответствует случайному порядку.")
    labels=[("Изменится ли сумма сделки","change_vs_no_change"),("Знак изменения, если оно есть","sign_if_changed"),
        ("Знак с денежным весом ошибки","money_weighted_sign")]
    ax.axvline(.5,color="#89949b",ls="--",lw=1.)
    for y,(lab,field) in enumerate(labels):
        v=q[q.target.eq(field)].groupby("arch").auc.mean()
        neural=v.drop("geometry_logistic")
        ax.plot([neural.min(),neural.max()],[y,y],color="#1b617c",lw=5,solid_capstyle="round")
        ax.scatter(neural.mean(),y,s=45,c="#1b617c",zorder=3)
        ax.scatter(v.geometry_logistic,y+.15,s=31,marker="D",color="#b88033",zorder=3)
        ax.text(neural.max()+.012,y,f"{neural.min():.3f}–{neural.max():.3f}".replace(".",","),va="center",fontsize=9,color="#1b526c")
    ax.set_yticks(range(len(labels)),[v[0] for v in labels])
    ax.set_ylim(2.5,-.4)
    ax.set_xlim(.465,.99)
    ax.set_xticks([.5,.6,.7,.8,.9])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:f"{v:.1f}".replace(".",",")))
    ax.tick_params(axis="y",length=0,pad=8)
    ax.grid(axis="x",color="#dde1e3",lw=.55)
    fig.text(.055,.035,"●  Диапазон четырёх нейросетей       ◆  Логистическая регрессия по геометрии       Δ  Разница с HARD у изменившихся сделок",fontsize=8.6,color="#344e5b")
    path=root/"development_decision_map_ru.png"
    fig.savefig(path,facecolor="white")
    plt.close(fig)
    return path


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEST)
    print(render(p.parse_args().root))
