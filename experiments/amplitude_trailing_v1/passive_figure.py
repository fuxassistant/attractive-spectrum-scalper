"""Plot native FIFO participation and its paired execution components."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def render(root):
    rep=root/"report"
    accounts=pd.read_csv(rep/"accounts.csv")
    decomposition=pd.read_csv(rep/"execution_decomposition.csv")
    roles=["fixed_market_hard","fixed_rest_0_3_expire_hard","fixed_rest_0_15_expire_hard",
           "fixed_rest_0_45_expire_hard","fixed_rest_1_15_expire_hard","fixed_rest_0_15_cross_hard",
           "fixed_rest_1_15_cross_hard","execution_chosen","free_chosen"]
    labels=["Рынок","Первый уровень, 3 с","Первый уровень, 15 с","Первый уровень, 45 с",
            "На тик глубже, 15 с","Первый уровень, затем рынок, 15 с","Глубже, затем рынок, 15 с",
            "Выбор исполнения","Свободный вход"]
    fig,axes=plt.subplots(2,2,figsize=(13.8,9.2),gridspec_kw={"height_ratios":[1.25,1.]})
    fig.subplots_adjust(left=.23,right=.97,top=.87,bottom=.09,hspace=.47,wspace=.32)
    fig.suptitle("GC   ·   Лимитный и рыночный вход после одного сигнала",x=.04,y=.97,ha="left",fontsize=19,fontweight="bold")
    fig.text(.04,.92,"Март–апрель 2026, 41 дата · один лот · 0.30 USD/oz за оборот · интервалы 95% по блокам из пяти дат",fontsize=11)
    for k,(mode,title) in enumerate((("touch","Касание границы"),("return","Возврат внутрь"))):
        ax=axes[0,k]
        a=accounts[(accounts["mode"]==mode)&(accounts.extra_fee==0)].set_index("role").loc[roles]
        for j,(_,r) in enumerate(a.iterrows()):
            color="#275f72" if j<7 else "#ae613a"
            ax.errorbar(r.net_per_start_equal_days*100,j,
                        xerr=np.array([[max(0.,r.net_per_start_equal_days-r.ci_lo)],[max(0.,r.ci_hi-r.net_per_start_equal_days)]])*100,
                        fmt="o",color=color,capsize=3,markersize=5)
        ax.axvline(0,color="#555",lw=.9,ls="--");ax.invert_yaxis()
        ax.set_yticks(range(len(roles)),labels if k==0 else [])
        ax.set_title(title,loc="left",fontsize=13)
        ax.set_xlabel("Чистый результат на 100 известных\nзапланированных стартов, USD/oz")
        b=axes[1,k]
        d=decomposition[(decomposition["mode"]==mode)&(decomposition.role=="fixed_rest_0_15_expire_hard")].iloc[0]
        vals=np.array([d.own_halfspread_saving,d.timing_component,d.exit_remainder,d.avoided_negative_market,
                       -d.missed_positive_market,d.paired_delta])*100/max(1,d.paired_known)
        names=["Экономия на спреде","Изменение середины к исполнению","Разница при выходе",
               "Пропущенные убыточные сделки","Пропущенные прибыльные сделки","Сумма против рынка"]
        y=np.arange(len(vals))
        b.barh(y,vals,color=["#5d9e90" if x>=0 else "#c97f61" for x in vals[:-1]]+["#2b586c"],height=.6)
        b.set_yticks(y,names if k==0 else []);b.invert_yaxis();b.axvline(0,color="#555",lw=.8)
        b.set_title(f"Первый уровень на 15 с · {int(d.paired_fills)} общих входов",loc="left",fontsize=11)
        b.set_xlabel("Разность на 100 общих известных сигналов,\nUSD/oz при жёстком стопе")
        for cell in (ax,b):
            cell.grid(axis="x",alpha=.2);cell.spines[["top","right","left"]].set_visible(False)
    for row in axes:
        low=min(a.get_xlim()[0] for a in row);high=max(a.get_xlim()[1] for a in row)
        for a in row:a.set_xlim(low,high)
    fig.savefig(root/"execution_economics.png",dpi=145);plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("root",type=Path);render(cli.parse_args().root)
