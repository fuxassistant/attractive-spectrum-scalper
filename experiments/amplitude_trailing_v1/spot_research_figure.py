"""Export the spot opportunity, discrimination and independent cash comparison."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    opportunities=pd.read_csv(a.root/"spot_oracle_v1/annual_phase_cost.csv")
    opportunities=opportunities[(opportunities.fee==.5)&(opportunities.year>=2018)].groupby("year").sum(numeric_only=True)
    teacher=pd.read_csv(a.root/"spot_opportunity_v1/availability_audit/yearly.csv")
    teacher=teacher[teacher.model=="full"].set_index("year")
    test=pd.read_csv(a.root/"spot_frozen_evaluation_v1/three_years.csv")
    test=test[(test.method=="tree_full/forced")&(test.phase>=0)]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.labelcolor":"#193448","text.color":"#193448",
                         "axes.titlesize":13,"xtick.color":"#264557","ytick.color":"#264557"})
    fig,axs=plt.subplots(1,3,figsize=(15.6,5.3),layout="constrained")
    years=opportunities.index
    for ax in axs:ax.grid(axis="y",color="#d9e4e9",linewidth=.8);ax.set_axisbelow(True)
    ax=axs[0]
    ax.plot(years,100*opportunities.close_any_favorable/opportunities.eligible,"o-",lw=2.5,color="#167878",label="Favorable")
    ax.plot(years,100*opportunities.any_close_strict/opportunities.eligible,"s--",lw=2,color="#835b9d",label="Строгая")
    ax.set(title="Хотя бы одна подходящая тактика",ylabel="Доля допустимых точек, %",xlabel="Год",xticks=years,ylim=(0,39))
    ax.legend(frameon=False,loc="upper left")
    ax=axs[1]
    for key,label,col,marker in (("auc_all","Все геометрии","#167878","o"),("auc_given_fill","Был вход","#bc7533","s"),
              ("auc_within_geometry_width_fill_count","Сопоставимые геометрии*","#835b9d","^")):
        ax.plot(years,teacher[key],marker=marker,lw=2.3,color=col,label=label)
    ax.axhline(.5,color="#617787",linestyle=":",lw=1.5)
    ax.set(title="Прогноз наличия favorable",ylabel="AUC",xlabel="Год",xticks=years,ylim=(.46,.91))
    ax.legend(frameon=False,loc="upper center",fontsize=9)
    ax=axs[2]
    for ph,col,marker in [(0,"#167878","o"),(1,"#bc7533","s")]:
        g=test[test.phase==ph].sort_values("fee");xx=g.fee.to_numpy()+(-.012 if ph==0 else .012)
        yy=g.sum_cash.to_numpy()
        ax.errorbar(xx,yy,yerr=np.vstack([yy-g.ci_lo,g.ci_hi-yy]),marker=marker,lw=1.8,markersize=6,
            capsize=3,color=col,label=f"Счёт {ph+1}")
    ax.axhline(0,color="#344b59",linewidth=1.2,linestyle="--",label="WAIT")
    ax.set(title="Принудительный выбор, 2023–25",ylabel="Чистый итог, USD/oz",xlabel="Стоимость завершённой сделки, USD/oz",
           xticks=[.2,.5,.8],xlim=(.12,.88))
    ax.legend(frameon=False,fontsize=9)
    fig.suptitle("XAUUSD M1   ·   От исторической возможности к проверке решения",fontsize=19,fontweight="bold")
    fig.supxlabel("* Совпадают масштаб, наклон, диапазон ширины и группа числа сработавших альтернатив.  Интервалы справа — дневной bootstrap 95%.",
                  fontsize=9,color="#4c6372")
    fig.savefig(a.out,dpi=170,facecolor="white");plt.close(fig)


if __name__=="__main__":main()
