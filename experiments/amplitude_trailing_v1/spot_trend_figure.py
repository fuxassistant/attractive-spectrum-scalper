"""Plot calibration and matched economic effects for the strong escape veto."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    ap=argparse.ArgumentParser();ap.add_argument("review",type=Path);a=ap.parse_args();root=a.review
    curve=pd.read_csv(root/"reliability_deciles.csv");d=pd.read_csv(root/"paired_economic_intervals.csv")
    d=d[(d.severity=="strong")&(d.reference=="uniform_in_block")]
    direct=pd.read_csv(root.parent/"direct_loss"/"paired_intervals.csv");direct=direct[direct.comparator=="uniform_in_block"].rename(columns={"policy":"family"})
    d=pd.concat([d,direct],ignore_index=True)
    colors=["#237a80","#b46930"];families=["geometry","geometry_clock","full","direct_geometry","direct_full"]
    labels=["Выход · геометрия","Выход · плюс часы","Выход · все признаки","Убыток · геометрия","Убыток · все признаки"]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,(a0,a1,a2)=plt.subplots(1,3,figsize=(15,5.25),layout="constrained",gridspec_kw={"width_ratios":[1,1.15,1.15]})
    for fam,col,lbl in [("geometry","#62768b","Геометрия"),("full",colors[0],"Все признаки")]:
        x=curve[(curve.family==fam)&(curve.severity=="strong")].sort_values("pred")
        a0.plot(x.pred*100,x.actual*100,"o-",color=col,lw=2.3,label=lbl)
    lim=max(a0.get_xlim()[1],a0.get_ylim()[1]);a0.plot([0,lim],[0,lim],"--",color="#888e95",lw=1)
    a0.set(xlim=(0,lim),ylim=(0,lim),title="Калибровка сильного ухода",xlabel="Средний прогноз, %",ylabel="Наблюдаемая частота, %");a0.legend(frameon=False)
    for ax,key,title,unit in [(a1,"tail_trades_avoided","Сокращение крупных убытков","Число сделок"),
                              (a2,"cash","Изменение чистого итога","USD/oz")]:
        for i in (0,1):
            z=d[d.phase==i].set_index("family").loc[families]
            point=z[key].to_numpy();lo=z[key+"_lo"].to_numpy();hi=z[key+"_hi"].to_numpy()
            ax.errorbar(point,np.arange(len(labels))+(i-.5)*.19,xerr=np.vstack([point-lo,hi-point]),
                         marker="o" if i==0 else "s",linestyle="none",capsize=2,color=colors[i],label="Счёт "+str(i+1))
        ax.axvline(0,ls="--",color="#879399",lw=1);ax.set(title=title,xlabel=unit,yticks=np.arange(len(labels)),yticklabels=labels);ax.invert_yaxis()
    a1.legend(frameon=False,fontsize=9,loc="upper right")
    for ax in (a0,a1,a2):ax.grid(alpha=.16);ax.set_axisbelow(True)
    fig.suptitle("XAUUSD M1  ·  Риск продолжения за стеной диапазона, годовые проверки 2018–2022",fontsize=16,fontweight="bold")
    fig.supxlabel("Правые панели сравнивают один запрет на пять доступных входов с таким же случайным запретом. Интервалы получены пересэмплированием торговых дней.",fontsize=9)
    fig.savefig(root/"trend_risk.png",dpi=160,facecolor="white");plt.close(fig)


if __name__=="__main__":main()
