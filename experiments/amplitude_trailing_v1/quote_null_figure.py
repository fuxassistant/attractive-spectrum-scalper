"""Render predeclared quote-null contrast and separate synthetic sensitivity."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def figure(null_report,synthetic_report,out):
    w=pd.read_csv(null_report/"world_effects.csv")
    c=pd.read_csv(null_report/"real_minus_null.csv")
    p=pd.read_csv(synthetic_report/"synthetic_interactions.csv")
    contract="reclaim_1.50_balanced"
    w=w[(w.contract==contract)&(w.latency==100)]
    c=c[(c.contract==contract)&(c.latency==100)&(c.metric=="net_per_scheduled_known")].sort_values("block_seconds")
    p=p[(p.latency==100)&(p.target==1.5)&(p.cue=="synthetic_busy")].set_index("world")
    fig,(a,b,d)=plt.subplots(3,1,figsize=(8.8,9),layout="constrained")
    fig.suptitle("GC · март–апрель 2026 · 41 исследовательская дата",fontsize=14)
    real=w[w.world=="real"].iloc[0]
    a.errorbar(0,real.delta_per_start*100,
               yerr=np.array([[max(0.,real.delta_per_start-real.ci_low)],[max(0.,real.ci_high-real.delta_per_start)]])*100,
               fmt="D",capsize=4,color="#243b53",label="Рынок · 95% блочный интервал")
    for j,block in enumerate([15,60,300],1):
        s=w[w.world.str.startswith(f"b{block:03d}_")].sort_values("world")
        a.scatter(j+np.linspace(-.12,.12,len(s)),s.delta_per_start*100,s=22,color="#4b9b86",
                  label="Один вариант знаков" if j==1 else None)
    a.set_xticks(range(4),["Рынок","Блок 15 с","Блок 60 с","Блок 300 с"])
    a.set_ylabel("USD/oz за 100 стартов")
    a.set_title("Скользящий стоп минус исходный фиксированный стоп",loc="left")
    a.legend(frameon=False,fontsize=9)
    b.errorbar(np.arange(len(c)),c.real_minus_mean_null*100,
               yerr=np.vstack([np.maximum(0,c.real_minus_mean_null-c.ci_low),np.maximum(0,c.ci_high-c.real_minus_mean_null)])*100,
               fmt="o",color="#243b53",capsize=5)
    b.set_xticks(range(len(c)),[f"{int(v)} с" for v in c.block_seconds])
    b.set_ylabel("USD/oz за 100 стартов")
    b.set_title("Разница эффекта между рынком и средним из восьми нулей",loc="left")
    groups=["planted","placebo"]
    coords=np.arange(2)
    d.bar(coords-.18,p.loc[groups,"mean_positive"],.35,color="#4b9b86",label="Больше циклов в прошлом")
    d.bar(coords+.18,p.loc[groups,"mean_negative"],.35,color="#d78c54",label="Меньше циклов в прошлом")
    d.set_xticks(coords,["Заложенная связь","Связь перемешана"])
    d.set_ylabel("USD/oz за старт")
    d.set_title("Синтетическая проверка чувствительности того же выхода",loc="left")
    d.legend(frameon=False,fontsize=9)
    for axis in (a,b,d):
        axis.axhline(0,lw=.8,ls="--",color="#6d7580")
        axis.grid(axis="y",alpha=.18)
        axis.spines[["top","right"]].set_visible(False)
    fig.savefig(out,dpi=160)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("null_report",type=Path)
    parser.add_argument("synthetic_report",type=Path)
    parser.add_argument("out",type=Path)
    a=parser.parse_args()
    figure(a.null_report,a.synthetic_report,a.out)
