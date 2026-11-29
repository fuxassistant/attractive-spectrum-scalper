"""Visual comparison of close frequency, conditional payoff and actual mean on the same pairs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "research_results/poi_contact_decision/reaction"


def main():
    raw = pd.read_csv(OUT/"cash_distribution.csv")
    raw = raw.loc[raw.group.ne("all")].copy()
    raw["sign"] = pd.to_numeric(raw.group).astype(int)
    data = raw.set_index(["period","sign"]).loc[[("archive",-1),("archive",1),("forward",-1),("forward",1)]]
    y = np.array([0,1,2.4,3.4])
    fig,(rate,pay,net) = plt.subplots(1,3,figsize=(12,4.3),sharey=True,
                                       gridspec_kw={"width_ratios":[1.1,1.35,.95]})
    rate.barh(y,data.positive_pct,height=.32,color="#24746e")
    for i, v in enumerate(data.positive_pct):
        rate.text(v+1.2,y[i],f"{v:.1f}%",va="center",fontsize=9)
    rate.set_xlim(0,100)
    rate.set_xlabel("Доля известных пар, %")
    rate.set_title("Как часто CLOSE лучше",loc="left",fontsize=12)
    labels=[f"Отбой · 44 недели", "Проход · 44 недели", "Отбой · сентябрь", "Проход · сентябрь"]
    rate.set_yticks(y,labels)
    rate.invert_yaxis()
    pay.barh(y,data.mean_pos,height=.32,color="#29786f",label="Закрытие помогло")
    pay.barh(y,data.mean_neg,height=.32,color="#b45737",label="Закрытие помешало")
    pay.axvline(0,color="#536263",lw=.9)
    pay.set_xlim(-8,7)
    pay.set_title("Средняя разница по исходам",loc="left",fontsize=12)
    for j in range(len(data)):
        for val in (data.mean_neg.iloc[j],data.mean_pos.iloc[j]):
            pay.text(val/2,y[j],f"{val:+.2f}",color="white",ha="center",va="center",fontsize=8)
    pay.set_xlabel("CLOSE минус HOLD, USD/oz")
    net.axvline(0,color="#536263",lw=.9)
    net.set_xlim(-.18,.23)
    net.scatter(data.mean_all,y,color="#243f58",s=38,zorder=5)
    for j,val in enumerate(data.mean_all):
        net.annotate(f"{val:+.3f}",(val,y[j]),xytext=(4,6),textcoords="offset points",fontsize=9)
    net.set_title("Среднее по всем парам",loc="left",fontsize=12)
    net.set_xlabel("CLOSE минус HOLD, USD/oz")
    for axis in (rate,pay,net):
        axis.set_axisbelow(True)
        axis.grid(axis="x",alpha=.2)
        axis.spines[["top","right","left"]].set_visible(False)
    fig.suptitle("Выход после реакции на POI. Отбой часто подсказывает правильное действие, но ошибки дороже",
                 x=.02,ha="left",fontsize=13)
    fig.tight_layout(rect=[0,0,1,.91],w_pad=2)
    fig.savefig(OUT/"reaction_payoffs.png",dpi=145,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()
