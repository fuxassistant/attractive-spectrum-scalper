"""Observed positions at the four previously sealed M1 chart origins and the cost frontier."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .legacy import RESULT, SCRATCH


def paths():
    colors = {-1: "#ab4f37", 0: "#9ba6ac", 1: "#187871"}
    cases = json.loads((RESULT/"four_weeks/outcome_cases.json").read_text())["cases"]
    fig, axes = plt.subplots(4, 1, figsize=(10.4, 10.8), sharex=True, layout="constrained")
    cases_table = []
    for ax, item in zip(axes, cases):
        instant = pd.Timestamp(item["when"])
        week = instant.normalize() - pd.Timedelta(days=instant.weekday())
        when = instant.value // 1000000
        f = pd.read_parquet(SCRATCH/"market_repr_v1/lines"/(instant.strftime("%Y-%m")+".parquet"),
                            columns=["available_ms", "close","low","high","sma_30"])
        f = f[f.available_ms.between(when-45*60000, when+30*60000)]
        audit = {}
        for amt in (.1,.225):
            key = f"seed31_oneway{amt:g}"
            p = SCRATCH/key/"weeks"/week.strftime("%Y-%m-%d")/"enriched_adaptive_decisions.parquet"
            if not (RESULT/key/"metrics.csv").exists() or not p.exists():
                continue
            d = pd.read_parquet(p,columns=["available_ms","position","previous_position","fill_ms","fill_price",
                                          "predicted_advantage","net_delta"])
            d = d[d.available_ms.between(when-48*60000, when+30*60000)]
            q = d[d.available_ms == when].iloc[0]
            audit[str(amt)] = dict(previous=int(q.previous_position), intended_effective=int(q.position),
                signal_gain=q.predicted_advantage, marked_next_30m=d[d.available_ms.between(when,when+27*60000)].net_delta.sum())
            order = d.available_ms.to_numpy().searchsorted(f.available_ms.to_numpy(), side="left")-1
            prev = np.where(order >= 0, d.position.to_numpy()[np.clip(order,0,len(d)-1)], 0)
            ypos = .06 if amt == .1 else .13
            ax.scatter((f.available_ms-when)/60000., np.full(len(f),ypos),
                       c=[colors[int(k)] for k in prev], marker="s",s=21,linewidths=0,
                       transform=ax.get_xaxis_transform(),clip_on=False)
            ax.text(1.005, ypos, f"{2*amt:.2f}", transform=ax.transAxes,va="center",fontsize=8)
        x = (f.available_ms-when)/60000.
        ax.vlines(x, f.low, f.high, color="#a5b0b8", lw=.8)
        ax.plot(x,f.close,color="#203f53",lw=1.4)
        ax.plot(x,f.sma_30,color="#b58436",lw=1.1,ls="--")
        if item["target"] is not None and f.low.min()-.8 <= item["target"] <= f.high.max()+.8:
            ax.axhline(item["target"],c="#618258",lw=1.2,ls=":")
        ax.axvline(0,c="#364958",ls=":",lw=1.)
        limit=f.high.max()-f.low.min()
        ax.set_ylim(f.low.min()-.25*limit,f.high.max()+.08*limit)
        ax.set_title(instant.strftime("%d.%m.%Y"),loc="left",fontsize=12,fontweight="bold")
        ax.set_ylabel("USD / oz")
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",alpha=.16)
        cases_table.append(dict(when=instant.isoformat(), **audit))
    axes[-1].set_xlabel("Минуты относительно 14:33 UTC")
    items=[Line2D([0],[0],c="#203f53",label="Закрытие M1"),
           Line2D([0],[0],c="#b58436",ls="--",label="SMA 30")]
    for k, key in ((1,"Лонг"),(-1,"Шорт"),(0,"Без позиции")):
        items.append(Line2D([0],[0],c=colors[k],marker="s",ls="",label=key))
    axes[0].legend(handles=items,ncol=5,fontsize=8,loc="upper left")
    fig.suptitle("Какую позицию держала GRU в четырёх заранее выбранных эпизодах\n"
                 "Полоски показывают позицию к закрытию каждой минуты. Справа указан расход за круг, USD.",
                 fontsize=13,fontweight="medium")
    dst=RESULT/"four_weeks"
    fig.savefig(dst/"positions.png",dpi=135)
    plt.close(fig)
    (dst/"positions.json").write_text(json.dumps(cases_table,ensure_ascii=False,indent=2))


def costs():
    colors=("#14756d","#a95536")
    fig, axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    drawn=0
    for (key,label),color in zip((("seed31_oneway0.1","Обучение с 0,20 за круг"),
                                  ("seed31_oneway0.225","Обучение с 0,45 за круг")),colors):
        path=RESULT/key/"cost_curve.csv"
        if not path.is_file():
            continue
        f=pd.read_csv(path).sort_values("roundtrip")
        for ax,col in zip(axes,("all_pnl","full_week_median")):
            ax.plot(f.roundtrip,f[col],c=color,lw=1.8,marker="o",ms=4,label=label)
        drawn+=1
    if not drawn:
        plt.close(fig)
        return
    for ax,title in zip(axes,("Сумма за 89 недель","Медиана 87 полных недель")):
        ax.axvspan(.40,.50,color="#8d979b",alpha=.12)
        ax.axhline(0,c="#67757d",ls=":",lw=1)
        ax.set_xlabel("Расход за круг, USD / oz")
        ax.set_ylabel("Чистый результат, USD / oz")
        ax.set_title(title,loc="left")
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",alpha=.18)
    axes[0].legend(fontsize=8)
    fig.suptitle("Цена оборота исходной GRU на свечах cTrader",fontsize=13,fontweight="bold")
    fig.savefig(RESULT/"cost_curves.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    paths()
    costs()
