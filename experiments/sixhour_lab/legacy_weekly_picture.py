"""Display the weekly cash distribution, inactivity and missing native weeks on their own calendars."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from .legacy import RESULT
from .legacy_gc import DEST
from .legacy_evidence import gather


def native_panel():
    ref=pd.read_parquet(RESULT/"seed31_oneway0.1/realized_days.parquet",columns=["day","model"])
    days=pd.DatetimeIndex(ref.loc[ref.model=="enriched_adaptive","day"].unique()).sort_values()
    days=days[(days>="2025-10-01")&(days<="2026-09-10")]
    groups=days.to_period("W-SUN").start_time
    rows=[]
    for name,label,arm in (("seed31_oneway0.225","Исходная, обычный выбор","no_margin"),
               ("seed31_oneway0.225","Исходная, порог","fixed_0225"),
               ("seed73_oneway0.225","Исходная, порог · seed 73","fixed_0225"),
               ("correctday_seed31_oneway0.225","Исправленный день, порог","fixed_0225"),
               ("delayedfeed_seed31_oneway0.225","Предыдущая внешняя свеча, порог","fixed_0225")):
        file=DEST/name/"all_spell_clock_days.csv"
        if not file.is_file():
            continue
        d=pd.read_csv(file,parse_dates=["day"])
        d=d[d.arm==arm].set_index("day").reindex(days)
        g=d.net.groupby(groups)
        w=g.sum().where(g.count()==g.size())
        n=int(((d.orders>=2)&d.net.notna()).sum())
        rows.append((label,w,n))
    return rows


def plot():
    w=gather()
    m=pd.read_csv(RESULT/"variant_scores.csv").set_index("policy")
    selection=[("seed31_oneway0.1_parent","Исходное обучение 0,20"),
          ("seed31_oneway0.225_parent","Обучение 0,45"),
          ("seed31_oneway0.225_margin","Обучение 0,45, порог"),
          ("seed73_oneway0.225_margin","Обучение 0,45, порог · seed 73"),
          ("correctday_seed31_oneway0.225_margin","Исправленный день, порог"),
          ("delayedfeed_seed31_oneway0.225_margin","Предыдущая внешняя свеча, порог"),
          ("paperhistory_seed31_oneway0.225_margin","Память двух механик, порог")]
    cash=[(label,w[key],m.loc[key,"two_days"]) for key,label in selection if key in w]
    groups=[("cTrader M1 · 0,45 USD/oz за круг · 443 даты",cash),("GC bid/ask · нулевая доп. комиссия · 248 дат исходного сигнала",native_panel())]
    cmap=LinearSegmentedColormap.from_list("weekly",["#a23a36","#e5b4a4","#fbfaf7","#b7d8c7","#216b57"])
    cmap.set_bad("#80858d")
    norm=TwoSlopeNorm(vmin=-100,vcenter=0,vmax=100)
    fig,axes=plt.subplots(2,1,figsize=(12,6.7),gridspec_kw={"height_ratios":[len(groups[0][1])+1,len(groups[1][1])+1]})
    fig.subplots_adjust(left=.28,right=.81,top=.84,bottom=.17,hspace=.70)
    for ax,(title,rows) in zip(axes,groups):
        arr=np.vstack([v.to_numpy() for _,v,_ in rows])
        ax.imshow(np.ma.masked_invalid(np.clip(arr,-100,100)),cmap=cmap,norm=norm,aspect="auto",interpolation="nearest")
        dates=rows[0][1].index
        ticks=np.array([i for i,x in enumerate(dates) if i==0 or x.month!=dates[i-1].month])
        if len(ticks)>14:
            ticks=ticks[::2]
        ticks=np.array([tick for j,tick in enumerate(ticks) if j==0 or tick-ticks[j-1]>=3])
        ax.set_xticks(ticks,[dates[i].strftime("%m.%y") for i in ticks],fontsize=8)
        ax.set_yticks(range(len(rows)),[r[0] for r in rows],fontsize=9)
        ax.set_title(title,loc="left",fontsize=12,fontweight="bold",pad=10)
        ax.tick_params(axis="both",length=0)
        for s in ax.spines.values(): s.set_visible(False)
        ax.text(1.014,1.035,"Мед. недели   ≥2 в день",transform=ax.transAxes,fontsize=8)
        for i,(_,v,n) in enumerate(rows):
            ax.text(1.017,i,f"{v.dropna().median():+7.2f}       {int(n):3}",transform=ax.get_yaxis_transform(),
                    va="center",fontfamily="monospace",fontsize=9)
    fig.suptitle("Как распределился результат одной унции между неделями",x=.043,y=.97,ha="left",fontsize=16,fontweight="bold")
    fig.text(.043,.91,"Одна клетка — денежный результат за неделю. Справа — медиана известных недель и число дат с двумя или более входами.",fontsize=10)
    ax=fig.add_axes([.30,.067,.34,.022])
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=ax,orientation="horizontal",ticks=[-100,-50,0,50,100])
    cb.ax.tick_params(labelsize=8,length=2)
    cb.ax.set_xlabel("USD/oz за неделю · насыщение цвета при ±100",fontsize=8)
    fig.legend(handles=[Patch(facecolor="#80858d",label="Исход недели неизвестен")],loc="lower left",
               bbox_to_anchor=(.65,.055),frameon=False,fontsize=9)
    fig.savefig(RESULT/"weekly_calendar.png",dpi=145,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    plot()
