"""Compare the long physical backcast to fully executable weekly accounts."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .gc_scale import DEST
from .spot_minutes import DEST as M1


def render():
    spot=pd.read_parquet(M1/"scale/signals.parquet").query("bank=='clock' and wide").copy()
    spot["year"]=pd.to_datetime(spot.day).dt.year
    daily=pd.read_csv(DEST/"daily.csv").query("bank=='clock' and plan=='wide' and period in ('test','september') and policy_stop=='units4'").copy()
    daily["date"]=pd.to_datetime(daily.day);daily["week"]=daily.date.dt.to_period("W-SUN").dt.start_time
    weeks=pd.date_range(daily.week.min(),daily.week.max(),freq="W-MON")
    fig,ax=plt.subplots(2,1,figsize=(10.2,6.6),layout="constrained",gridspec_kw={"height_ratios":[1,1.1]})
    colors={"dollars":"#296289","prior_median_range":"#ad5730"}
    labels={"dollars":"Единица 1 USD","prior_median_range":"Единица по диапазону 60 прошлых минут¹"}
    for scale,color in colors.items():
        f=spot[spot.scale==scale].groupby("year")[["lower","upper"]].mean()
        xx=f.index.to_numpy();lo=f.lower.to_numpy()*100;hi=f.upper.to_numpy()*100
        ax[0].fill_between(xx,lo,hi,color=color,alpha=.24)
        ax[0].plot(xx,lo,color=color,marker="o",markersize=3.5,label=labels[scale])
        q=daily[daily.scale==scale].groupby("week").agg(known=("net","count"),days=("net","size"),pnl=("net","sum")).reindex(weeks)
        val=q.pnl.where(q.days.eq(q.known))
        ax[1].plot(weeks,val,color=color,marker="o",markersize=3.6,linewidth=1.5)
        incomplete=val.isna()
        ax[1].scatter(weeks[incomplete],np.full(incomplete.sum(),.045 if scale=="dollars" else .08),
                       transform=ax[1].get_xaxis_transform(),marker="x",s=33,color=color,zorder=5)
    ax[0].set(title="XAUUSD M1: доля возвратов после подтверждённого на закрытии сигнала",ylabel="Касание до следующих часов, %")
    ax[0].set_xticks(np.arange(2013,2027));ax[0].set_ylim(0,100)
    ax[0].legend(loc="upper left",ncol=2,fontsize=9,frameon=False)
    ax[1].set_title("GC: результат календарной недели после спреда, широкий фильтр и стоп 4 единицы")
    ax[1].set_ylabel("USD за унцию");ax[1].axhline(0,linewidth=.8,color="#646a70")
    ax[1].axvline(pd.Timestamp("2026-09-02"),color="#808080",ls=":",lw=1)
    ax[1].xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO,interval=2))
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    ax[1].set_xlabel("2026, понедельник недели; крест внизу — неполный расчёт или отсутствующий архив")
    for a in ax:
        a.spines[["top","right"]].set_visible(False);a.grid(axis="y",alpha=.22)
    fig.suptitle("Как единица движения переносится по годам и по неделям",fontsize=16)
    fig.text(.5,-.015,"¹ Медиана истинного диапазона 60 завершённых минут. Заливка на верхнем графике — возможные по OHLC касания; 2026 год по 10 сентября.",ha="center",fontsize=8)
    fig.savefig(DEST/"scale_over_time.png",dpi=150,bbox_inches="tight");plt.close(fig)


if __name__=="__main__":render()
