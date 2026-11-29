"""Plot one already disclosed, outcome-selected example of the equity-conditioned policy."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as dates
import matplotlib.pyplot as plt
import pandas as pd

from .market import DEST


def run():
    root=DEST/"account_coordinate"
    d=pd.read_parquet(root/"correctday_seed31_oneway0.225/actions.parquet",
        filters=[("day","=","2026-09-04"),("anchor","=","common_10000")])
    d=d[d["head"].eq(d.hurdle)&d["head"].isin(["actual","constant_10000"])]
    state=d.pivot(index="available_ms",columns="head",values="position").sort_index()
    data=pd.read_parquet(DEST/"schedule.parquet",columns=["available_ms","decision_bid","decision_ask","fill_one_bid"])
    case=state.join(data.set_index("available_ms")).reset_index()
    case.index=pd.to_datetime(case.available_ms,unit="ms",utc=True)
    case=case.loc["2026-09-04 08:00":"2026-09-04 13:00"]
    fig,(ax,positions)=plt.subplots(2,1,figsize=(9.3,5.7),sharex=True,gridspec_kw={"height_ratios":[3,1]},layout="constrained")
    mid=(case.decision_bid+case.decision_ask)/2
    ax.plot(case.index,mid,color="#364958",linewidth=1.6)
    for hour,color,label,offset in (("09:00","#086753","Фиксированная координата\nвход 4 477,80",(9,9)),
                                    ("12:33","#943c23","Текущий капитал\nвход 4 383,84",(-13,20))):
        x=pd.Timestamp("2026-09-04 "+hour,tz="UTC")
        y=case.loc[x,"fill_one_bid"]
        ax.scatter([x],[y],color=color,s=36,zorder=3)
        ax.annotate(label,(x,y),xytext=offset,textcoords="offset points",
            ha="left" if offset[0]>0 else "right",color=color,fontsize=9,
            bbox={"boxstyle":"round,pad=.25","facecolor":"white","edgecolor":"none","alpha":.9})
        ax.axvline(x,color=color,alpha=.25,linewidth=1)
    ax.set_ylabel("Цена золота, USD/oz")
    ax.set_title("Один и тот же GRU вошёл в SHORT с разницей 3 ч 33 мин",loc="left",fontweight="bold",fontsize=14)
    positions.step(case.index,case.constant_10000.astype(float)-.025,where="post",color="#086753",linewidth=2,label="В голове постоянно $10 000")
    positions.step(case.index,case.actual.astype(float)+.025,where="post",color="#943c23",linewidth=1.6,linestyle="--",label="В голове фактическая equity")
    positions.set_yticks([-1,0,1],["SHORT","FLAT","LONG"])
    positions.set_ylim(-1.2,1.25)
    positions.xaxis.set_major_formatter(dates.DateFormatter("%H:%M"))
    positions.legend(loc="upper left",ncols=2,frameon=False,fontsize=8)
    positions.set_xlabel("4 сентября 2026, UTC · нативные котировки cTrader на тактах M3")
    for axis in (ax,positions):
        axis.spines[["top","right"]].set_visible(False)
        axis.grid(axis="y",color="#dbe2e5",linewidth=.6)
    fig.savefig(root/"equity_case_2026-09-04.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":run()
