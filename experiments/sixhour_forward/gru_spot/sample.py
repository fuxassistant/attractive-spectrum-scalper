"""Describe selection by spot archive availability and visualize matched instructions."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .market import DEST,RUN,WEEKS


def run():
    weekly=pd.read_csv(RUN/"weekly_results.csv").query("policy=='enriched_adaptive' and full_calendar_week").copy()
    weekly=weekly.set_index(pd.to_datetime(weekly.week)).sort_index()
    target=pd.to_datetime(WEEKS)
    relative=(target-target[0]).days
    samples=[]
    for date in weekly.index:
        ix=date+pd.to_timedelta(relative,unit="D")
        if np.all(ix.isin(weekly.index)):
            sub=weekly.loc[ix]
            samples.append(dict(first=str(date.date()),last=str(ix[-1].date()),net=sub.net_pnl.sum(),
                median=sub.net_pnl.median(),positive=sub.net_pnl.gt(0).sum()))
    windows=pd.DataFrame(samples)
    actual=windows[windows["first"]==WEEKS[0]].iloc[0]
    windows.to_csv(DEST/"source_sampling_windows.csv",index=False)
    e=pd.read_parquet(DEST/"fixed_episodes.parquet").query("model=='enriched_adaptive' and episode>=0")
    e=e[e.spot_held_gap.notna()]
    q=e.dropna(subset=["spot","gc_top"]).reset_index(drop=True)
    stats=dict(eligible_source_weeks=len(weekly),matched_shapes=len(windows),matched_shape_net=float(actual.net),
        matched_shape_median=float(actual["median"]),count_net_at_or_worse=int((windows.net<=actual.net+1e-8).sum()),
        count_median_at_or_worse=int((windows["median"]<=actual["median"]+1e-8).sum()),
        count_all_four_nonpositive=int(windows.positive.eq(0).sum()),source_to_spot_pearson=float(q.source.corr(q.spot)),
        gc_to_spot_pearson=float(q.gc_top.corr(q.spot)),spot_minus_gc_p10=float((q.spot-q.gc_top).quantile(.1)),
        spot_minus_gc_p50=float((q.spot-q.gc_top).median()),spot_minus_gc_p90=float((q.spot-q.gc_top).quantile(.9)))
    (DEST/"sample.json").write_text(json.dumps(stats,indent=2))
    fig,axes=plt.subplots(2,2,figsize=(11.2,6.8),layout="constrained",sharey=True)
    for ax,week in zip(axes.flat,WEEKS):
        g=q[q.week==week].sort_values(["day","episode"])
        all_count=int((e.week==week).sum())
        for col,label,color in (("source","Исходный M3","#111827"),("spot","cTrader DOM","#147c59"),("gc_top","GC BBO","#bf6623")):
            ax.plot(np.arange(len(g)+1),np.r_[0,g[col].cumsum()],label=label,color=color,lw=1.75)
        ax.axhline(0,color="#adb1b9",lw=.7)
        ax.set_title(f"С {week[8:10]}.{week[5:7]} · общих эпизодов {len(g)} из {all_count}",loc="left",fontsize=10)
        ax.grid(axis="y",color="#e8eaed")
        ax.spines[["right","top"]].set_visible(False)
    axes[0,0].legend(frameon=False,fontsize=9)
    fig.suptitle("Исходные команды GRU на трёх лентах",fontsize=16)
    fig.supxlabel("Завершённые эпизоды от FLAT до FLAT с известными исполнениями на обеих площадках",fontsize=10)
    fig.supylabel("Накоплено, USD на единицу позиции",fontsize=10)
    fig.savefig(DEST/"matched_weeks.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":run()
