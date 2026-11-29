"""Relate physical duration to the number of real printed bodies required for a touch."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"research_results/renko_passage_atlas"
DEST=DATA/"clock"


def main():
    clocks=pd.read_parquet(DEST/"arrival.parquet")
    labels=pd.read_parquet(DATA/"paths.parquet",columns=["origin_id","long_hit8_ns","short_hit8_ns"])
    oot=pd.read_parquet(ROOT/"research_results/gc_weekly_sequence_20261124/evaluation/ledger.parquet",columns=["origin_id"])
    data=clocks.merge(oot,validate="one_to_one").merge(labels,on="origin_id",validate="one_to_one")
    assert len(data)==44200
    bins=[0,15,60,300,900,1800]
    names=["≤15 с","15–60 с","1–5 мин","5–15 мин","15–30 мин"]
    stats=[]
    fig,axes=plt.subplots(1,2,figsize=(10.7,3.7),sharey=True,layout="constrained")
    for ax,step in zip(axes,(2,5)):
        subset=data[data.scale==step]
        for offset,side,color in [(-.1,"long","#147958"),(.1,"short","#b8513c")]:
            t=(subset[f"{side}_hit8_ns"]-subset.entry_ns)/1e9
            for j in range(len(names)):
                mask=(t>bins[j]) & (t<=bins[j+1])
                group=subset.loc[mask,f"{side}8_s{step}_bodies"].dropna()
                if group.empty: continue
                low,mid,high=group.quantile([.25,.5,.75])
                stats.append(dict(renko_step=step,side=side,from_seconds=bins[j],to_seconds=bins[j+1],
                                  hit_clocks=len(group),median_bodies=mid,p25=low,p75=high))
                ax.errorbar(j+offset,mid,yerr=[[mid-low],[high-mid]],fmt="o",ms=6,elinewidth=2,
                            capsize=3.5,color=color,label=side.upper() if j==0 else None)
        ax.set_title(f"Открытия на Re {step}",loc="left",fontsize=13)
        ax.set_xticks(range(5),names,fontsize=9)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
        ax.legend(frameon=False,loc="upper left",fontsize=9)
        ax.set_xlabel("Время первого исполнимого +8 USD/oz")
    axes[0].set_ylabel("Тела Renko до касания, медиана и 25–75%")
    axes[0].set_ylim(bottom=0)
    fig.savefig(DEST/"atlas.png",dpi=155)
    plt.close(fig)
    pd.DataFrame(stats).to_csv(DEST/"by_time.csv",index=False)


if __name__=="__main__":
    main()
