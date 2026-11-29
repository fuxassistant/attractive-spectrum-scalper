"""An outcome-selected 90-minute illustration of recurring friction around a single B."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .build import CACHE, NS, OUT


def main():
    visits = pd.read_parquet(OUT/"visits.parquet")
    visits = visits[visits.selected & visits.split.eq("test")]
    coverage = pd.read_parquet(OUT/"visit_coverage.parquet")
    complete = set(coverage.loc[coverage.complete,"episode_id"])
    candidates = []
    for episode,group in visits.groupby("episode_id"):
        if episode in complete and {"FORWARD","BACK"}.issubset(group.release) and group.lag_min.max()>=60:
            candidates.append((len(group),episode))
    if not candidates:
        raise ValueError("No full 90m example with both directions and a late visit")
    episode = sorted(candidates)[len(candidates)//2][1]
    g = visits[visits.episode_id==episode].sort_values("visit")
    ep = g.iloc[0]
    s = pd.read_parquet(CACHE/ep.date/"seconds.parquet").query("t>=@ep.origin_ns and t<=@ep.origin_ns+5400*@NS")
    rel = (s.bid+s.ask)*.5*ep.side-ep.b_center*ep.side
    minute = (s.t-ep.origin_ns)/(60*NS)
    fig,(ax,bar) = plt.subplots(2,1,figsize=(12.8,5.9),sharex=True,height_ratios=[4,1])
    ax.plot(minute,rel,color="#273d50",lw=.9,label="Середина bid/ask относительно B")
    ax.axhspan(-.5,.5,color="#95a6ab",alpha=.22,label="Полоса POI B")
    for level in (-1.5,1.5):
        ax.axhline(level,color="#667a84",lw=.7,ls="--")
    styles = {"FORWARD":("^","#12715a","Выход по исходной стороне"),
              "BACK":("v","#b0443a","Выход против исходной стороны"),
              "NEW_VISIT":("D","#7d46a4","Следующая вязкость")}
    labels=set()
    for r in g.itertuples():
        begin = r.lag_min
        end = begin + r.observed_active_sec/60
        bar.barh([.48],[end-begin],left=begin,height=.52,color="#f3cc76",edgecolor="#9b792e",lw=.6)
        bar.text(begin,.82,str(r.visit),ha="center",fontsize=8)
        if r.release not in styles:
            continue
        mark,color,title = styles[r.release]
        at = s.t.searchsorted(r.release_ns)
        ax.scatter((r.release_ns-ep.origin_ns)/(60*NS),rel.iloc[at],s=43,color=color,marker=mark,
                   linewidths=.5,edgecolors="white",zorder=5,label=title if title not in labels else "")
        labels.add(title)
    for a in (ax,bar):
        a.spines[["top","right"]].set_visible(False)
        a.grid(axis="x",alpha=.15)
    ax.set_ylabel("Ход от B по стороне позиции, USD/oz")
    bar.set_ylabel("Вязкость")
    bar.set_yticks([])
    bar.set_ylim(0,1.1)
    bar.set_xlim(0,90)
    bar.set_xticks(np.arange(0,91,10))
    bar.set_xlabel("Минуты после первого тейка")
    ax.legend(loc="best",ncol=2,fontsize=8,frameon=True,facecolor="white",framealpha=.95)
    side = "LONG" if ep.side==1 else "SHORT"
    time = pd.Timestamp(ep.origin_ns,tz="UTC").strftime("%Y-%m-%d %H:%M:%S")
    fig.suptitle(f"{time} UTC  ·  {side}  ·  B={ep.b_center:.1f} USD/oz",fontsize=13,fontweight="bold")
    fig.tight_layout(rect=(0,0,1,.95))
    fig.savefig(OUT/"friction_90m.png",dpi=140)
    plt.close(fig)
    receipt = dict(episode_id=episode,eligible=len(candidates),visit_count=len(g),
                   selection="median by (visit count, episode ID) among known selected test paths with both directional releases and a visit after 60 min")
    (OUT/"friction_figure.json").write_text(json.dumps(receipt,indent=2))
    print(receipt)


if __name__=="__main__":
    main()
