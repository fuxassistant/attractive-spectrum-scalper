"""Audit the native GC trade, quote discontinuity and hypothetical fill at the September news jump."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT,NS,index_at
from .source import OUT
from .target_meaning import LABELS,marks,print_target


def run():
    root=OUT/"scaled_gc/target_meaning";root.mkdir(exist_ok=True)
    day="2026-09-11";eid="2026-09-11_1789129500000000000_clock_+1"
    r=pd.read_parquet(OUT/"inputs/decisions.parquet").set_index("id").loc[eid]
    records=pd.read_parquet(OUT/"inputs/prints"/(day+".parquet"))
    raw,t,b,a,seg=book=tape(day)
    mid=(b+a)/20.
    i=index_at(raw,t,seg,r.signal);end=t.searchsorted(r.deadline_ns)
    passed=i+np.flatnonzero(mid[i:end]<r.center-.5)[0]
    stamp=t[passed];prior=t[passed-1]
    print_ns=print_target(records.ts_recv.to_numpy(),records.price.to_numpy(),r.signal,r.deadline_ns,r.center,.5)
    cash,clocks,status=marks(book,r.signal,r.deadline_ns,r.side,r.center,.5,np.inf,print_ns)
    near=records[records.ts_recv.between(stamp-50_000_000,stamp+50_000_000)]
    at=near[near.price.between(r.center-.5,r.center+.5)]
    trace=dict(id=eid,day=day,side=int(r.side),signal=int(r.signal),center=float(r.center),first_print_ns=int(print_ns),
               prior_quote_ns=int(prior),prior_bid=b[passed-1]/10.,prior_ask=a[passed-1]/10.,jump_quote_ns=int(stamp),
               after_bid=b[passed]/10.,after_ask=a[passed]/10.,native_segment_before=int(seg[passed-1]),
               native_segment_after=int(seg[passed]),nearby_prints=len(near),in_band_prints=at.to_dict("records"),
               hypothetical_outcomes=[dict(trigger=n,cash=float(x) if np.isfinite(x) else None,exit_ns=int(k),status=int(s))
                                      for n,x,k,s in zip(LABELS,cash,clocks,status)])
    (root/"september_jump.json").write_text(json.dumps(trace,indent=2))
    fig,(macro,micro)=plt.subplots(2,1,figsize=(11,7),layout="constrained")
    colors={65:"#a54f3f",66:"#287268",78:"#64666d"}
    for ax,start,stop,unit in ((macro,stamp-2*NS,stamp+20*NS,NS),
                                (micro,stamp-40_000_000,stamp+40_000_000,1_000_000)):
        lo=t.searchsorted(start);hi=t.searchsorted(stop)
        sub=np.arange(lo,hi)
        for ids in np.split(sub,np.flatnonzero(np.diff(seg[sub])!=0)+1):
            if not len(ids) or seg[ids[0]]<0:continue
            tx=(t[ids]-stamp)/unit
            ax.fill_between(tx,b[ids]/10.,a[ids]/10.,step="post",color="#4b6985",alpha=.22)
            ax.step(tx,(b[ids]+a[ids])/20.,where="post",color="#294a69",lw=.7,alpha=.85)
        tr=records[records.ts_recv.between(start,stop)]
        for side,q in tr.groupby("side"):
            ax.scatter((q.ts_recv-stamp)/unit,q.price,s=8,alpha=.4,c=colors[int(side)],rasterized=True)
        ax.axhspan(r.center-.5,r.center+.5,color="#a47b21",alpha=.24)
        ax.axvline(0,color="#595e63",ls="--",lw=.7)
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",alpha=.18);ax.set_ylabel("GC, USD/унц.")
    macro.set(xlabel="Секунды от изменения книги",title="Книга заявок и сделки, 11 сентября 2026, 12:30:01 UTC")
    micro.set(xlabel="Миллисекунды от изменения книги",title="Тот же переход за 80 мс")
    example=at.iloc[0]
    x=(example.ts_recv-stamp)/1e6
    micro.scatter([x],[example.price],marker="o",facecolors="none",edgecolors="#111",s=80,zorder=6)
    micro.annotate(f"Сделка {example.price:.1f}, {int(example['size'])} контракта",(x,example.price),
                   (x+8,example.price+6),arrowprops=dict(arrowstyle="->",color="#111"),fontsize=9)
    fig.suptitle("Лента сделок коснулась зоны, середина книги перескочила её",fontsize=16)
    fig.text(.5,-.015,"Синий коридор — bid/ask, линия — midpoint, точки — сделки, золотая полоса — POI ±0,50. Пропуски книги оставлены пустыми.",
             ha="center",fontsize=8)
    fig.savefig(root/"september_jump.png",dpi=150,bbox_inches="tight");plt.close(fig)


if __name__=="__main__":run()
