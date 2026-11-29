"""Render the actual market prefix and the same leg tensor given to the GRU."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from experiments.small_take_player.inputs import folder
from .features import OUT,NS
from .legs import LEG,SCALES,NLEGS
from .organizer import DEST


def run():
    # Deterministic reference to the first blind week's chart, independent of its later result.
    case=pd.read_json(OUT/"visual"/"case_index.json").iloc[0]
    f=pd.read_parquet(DEST/(case.date.strftime("%Y-%m-%d")+".parquet") if hasattr(case.date,"strftime") else DEST/(case.date+".parquet"))
    f=f.sort_values("decision_ns").reset_index(drop=True)
    i=int(np.argmin(np.abs(f.decision_ns.to_numpy()-case.decision_ns)))
    r=f.iloc[i];day=r.date;now=r.decision_ns
    with np.load(LEG/(day+".npz")) as d:
        pos=np.flatnonzero(d["decision_ns"]==now)[0]
        x=d["tokens"][pos]
    s=pd.read_parquet(folder(day)/"seconds.parquet",columns=["t","bid","ask"])
    q=s[(s.t>=now-1200*NS)&(s.t<=now)]
    b=pd.read_parquet(folder(day)/"bricks.parquet").query("sc in (100,200)")
    b=b[(b.t>=now-1200*NS)&(b.t<=now)]
    fig=plt.figure(figsize=(12,7.6),layout="constrained")
    gs=fig.add_gridspec(2,1,height_ratios=[1.45,1.1]);ax=fig.add_subplot(gs[0]);tab=fig.add_subplot(gs[1])
    t=(q.t-now)/NS/60
    ax.fill_between(t,q.bid,q.ask,color="#9fc2d0",alpha=.28)
    ax.plot(t,(q.bid+q.ask)/2,color="#183a51",lw=1.1,label="mid и спред")
    for sc,m,c in ((100,"s","#9467ad"),(200,"o","#317b77")):
        hit=b[b.sc==sc]
        ax.scatter((hit.t-now)/NS/60,hit.px,s=16 if sc==100 else 26,marker=m,c=c,label=f"закрытия Renko {sc/100:g}")
    for v,tag,c in ((r.dwell_center,"максимум стояния","#7d513b"),(r.volume_center,"максимум объёма","#577442")):
        ax.axhline(v,color=c,lw=1.2,ls="--",label=f"{tag} {v:g}")
    ax.scatter(0,r.mid,marker="D",s=40,c="#18232b",zorder=5,label="момент решения")
    stamp=pd.Timestamp(now,unit="ns",tz="UTC").strftime("%d.%m.%Y %H:%M:%S UTC")
    ax.set_title(f"{r.symbol}   {stamp}   ·   только доступная история",loc="left")
    ax.set_xlabel("Минуты до решения");ax.set_ylabel("USD/oz");ax.grid(alpha=.15);ax.legend(ncol=3,fontsize=8)
    tab.set_xlim(-.5,5.5);tab.set_ylim(3.5,-.5)
    for si,sc in enumerate(SCALES):
        for j in range(NLEGS):
            v=x[si,j]
            if np.isfinite(v[0]):
                delta=v[1]*r.unit*r.side
                qty=np.expm1(v[4]);seconds=np.expm1(v[3])
                color="#d6e8df" if delta>0 else "#eedad3" if delta<0 else "#e9e9e8"
                amount=f"{qty:,.0f}".replace(","," ")
                duration="<1 с" if 0<seconds<1 else f"{seconds:.0f} с"
                label=f"{delta:+.1f} USD   {amount} контр.\n{duration}"
            else:
                color="#ededed";label="нет истории"
            tab.add_patch(Rectangle((j-.5,si-.5),1,1,facecolor=color,edgecolor="white",lw=2))
            tab.text(j,si,label,ha="center",va="center",fontsize=8.2,color="#1f2d2d")
    tab.set_xticks(range(6),["−5","−4","−3","−2","−1","текущая часть"])
    tab.set_yticks(range(4),[f"Renko {sc/100:g}" for sc in SCALES])
    tab.tick_params(length=0);tab.set_title("Шесть ног на каждой шкале, закрытые ноги слева",loc="left")
    tab.set_xlabel("Изменение цены, прошедший объём и длительность. Крупные шкалы могут начинаться левее верхнего графика.")
    for edge in tab.spines.values():edge.set_visible(False)
    fig.savefig(OUT/"actual_leg_tensor.png",dpi=140);plt.close(fig)
    (OUT/"leg_example.json").write_text(json.dumps(dict(uid=r.uid,date=day,scales=list(SCALES),source="nearest event to first blind figure",
        centers=[float(r.dwell_center),float(r.volume_center)]),indent=2),encoding="utf8")


if __name__=="__main__":
    run()
