"""Use the original four random weeks and select a reached zone in each before reading its next path."""
import argparse
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.brick_risk_player.build import tape
from .dataset import NS,OUT
from .visual import cases


def sample():
    p=pd.read_parquet(OUT/"touch_prefixes.parquet")
    f=pd.read_parquet(OUT/"mirror_paths.parquet",columns=["id","day","signal","deadline","side","kind","clock","center"])
    g=p.merge(f,on=["id","day"],validate="one_to_one")
    g=g[g.contact_state.eq(1)]
    g["week"]=pd.to_datetime(g.day).dt.to_period("W-SUN").astype(str)
    rng=np.random.default_rng(281109)
    chosen=[]
    for week in cases().week:
        v=g[g.week.eq(week)].sort_values(["contact","id"])
        chosen.append(v.iloc[rng.integers(len(v))])
    return pd.DataFrame(chosen)


def run(show_outcome):
    draw=sample()
    if show_outcome and not (OUT/"touch_blind_review.json").exists():raise ValueError("Unrecorded decision review")
    fig,axes=plt.subplots(2,2,figsize=(14.,8.6),layout="constrained")
    rng=[]
    race=None
    if show_outcome:race=pd.read_parquet(OUT/"touch_races.parquet").query("anchor=='edge'")
    for n,((_,r),ax) in enumerate(zip(draw.iterrows(),axes.flat),1):
        raw,t,b,a,seg=tape(r.day)
        contact=int(r.contact)
        lo=int(max(r.signal-3*60*NS,contact-30*60*NS))
        hi=int(r.deadline if show_outcome else contact)
        i,j=t.searchsorted([lo,hi],side="right")
        stamp=t[i:j];mid=(a[i:j]+b[i:j])/20.
        visible=seg[i:j]==seg[t.searchsorted(contact,"right")-1]
        x=(stamp-contact)/60/NS
        y=r.side*(mid-r.edge)
        ax.plot(x,np.where(visible,y,np.nan),color="#35586d",lw=.75)
        ax.fill_between(x,np.where(visible,y-(a[i:j]-b[i:j])/20.,np.nan),
                        np.where(visible,y+(a[i:j]-b[i:j])/20.,np.nan),color="#597d99",alpha=.11,lw=0)
        ax.axhspan(0,1,color="#509778",alpha=.20)
        ax.axvline(0,lw=.8,color="#404040")
        ax.scatter([0],[r.overshoot],s=23,color="#145c45",zorder=3)
        if r.signal>=lo:
            ix=t.searchsorted(r.signal,"right")-1
            ax.scatter([(r.signal-contact)/60/NS],[r.side*((a[ix]+b[ix])/20.-r.edge)],
                       marker="D",color="#b0641d",s=22,zorder=3)
        reference=dict(id=r.id,day=r.day,case=n,signal=int(r.signal),contact=contact,side=int(r.side),
                       kind=r.kind,clock=r.clock,route_seconds=float(r.route_seconds),adverse=float(r.route_adverse),
                       forward_steps=int(r.forward_steps),back_steps=int(r.back_steps),run=int(r.consecutive_steps),
                       spread=float(r.contact_spread),edge=float(r.edge),remaining_minutes=float(r.contact_minutes))
        if show_outcome:
            rows=race[race.id.eq(r.id)].sort_values("radius")
            for z in rows.itertuples():
                if z.status>0:
                    ix=t.searchsorted(z.cross,"right")-1
                    ax.scatter([(z.cross-contact)/60/NS],[r.side*((a[ix]+b[ix])/20.-r.edge)],
                              s=30,marker="o" if z.status==1 else "x",color="#268258" if z.status==1 else "#b64244")
            reference["races"]=rows[["radius","status","continuation","recoil","cross"]].to_dict("records")
        title=f"{n}. {r.day} · {r.kind} · {r.clock} · "+("снизу" if r.side>0 else "сверху")
        ax.set_title(title,fontsize=11)
        ax.set_xlabel("Минуты относительно первого касания")
        ax.set_ylabel("Ход к POI от края, USD/унцию")
        ax.grid(alpha=.17)
        rng.append(reference)
    stage="outcome" if show_outcome else "prefix"
    fig.suptitle("Движение при касании и после него" if show_outcome else "Первое касание зоны · рынок виден только до вертикальной линии",fontsize=14)
    fig.savefig(OUT/("touch_four_"+stage+".png"),dpi=125)
    plt.close(fig)
    (OUT/("touch_four_"+stage+".json")).write_text(json.dumps(rng,ensure_ascii=False,indent=2),encoding="utf8")


if __name__=="__main__":
    arg=argparse.ArgumentParser();arg.add_argument("phase",choices=["prefix","outcome"])
    run(arg.parse_args().phase=="outcome")
