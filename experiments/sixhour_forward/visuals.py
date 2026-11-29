"""Four outcome-blind random weeks and paired native execution reveal."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT,NS,index_at
from .gc_scale import DEST,contact

OUT=DEST/"visual"


def pick():
    files=sorted((DEST/"days").glob("*.signals.parquet"))
    assert files[-1].name.startswith("2026-09-25")
    cols=["day","id","scale","bank","kind","center","signal","deadline","side","unit","clock","remain","peak"]
    data=pd.concat([pd.read_parquet(f,columns=cols) for f in files if f.name[:10]>="2026-06-01" and f.name[:10]<="2026-09-01"])
    data=data[(data.scale=="prior_median_range") & (data.bank=="clock")].sort_values(["day","signal","id"])
    wk=pd.to_datetime(data.day).dt.to_period("W-SUN")
    rng=np.random.default_rng(290611)
    chosen=sorted(rng.choice(wk.unique(),size=4,replace=False))
    result=[]
    for n,week in enumerate(chosen):
        subset=data[wk==week]
        row=subset.iloc[rng.integers(len(subset))].to_dict()
        row["case_id"]=f"p{n+1}"
        result.append(row)
    (OUT/"prefix_cases.json").write_text(json.dumps(dict(cases=result,selection="random 4 June–Aug weeks, then uniform eligible candidate; seed=290611"),indent=2))
    return result


def compress(t,mid,unit_ns):
    # Keep ordered local extrema and endpoints of every chart bucket.
    if len(t)<2:return np.arange(len(t))
    groups=np.r_[0,np.flatnonzero(np.diff(t//unit_ns)!=0)+1,len(t)]
    return np.unique([x for lo,hi in zip(groups,groups[1:]) for x in (lo,lo+np.argmin(mid[lo:hi]),lo+np.argmax(mid[lo:hi]),hi-1)])


def plot(row,reveal=False):
    case=row["case_id"];raw,t,b,a,seg=book=tape(row["day"]);mid=(b+a)/20.
    stamp=row["signal"];close=row["deadline"];side=row["side"];level=row["center"];unit=row["unit"];risk=4*unit
    i=index_at(raw,t,seg,stamp);j=index_at(raw,t,seg,stamp+LAT)
    live=(a[i] if side==1 else b[i])/10.
    end=t.searchsorted(close,"left");horizon=(close-stamp)/(60*NS)
    color="#234663";target="#22785c";stop="#a84136"
    fig,(ax,lower)=plt.subplots(2,1,figsize=(10,5.8),layout="constrained",gridspec_kw={"height_ratios":[3,1]})
    axis_time=lambda z:(z-stamp)/(60*NS)
    fig.suptitle(f"{case}  ·  GC | {row['day']} {pd.to_datetime(stamp,utc=True):%H:%M:%S} UTC | "+("покупка" if side==1 else "продажа"),fontsize=16)
    for panel,seconds in ((ax,25*60),(lower,90)):
        early=stamp-seconds*NS;later=stamp
        if reveal:later=close+LAT if panel is ax else min(close+LAT,stamp+120*NS)
        lo=t.searchsorted(early,"left");hi=t.searchsorted(later,"right")
        all_t=t[lo:hi];all_mid=mid[lo:hi]
        # Continuous lines stop at previous/next disconnected BBO epochs.
        for sl in np.split(np.arange(lo,hi),np.flatnonzero(np.diff(seg[lo:hi])!=0)+1):
            if not len(sl) or seg[sl[0]]<0:continue
            ix=sl[compress(t[sl],mid[sl],NS*3 if panel is ax else NS//4)]
            if panel is ax:
                panel.plot(axis_time(t[ix]),mid[ix],color=color,linewidth=.85)
            else:
                panel.step(axis_time(t[ix]),(a[ix]-b[ix])/10.,where="post",color="#ad7927",linewidth=1.)
        panel.axvline(0,color="#676d74",linestyle="--",linewidth=1.)
        panel.grid(axis="y",alpha=.22);panel.ticklabel_format(axis="y",useOffset=False,style="plain")
    ax.axhspan(level-.5*unit,level+.5*unit,alpha=.2,color=target,label="замороженная зона")
    ax.axhline(live-side*risk,color=stop,ls=":",label="проекция стопа от котировки решения")
    ax.scatter([0],[mid[i]],s=28,color=color,zorder=5)
    ax.set_ylabel("Цена GC, USD/унц.");lower.set_ylabel("Спред, USD/унц.");lower.set_xlabel("Минуты от решения, 0 = сигнал")
    ax.set_title(f"{row['clock']} | {row['kind']} | U = {unit:.2f} | R = {risk:.2f} | bid/ask {b[i]/10:.1f} / {a[i]/10:.1f} | до следующих часов {horizon:.1f} мин.",fontsize=10)
    data={}
    if reveal:
        intmid=b+a
        result={}
        for cap,name in ((risk,"stop"),(np.inf,"clock")):
            cash,exit_ns,status,mae=contact(book,intmid,i,end,stamp,close,side,int(np.rint(level*20)),int(np.rint(unit*10)),cap)
            ex=index_at(raw,t,seg,exit_ns) if exit_ns>=0 else -1
            price=(b[ex] if side==1 else a[ex])/10. if ex>=0 else np.nan
            result[name]=dict(pnl=cash if np.isfinite(cash) else None,end=exit_ns,status=status,mae=mae if np.isfinite(mae) else None,
                              exit=price if np.isfinite(price) else None)
            if ex>=0:
                ax.scatter([axis_time(exit_ns)],[price],s=55,c=stop if name=="stop" else target,
                           marker="x" if name=="stop" else "+",label="выход с 4U" if name=="stop" else "выход по зоне/часам",zorder=6)
        result["entry"]=(a[j] if side==1 else b[j])/10. if j>=0 else None
        result["entry_ns"]=stamp+LAT;result["side"]=side
        data=result
    ax.legend(loc="best",fontsize=8)
    folder=OUT/("outcome" if reveal else "prefix");folder.mkdir(exist_ok=True)
    fig.savefig(folder/(case+".png"),dpi=130);plt.close(fig)
    return data


def run(reveal=False):
    OUT.mkdir(parents=True,exist_ok=True)
    if reveal:assert (OUT/"blind_review.json").exists()
    cases=json.loads((OUT/"prefix_cases.json").read_text())["cases"] if (OUT/"prefix_cases.json").exists() else pick()
    details={row["case_id"]:plot(row,reveal) for row in cases}
    if reveal:(OUT/"executions.json").write_text(json.dumps(details,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--reveal",action="store_true");run(p.parse_args().reveal)
