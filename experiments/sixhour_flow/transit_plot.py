"""Expose bid, ask, and the unexpected event-clock maturity of the March 6 training edge case."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at
from .features import OUT,NS
from .organizer import DEST


def run():
    date="2026-03-06";f=pd.read_parquet(DEST/(date+".parquet"))
    g=f[f.y_deadline-f.decision_ns<100_000_000]
    assert len(g)==1
    r=g.iloc[0];now=int(r.decision_ns);raw,t,b,a,seg=tape(date)
    times=[now,int(r.y_deadline),now+NS//10,now+2*NS//10]
    tags=["решение","12-й кирпич","вход","закрытие"]
    out=[]
    for stamp,tag in zip(times,tags):
        j=index_at(raw,t,seg,stamp);assert j>=0
        out.append(dict(action=tag,ns=stamp,offset_ms=(stamp-now)/1e6,bid=b[j]/10.,ask=a[j]/10.,
                        spread=(a[j]-b[j])/10.,mid=(a[j]+b[j])/20.))
    buy=out[-1]["bid"]-out[-2]["ask"];sell=out[-2]["bid"]-out[-1]["ask"]
    friction=(out[-2]["spread"]+out[-1]["spread"])/2;delta=out[-1]["mid"]-out[-2]["mid"]
    assert np.isclose(buy,delta-friction) and np.isclose(sell,-delta-friction)
    assert np.isclose(buy,r.y_with_fixed_100_cash if r.side==1 else r.y_against_fixed_100_cash)
    data=dict(date=date,symbol=r.symbol,side=int(r.side),states=out,long_cash=buy,short_cash=sell,
              midpoint_change=delta,two_fill_cost=friction,commission=0)
    (OUT/"transit_market.json").write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding="utf8")
    fig,ax=plt.subplots(figsize=(10.8,4.8),layout="constrained")
    lo=now-150_000_000;hi=now+260_000_000
    q=(t>=lo)&(t<=hi)&(seg==seg[index_at(raw,t,seg,now)])
    x=(t[q]-now)/1e6
    ax.fill_between(x,b[q]/10.,a[q]/10.,step="post",color="#cedde2",alpha=.75)
    ax.step(x,b[q]/10.,where="post",color="#38637b",lw=1.2,label="bid")
    ax.step(x,a[q]/10.,where="post",color="#995930",lw=1.2,label="ask")
    for k,record in enumerate(out):
        off=record["offset_ms"];ax.axvline(off,color="#4e575a",lw=.8,ls="--")
        ax.text(off+2,.97 if k%2==0 else .89,record["action"],transform=ax.get_xaxis_transform(),va="top",fontsize=9)
    ax.set_title(f"{r.symbol} · 6 марта 2026 · 08:30:01 Нью-Йорка",loc="left")
    ax.set_xlabel("Миллисекунды от публикации исходного Renko");ax.set_ylabel("USD/oz")
    ax.legend(loc="lower right");ax.grid(axis="y",alpha=.17)
    fig.savefig(OUT/"transit_market.png",dpi=140);plt.close(fig)


if __name__=="__main__":run()
