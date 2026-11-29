"""Draw four predetermined weekly examples using only published prefix state, then reveal."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .dataset import DayView,OUT,RES,NS
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at,LAT
from experiments.poi_reversal_cost.contact import exit_contact


VIS=OUT/"four_weeks"


def cases():
    cols=["id","day","split","bank","mode","radius","signal","side","kind","clock","remain","spread","eff",
          "minutes","seconds","peak"]
    g=pd.read_parquet(RES/"poi_reversal_cost/signals.parquet",columns=cols).query(
        "split=='test' and bank=='clock' and mode=='turn2' and radius==4").copy()
    g["week"]=pd.to_datetime(g.day).dt.to_period("W-SUN").astype(str)
    # Dates and directions chosen without returns, fill or predicted values.
    rng=np.random.default_rng(28433011)
    weeks=sorted(rng.choice(sorted(g.week.unique()),size=4,replace=False))
    rows=[]
    for i,w in enumerate(weeks):
        pool=g[g.week.eq(w)&g.side.eq([1,-1,1,-1][i])].sort_values(["day","signal","id"])
        rows.append(pool.iloc[rng.integers(len(pool))])
    sample=pd.DataFrame(rows)
    extra=pd.read_parquet(RES/"poi_return_trend/events.parquet",columns=["event_id","center","deadline_ns","symbol"])
    return sample.merge(extra,left_on="id",right_on="event_id",validate="one_to_one").reset_index(drop=True)


def render(action):
    VIS.mkdir(parents=True,exist_ok=True)
    if action=="outcome" and not (VIS/"blind_review.json").is_file(): raise RuntimeError("unsealed review")
    dest=VIS/action
    dest.mkdir(exist_ok=True)
    picks=cases()
    meta=[]
    ep=pd.read_parquet(RES/"session_poi_profile/episodes.parquet",
                       columns=["n","id","day","ns","center","stage","kind","side","remaining","spread"])
    for i,r in enumerate(picks.itertuples()):
        cid=f"c{i+1:02}"
        d=tape(r.day);raw,t,b,a,seg=d
        view=DayView(r.day,ep[ep.day.eq(r.day)],d)
        k=index_at(raw,t,seg,r.signal);start=r.signal-12*60*NS
        end=r.signal if action=="prefix" else r.deadline_ns
        p=t.searchsorted([start,end],side="right");ix=np.arange(p[0],p[1])
        time=(t[ix]-r.signal)/60/NS
        mid=(a[ix]+b[ix])/20
        mid[seg[ix]!=seg[k]]=np.nan
        x=view.s; x=x[(x.t>start)&(x.t<=end)]
        gx=(x.t.to_numpy()-r.signal)/60/NS
        entry0=(a[k] if r.side==1 else b[k])/10
        fig,(ax,ax2)=plt.subplots(2,1,figsize=(9,5.2),height_ratios=[3,1],sharex=True)
        ax.plot(time,mid,linewidth=.7,color="#36556c",label="Midpoint GC")
        ax.fill_between(time,b[ix]/10,a[ix]/10,color="#709bc2",alpha=.22,linewidth=0,label="Bid/ask")
        ax.plot(gx,x.vw300,color="#8e53b0",linewidth=1.15,label="VWAP 5 мин")
        ax.axhspan(r.center-.5,r.center+.5,color="#2c9c70",alpha=.18,label=f"Цель {r.center:g} ±0,5")
        ax.axhline(entry0-r.side*4,color="#bd5451",ls="--",lw=1,label="Стоп 4 от сигнальной цены")
        if action=="prefix":
            ax.scatter([0],[entry0],s=36,color="#cd7b19",label="Наблюдаемая сторона входа",zorder=4)
            mt,px,_,mz=view.marks
            keep=(mt>start)&(mt<=r.signal)&(mz[:,0]>=2)
            ax.scatter((mt[keep]-r.signal)/60/NS,px[keep],marker="D",s=19,color="#527f6b",
                       label="Публикации Renko 2 и 5",zorder=4)
        else:
            e=index_at(raw,t,seg,r.signal+LAT)
            paid=(a[e] if r.side==1 else b[e])/10
            net,ex,status=exit_contact(d,r.signal,r.deadline_ns,r.side,r.center,4.)
            ax.scatter([(r.signal+LAT-r.signal)/60/NS],[paid],color="#cd7b19",s=44,label="Исполнен вход",zorder=5)
            if ex>=0:
                ax.scatter([(ex-r.signal)/60/NS],[paid+r.side*net],marker="X",color="#bb474e",s=54,label="Исполнен выход",zorder=5)
            ax.axvline(0,color="#444",ls=":",lw=.85)
        # Ten-second signed aggressive-volume buckets, each label lies at its right edge.
        edges=np.arange(start,end+1,10*NS)
        flow=[view.flow.flow(s-10*NS,s)[-1] for s in edges]
        ax2.bar((edges-r.signal)/60/NS,flow,width=9/60,color=["#478d78" if v>0 else "#bf746e" for v in flow])
        ax2.axhline(0,color="#777",linewidth=.6)
        ax.set_ylabel("USD за унцию");ax2.set_ylabel("Контракты\nBUY − SELL");ax2.set_xlabel("Минуты от сигнала")
        when=pd.Timestamp(r.signal,unit="ns",tz="UTC").strftime("%Y-%m-%d %H:%M:%S")
        side="LONG" if r.side==1 else "SHORT"
        title=f"{cid.upper()}   {when} UTC · {side} · {r.clock} · {r.kind}"
        subtitle=f"До ориентира {r.minutes:.1f} мин   |   путь до края {r.remain:.2f}   |   спред {r.spread:.2f}"
        if action=="outcome":
            subtitle+=f"   |   итог {net:+.2f}  ({ {0:'час',1:'зона',2:'стоп',-1:'пробел'}[status] })"
        ax.set_title(title+"\n"+subtitle,loc="left",fontsize=11)
        ax.legend(ncol=2,loc="best",fontsize=7.5)
        for aa in (ax,ax2): aa.grid(alpha=.15);aa.spines[["right","top"]].set_visible(False)
        fig.tight_layout();fig.savefig(dest/(cid+".png"),dpi=120);plt.close(fig)
        info=dict(case_id=cid,day=r.day,id=r.id,week=r.week,side=side,source_symbol=r.symbol,
                  signal=int(r.signal),decision_second=(r.signal%(86400*NS))/NS,center=r.center,
                  remaining_distance=r.remain,minutes_left=r.minutes,snapshot_spread=r.spread)
        if action=="outcome":
            deep,ee,_=exit_contact(d,r.signal,r.deadline_ns,r.side,r.center,np.inf)
            info.update(paid=paid,exit_ns=int(ex),cash=net,status=int(status),uncapped=deep)
        meta.append(info)
    (VIS/(action+"_cases.json")).write_text(json.dumps({"cases":meta},indent=2),encoding="utf8")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=["prefix","outcome"])
    render(cli.parse_args().action)
