"""Four reproducibly sampled untouched-at-read session-edge decisions and their native reveals."""
import argparse
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiments.brick_risk_player.build import tape
from experiments.session_poi_profile.build import PHASES,boundaries
from .features import OUT,NS,market_folder,trades_source
from .session_edges import EDGES

VIS=OUT/"edge_visual"
COLS=["uid","date","decision_ns","kind","phase","outward","center","trial","accepted","incoming","unit","age","z","initial"]


def select():
    offers=[]
    for p in sorted(EDGES.glob("*.parquet")):
        if "2026-06-01"<=p.stem<="2026-08-28" and "uid" in pq.ParquetFile(p).schema.names:
            offers.append(pd.read_parquet(p,columns=COLS))
    f=pd.concat(offers).query("kind=='edge' and initial==0").copy()
    f["week"]=pd.to_datetime(f.date).dt.to_period("W").astype(str)
    cal=pd.read_csv(OUT/"calendar_days.csv").query("'2026-06-01'<=date<='2026-08-28'")
    weeks=np.unique(pd.to_datetime(cal.groupby('week').filter(lambda z:len(z)==5).date).dt.to_period("W").astype(str))
    rng=np.random.default_rng(83017)
    selected=sorted(rng.choice(weeks,4,replace=False));rows=[]
    for i,w in enumerate(selected):
        g=f[f.week.eq(w)&f.outward.eq(1 if i%2==0 else -1)&(f.trial.eq(1) if i<2 else f.trial.ge(2))]
        if g.empty:g=f[f.week==w]
        g=g.sort_values(["decision_ns","outward"])
        rows.append(dict(case_id=f"edge{i+1}",**g.iloc[rng.integers(len(g))].to_dict()))
    return pd.DataFrame(rows)


def graph(r,reveal):
    now=int(r.decision_ns);day=r.date;sd=market_folder(day)
    s=pd.read_parquet(sd/"seconds.parquet",columns=["t","bid","ask"])
    tr=pd.read_parquet(trades_source(day),columns=["ts_recv","size","side"])
    c=boundaries(day);phase=PHASES.index(r.phase);start=int(c[phase-1]);opened=int(c[phase]);y=r.center
    fig,ax=plt.subplots(3,1,figsize=(9.8,7.5),height_ratios=[1,1.8,.6],layout="constrained")
    phase_labels={"London":"Лондон","Overlap":"перекрытие","NY":"Нью-Йорк"}
    title=f"{r.case_id}   {day}   {phase_labels[r.phase]}   {pd.Timestamp(now,unit='ns',tz='UTC'):%H:%M:%S} UTC"
    cut=s[s.t.between(start,now)].iloc[::20]
    ax[0].plot((cut.t-now)/(60*NS),(cut.bid+cut.ask)/2,color="#405e78",lw=.9)
    ax[0].axvspan((start-now)/(60*NS),(opened-now)/(60*NS),color="#c6d3d2",alpha=.4)
    ax[0].axhline(y,color="#935b21",lw=1)
    ax[0].set_title(title,loc="left",fontsize=13)
    ax[0].set_xlabel("Минуты от решения. Серым отмечена уже завершившаяся фаза")
    stop=now
    if reveal:
        path=EDGES/(day+".parquet");rare=pd.read_parquet(path)
        rr=rare[(rare.uid==r.uid)&(rare.kind==r.kind)&(rare.outward==r.outward)].iloc[0]
        stop=min(int(rr.deadline+NS),now+1800*NS)
    q=s[s.t.between(now-180*NS,stop)]
    raw,native,bb,aa,_=tape(day);at=native.searchsorted(now,"right")-1
    assert raw[raw.searchsorted(now,"right")-1]==now
    signal_mid=(aa[at]+bb[at])/20.
    assert abs(signal_mid-(r.center+r.outward*r.z))<1e-6
    ax[0].scatter(0,signal_mid,color="#222",marker="D",s=15,zorder=3)
    x=(q.t-now)/NS
    ax[1].fill_between(x,q.bid,q.ask,color="#a3bbcb",alpha=.45)
    ax[1].plot(x,(q.bid+q.ask)/2,color="#23445e",lw=1.)
    ax[1].vlines(0,bb[at]/10.,aa[at]/10.,color="#222",lw=2.2,zorder=6)
    ax[1].scatter(0,signal_mid,color="#222",marker="D",s=30,zorder=6,label="mid точного решения")
    br=pd.read_parquet(sd/"bricks.parquet").query("sc==100 and @now-180*@NS<=t<=@stop")
    ax[1].scatter((br.t-now)/NS,br.px,color="#795990",s=14,marker="s")
    for offset,color,label in ((0,"#956326","граница"),(2,"#36755b","наружу на 2"),(-2,"#a14d49","внутрь на 2")):
        ax[1].axhline(y+offset*r.outward,color=color,ls="--",lw=.9,label=label)
    ax[1].axhspan(y-.75,y+.75,color="#e6d4b5",alpha=.25)
    ax[1].axvline(0,color="#333",lw=.8)
    label="верх" if r.outward>0 else "низ"
    hist="да" if r.accepted else "нет"
    ax[1].set_title(f"{label} {y:.2f} USD/oz · визит №{r.trial} · принятие снаружи раньше — {hist}",fontsize=11,loc="left")
    ax[1].legend(loc="best",ncol=3,fontsize=8)
    ax[1].set_ylabel("GC, USD/oz")
    vt=tr[tr.ts_recv.between(now-180*NS,stop)].copy();vt["bin"]=np.floor((vt.ts_recv-now)/NS/5)*5+2.5
    vt["buy"]=np.where(vt.side==66,vt["size"],0);vt["sell"]=np.where(vt.side==65,vt["size"],0)
    v=vt.groupby("bin")[["buy","sell"]].sum()
    ax[2].bar(v.index,v.buy,width=4,color="#3f806b");ax[2].bar(v.index,-v.sell,width=4,color="#ac6452")
    ax[2].set_ylabel("контракты\nза 5 с");ax[2].set_xlabel("Секунды от решения");ax[2].sharex(ax[1])
    if reveal:
        ax[2].set_title(f"Нативная выплата наружу {rr.push:+.2f} · внутрь {rr.fade:+.2f} USD/oz",fontsize=10,loc="left")
    for a in ax:a.grid(axis="y",alpha=.17)
    base=VIS/("outcome" if reveal else "prefix");base.mkdir(exist_ok=True,parents=True)
    fig.savefig(base/(r.case_id+".png"),dpi=125);plt.close(fig)


def run(reveal=False):
    VIS.mkdir(exist_ok=True,parents=True)
    if reveal:cases=pd.read_json(VIS/"case_index.json",convert_dates=False)
    else:
        cases=select();cases.to_json(VIS/"case_index.json",orient="records",indent=2)
        (VIS/"prefix_cases.json").write_text(json.dumps({"case_ids":cases.case_id.tolist()}),encoding="utf8")
    for r in cases.itertuples():graph(r,reveal)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--reveal",action="store_true");run(p.parse_args().reveal)
