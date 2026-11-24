"""Blind entry pictures from real, pre-March repeated rotations; reveal after sealed review."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.amplitude_oracle_v1 import episodes,kernel
from experiments.amplitude_oracle_v1.run import sha256
from .quote_null_data import write_json
from .rotation_data import NS
from . import rotation_play as p
from .rotation_learn import account


def choose(base):
    # First draft had two prefixes from the same November 3 game; the longer
    # prefix exposed the other decision's future. Exclude that date for review.
    dates=[d for d in json.loads((base/"protocol.json").read_text())["dates"]
           if "2025-11-01"<=d<"2026-03-01" and d!="2025-11-03"]
    games=p.read_dates(base,dates,"real");all_rows=[]
    for g in games:
        y,tr,_,_=account(g,("take_all","center",0.,False),{},"base",trace=True)
        for r in tr:
            if r[4]!=1 or r[6]<1: continue
            i=int(r[0]);cid=int(r[2]);c=g.f[0,cid];f=g.f[2,cid]
            delta=f[1]-c[1]
            all_rows.append(dict(date=g.day,gid=g.gid,cid=cid,side=int(g.st[i,4]),clock=g.origin+int(r[1]),
                                 diff=delta,cnet=c[1],fnet=f[1],dd=c[4],mae=c[2],mfe=c[3],risk=g.g[4],
                                 prior_fills=int(r[6]),losses=int(r[8]),unknown=c[0]==2 or f[0]==2))
    d=pd.DataFrame(all_rows)
    pair=d[np.isfinite(d["diff"])]
    filters=[
        ("median",pair.assign(k=abs(pair["diff"]-pair["diff"].median())).sort_values(["k","clock"])),
        ("best",pair.sort_values(["diff","clock"],ascending=[False,True])),
        ("worst",pair.sort_values(["diff","clock"])),
        ("favorable_progress_long",pair[(pair.side==1)&(pair.cnet>.5*pair.risk)&(pair.mae<.75*pair.risk)].sort_values("clock")),
        ("winning_giveback_short",pair[(pair.side==-1)&(pair.cnet>0)&(pair.dd>=.5*pair.risk)].sort_values("clock")),
        ("underwater_prior_losses",pair[(pair.losses>=2)&(pair.cnet<0)].sort_values("clock")),
        ("support_unknown",d[d.unknown].sort_values("clock")),
    ]
    picked=[];seen_dates=set();absent=[]
    for label,frame in filters:
        for r in frame.itertuples(index=False):
            if r.date in seen_dates: continue
            picked.append(dict(date=r.date,gid=r.gid,cid=r.cid,clock=r.clock,side=r.side,category=label))
            seen_dates.add(r.date)
            break
        else: absent.append(label)
    # Public IDs do not encode the outcome stratum.
    order=np.random.default_rng(517234).permutation(len(picked))
    return [dict(case_id=f"r{i+1:02d}",**picked[k]) for i,k in enumerate(order)],absent


def segment_path(day,meta,clock,after):
    start=meta.origin_ns-720*NS
    anchor=np.searchsorted(day.t_ns,start,"right")-1
    hi=min(int(meta.support_end_ns),int(clock+after*NS))
    grid=np.unique(np.r_[np.arange(start,hi,NS,dtype=np.int64),np.int64(clock),np.int64(hi)])
    qi=day.t_ns.searchsorted(grid,"right")-1
    good=(qi>=anchor)&(day.segment[qi]==meta.segment)&(grid-day.t_ns[qi]<=5*NS)
    bid=np.where(good,day.bid[qi],np.nan);ask=np.where(good,day.ask[qi],np.nan)
    return grid,bid,ask


def plot(path,case,m,day,game,signals,previous,current,far,reveal):
    gate=case["clock"];origin=game.origin;side=case["side"]
    after=540 if reveal else 0
    grid,bid,ask=segment_path(day,m,gate,after)
    xx=(grid-gate)/NS
    q=day.t_ns.searchsorted(gate,"right")-1;side_name="LONG" if side==1 else "SHORT"
    stamp=pd.Timestamp(gate,unit="ns",tz="UTC")
    R=m.risk; paid=sum(v["net"] for v in previous)
    fig,(a,b)=plt.subplots(2,1,figsize=(11,6.8),gridspec_kw={"height_ratios":[1,1.08]})
    fig.subplots_adjust(left=.08,right=.77,top=.83,bottom=.11,hspace=.49)
    fig.suptitle(f"{case['case_id']}    GC · {side_name} от границы · {stamp.strftime('%d.%m.%Y  %H:%M:%S')} UTC",
                 fontsize=14,fontweight="bold",x=.08,ha="left",y=.97)
    fig.text(.08,.88,f"Котировка {day.bid[q]:.1f} / {day.ask[q]:.1f} USD/oz   ·   R {R:.2f}   ·   "
             f"Ранее закрыто {len(previous)} из {int(m.budget)}, итог {paid:+.2f} USD/oz   ·   Слот {int(m.minutes)} мин",fontsize=10)
    a.plot(xx/60,(bid+ask)/2,color="#273d50",lw=.9,label="Середина bid/ask")
    a.axvspan((origin-720*NS-gate)/NS/60,(origin-360*NS-gate)/NS/60,alpha=.16,color="#65a8b2",label="Измерение границ")
    a.axvline((origin-gate)/NS/60,ls=":",c="#6c6969",label="Открытие игры")
    a.axhline(m.lower,c="#55758d",lw=.9);a.axhline(m.upper,c="#55758d",lw=.9,label="Границы коридора")
    for j,v in enumerate(previous):
        a.scatter((v["entry_ns"]-gate)/NS/60,v["entry_px"],marker="^" if v["side"]==1 else "v",
                  s=38,c="#10866b",zorder=4,label="Ранее исполненный вход" if j==0 else None)
        a.scatter((v["exit_ns"]-gate)/NS/60,v["exit_px"],marker="x",s=39,c="#ad5d37",zorder=4,
                  label="Ранее исполненный выход" if j==0 else None)
    a.set_title("История фиксированных границ и оплаченных сделок",loc="left",fontsize=11)
    a.set_xlabel("Минуты относительно решения")
    keep=xx>=-150
    b.fill_between(xx[keep],bid[keep],ask[keep],color="#8bb8bb",alpha=.37,label="Спред BBO")
    b.plot(xx[keep],bid[keep],lw=.8,c="#395b70",label="Bid")
    b.plot(xx[keep],ask[keep],lw=.8,c="#74949b",label="Ask")
    for price,clr,label,sty in [(current.target,"#388971","Цель центра","--"),(far.target,"#6f5599","Дальняя цель",":"),
                                (current.stop,"#b34b45","Стоп","-.")]:
        b.axhline(price,c=clr,ls=sty,lw=.9,label=f"{label} {price:.1f}")
    if reveal:
        for v,col,marker,name in [(current,"#217e61","o","Центр"),(far,"#67418c","d","Дальняя")]:
            if v.status==1:
                ex=(v.exit_ns-gate)/NS;b.scatter(ex,v.exit_px,s=50,marker=marker,c=col,zorder=6,label=f"{name} → {v.net:+.2f}")
            elif v.status==2:
                b.text(.02,.03,"Разрыв исходной ленты",transform=b.transAxes,color="#ae403e")
    b.set_title("Исполнимая котировка у подтверждения возврата",loc="left",fontsize=11)
    b.set_xlabel("Секунды относительно решения")
    for axis in (a,b):
        axis.axvline(0,c="#0d655a",lw=1.25,label="Решение")
        axis.set_ylabel("USD/oz");axis.grid(axis="y",alpha=.25)
        axis.legend(loc="center left",bbox_to_anchor=(1.005,.50),frameon=False,fontsize=8.1)
    fig.text(.08,.026,"Рыночный ордер после подтверждения · задержка 100 мс · комиссия 0.30 USD/oz за полный оборот.",
             fontsize=8.8,color="#3e5159")
    fig.savefig(path,dpi=120);plt.close(fig)


def build(base,out,blind):
    cases,absent=choose(base)
    reveal=blind is not None
    if reveal:
        sealed=json.loads(blind.read_text(encoding="utf8"))
        if not sealed.get("sealed_at") or {r["case_id"] for r in sealed["cases"]}!={r["case_id"] for r in cases}:
            raise ValueError("Expected an actual sealed blind record covering the cases")
    folder=out/("revealed" if reveal else "prefix")
    folder.mkdir(exist_ok=True,parents=True)
    records=[];last_date="";day=None
    for c in cases:
        date=c["date"];gid=c["gid"];cid=c["cid"]
        if date!=last_date:
            day=episodes.load_native(date,5.);last_date=date
        source=base/"days"/date
        m=pd.read_parquet(source/"games.parquet",filters=[("world","=","real"),("gid","=",gid)]).iloc[0]
        f=pd.read_parquet(source/"fills.parquet",filters=[("world","=","real"),("gid","=",gid),("cost","=","base")])
        g=p.read_dates(base,[date],"real")[gid]
        _,tr,_,_=account(g,("take_all","center",0.,False),{},"base",trace=True)
        prev=[]
        for r in tr[(tr[:,1]+g.origin<c["clock"])&(tr[:,5]==2)]:
            v=f[(f.cid==int(r[2]))&(f.template=="center")].iloc[0]
            if v.status==1 and v.exit_ns<c["clock"]: prev.append(v.to_dict())
        current=f[(f.cid==cid)&(f.template=="center")].iloc[0]
        far=f[(f.cid==cid)&(f.template=="far")].iloc[0]
        plot(folder/(c["case_id"]+".png"),c,m,day,g,tr,prev,current,far,reveal)
        rec=dict(case_id=c["case_id"],date=date,decision_second=(c["clock"]//NS)%86400,
                 time_utc=pd.Timestamp(c["clock"],unit="ns",tz="UTC").isoformat(),side="LONG" if c["side"]==1 else "SHORT",
                 risk=float(m.risk),center_target=current.target,far_target=far.target,stop=current.stop,
                 prior_closed=len(prev),prior_net=float(sum(v["net"] for v in prev)))
        if reveal:
            rec.update(category=c["category"],support_end_ns=int(m.support_end_ns),game_deadline_ns=int(m.end_ns))
            for prefix,v in (("center",current),("far",far)):
                rec[prefix]=dict(status=kernel.STATUS_NAMES[int(v.status)],reason=kernel.REASON_NAMES[int(v.reason)],
                    entry_ns=int(v.entry_ns),exit_ns=int(v.exit_ns),entry_px=float(v.entry_px) if np.isfinite(v.entry_px) else None,
                    exit_px=float(v.exit_px) if np.isfinite(v.exit_px) else None,net=float(v.net) if np.isfinite(v.net) else None,
                    mae=float(v.mae) if np.isfinite(v.mae) else None,mfe=float(v.mfe) if np.isfinite(v.mfe) else None,
                    giveback=float(v.giveback) if np.isfinite(v.giveback) else None)
        records.append(rec)
    name="reveal.json" if reveal else "prefix_cases.json"
    info=dict(cases=records,contract="Actual flat client after earlier center-target fills. One exclusive market order. 100 ms lag and .30 USD/oz roundtrip. Two alternative targets share the same entry and stop. Native hard deadline at 540s or game end.",
              blinding="Different source dates for all review cases. Exclude 2025-11-03 because an abandoned draft contained two clock prefixes from the same game, allowing the later picture to disclose the earlier result.")
    if reveal: info.update(absent=absent,blind_sha256=sha256(blind))
    write_json(folder/name,info)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("base",type=Path);a.add_argument("out",type=Path)
    a.add_argument("--blind",type=Path);args=a.parse_args();build(args.base,args.out,args.blind)
