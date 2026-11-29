"""Blind prefix and separately opened reveal for reduced-turnover GRU decisions."""
import argparse
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .contexts import weekly_context
from .market import DEST,NATIVE
from ..spot_native import materialize
from ..visuals import compress

ROOT=DEST/"visual"
HYST=DEST/"hysteresis/seed31_oneway0.225"
NS=10**9


def traces():
    p=pd.read_parquet(HYST/"actor_commands.parquet")
    p=p[p.anchor.eq("source_open_equity")&p.rt.eq(.25)&p.rule.isin(["unmodified","fixed_0225"])]
    return p.pivot(index="available_ms",columns="rule",values="spot_position").sort_index()


def cash_at(row,delta):
    if delta==0:return 0.
    price=getattr(row,("fill_one_" if abs(delta)==1 else "two_")+("bid" if delta<0 else "ask"))
    return -delta*price-abs(delta)*.25/2


def pick():
    path=traces()
    rng=np.random.default_rng(2026112941)
    final=[]
    for data,config,week,g,ids,emb,head in weekly_context(.225):
        chosen=[]
        w1,b1,w2,b2=head
        for day,d in g.groupby("day"):
            cash={m:d.equity_before.iloc[0] for m in path.columns}
            prev={m:0 for m in path.columns}
            for r in d.itertuples():
                current=path.loc[r.available_ms].to_dict()
                if not all(pd.notna(v) for v in current.values()):break
                i=r.Index
                pos=prev["unmodified"]
                new=int(current["unmodified"])
                if (pos==prev["fixed_0225"] and pos==current["fixed_0225"] and pos!=new and
                    np.isfinite(r.decision_one_bid) and data.phase[ids[i]]>0):
                    retained=pos
                    values={}
                    for m in current:
                        equity=cash[m]+pos*(r.decision_one_bid if pos>=0 else r.decision_one_ask)
                        inp=np.r_[emb[i],np.eye(3)[pos+1],np.log(equity/config.initial_equity)]
                        q=w2@np.maximum(w1@inp+b1,0.)+b2
                        values[m]=float((q[new+1]-q[retained+1])*equity/10000.)
                    hurdle=abs(new-pos)*.225
                    if min(values.values())>0 and values["fixed_0225"]<=hurdle+1e-6:
                        z=ids[i];fts=data.manifest["feature_names"]
                        def value(c):return float(data.X[z,fts.index(c)])
                        price=float(data.close[z]);atr=float(data.atr[z])
                        facts={k:value(k) for k in ("day_prefix_change_atr","price_return15_atr","memory_below_last_exit_role",
                            "memory_above_last_exit_role","memory_below_last_visit_minutes","memory_above_last_visit_minutes")}
                        chosen.append(dict(day=day,week=week,signal=int(r.available_ms)*1_000_000,
                            previous=int(pos),original=new,gated=int(retained),adv_original=values["unmodified"],
                            adv_gated=values["fixed_0225"],hurdle=hurdle,spot=float((r.decision_bid+r.decision_ask)/2),
                            source_price=price,atr=atr,lower=price-value("poi_below_distance_atr")*atr,
                            upper=price+value("poi_above_distance_atr")*atr,phase=int(data.phase[z]),**facts))
                for m in current:
                    cash[m]+=cash_at(r,int(current[m])-prev[m])
                    prev[m]=int(current[m])
        row=chosen[rng.integers(len(chosen))]
        row["case_id"]="g"+str(len(final)+1)
        row["week_candidates"]=len(chosen)
        final.append(row)
    (ROOT/"prefix_cases.json").write_text(json.dumps(dict(cases=final,seed=2026112941,
        selection="one uniform eligible day/clock per captured week; same previous position, unmodified changes, fixed keeps, raw positive increment below hurdle"),indent=2))
    return final


def price_chart(row,future=None):
    week=row["week"];day=row["day"];stamp=row["signal"];case=row["case_id"]
    book,_,_=materialize(NATIVE/week,day)
    _,t,b,a,seg=book
    end=stamp if future is None else min(future["end"],stamp+90*60*NS)
    mask=(t>=stamp-60*60*NS)&(t<=end)&(seg>=0)
    ix=np.flatnonzero(mask)
    mid=(a[ix]+b[ix])/20.
    spread=(a[ix]-b[ix])/10.
    take=compress(t[ix],mid,5*NS);ti=ix[take]
    minutes=(t[ti]-stamp)/(60*NS)
    px=mid[take].copy();cost=spread[take].copy()
    gaps=np.r_[False,np.diff(seg[ti])!=0];px[gaps]=np.nan;cost[gaps]=np.nan
    fig,(up,down)=plt.subplots(2,1,figsize=(9.8,5.3),layout="constrained",sharex=True,gridspec_kw={"height_ratios":[3,1]})
    fig.suptitle(f"{case.upper()} · XAUUSD · {day} {pd.to_datetime(stamp,utc=True):%H:%M} UTC",fontsize=14)
    up.plot(minutes,px,color="#23465d",lw=1.15,label="Midpoint cTrader")
    low,high=np.nanmin(px),np.nanmax(px)
    for k,title,col in (("lower","Ближний нижний POI","seagreen"),("upper","Ближний верхний POI","#ae6536")):
        level=row[k]
        if np.isfinite(level) and low-3<=level<=high+3:
            up.axhline(level,color=col,ls="--",lw=1,label=f"{title} M3 {level:.2f}")
    up.scatter([0],[row["spot"]],c="black",s=20,zorder=5)
    down.plot(minutes,cost,color="#816583",lw=.85)
    for ax in (up,down):
        ax.axvline(0,color="#60646d",ls=":",lw=1)
        ax.grid(axis="y",color="#e5e7e9")
        ax.spines[["top","right"]].set_visible(False)
    pos={-1:"SHORT",0:"FLAT",1:"LONG"}
    up.set_title(f"Было {pos[row['previous']]} · исходный выбор {pos[row['original']]} · порог оставил {pos[row['gated']]}"
        f"     Преимущество {row['adv_gated']:.3f} USD, порог {row['hurdle']:.3f}",fontsize=10,loc="left")
    if future is not None:
        event_x=(future["end"]-stamp)/(60*NS)
        if event_x<=90:up.axvline(event_x,color="#963747",ls="--",label="Позиции снова совпали")
    down.set_xlabel("Минуты относительно решения");up.set_ylabel("USD / oz");down.set_ylabel("Спред, USD")
    up.legend(loc="best",fontsize=8)
    (ROOT/("prefix" if future is None else "outcome")).mkdir(exist_ok=True)
    fig.savefig(ROOT/("prefix" if future is None else "outcome")/(case+".png"),dpi=142)
    plt.close(fig)


def reveal():
    seal=ROOT/"blind_review.json"
    if not seal.is_file():raise ValueError("Blind review must be sealed before outcome")
    sha=hashlib.sha256(seal.read_bytes()).hexdigest()
    planned=json.loads((ROOT/"prefix_cases.json").read_text())["cases"]
    source=traces()
    market=pd.read_parquet(DEST/"schedule.parquet").set_index("available_ms",drop=False)
    found=[]
    for row in planned:
        t=row["signal"]//1_000_000
        day=market[market.day.eq(row["day"]) & market.available_ms.ge(t)]
        holding={m:row["previous"] for m in source.columns}
        cash={m:0. for m in source.columns}
        fees={m:0. for m in source.columns}
        fills=[]
        for r in day.itertuples():
            for m in source.columns:
                p=int(source.loc[r.available_ms,m]);delta=p-holding[m]
                cash[m]+=cash_at(r,delta)
                fees[m]+=abs(delta)*.125
                if delta:
                    fills.append(dict(model=m,clock=r.available_ms,quantity=delta,cash_change=cash_at(r,delta),
                        spot_fill=getattr(r,("fill_one_" if abs(delta)==1 else "two_")+("ask" if delta>0 else "bid"))))
                holding[m]=p
            if len(set(holding.values()))==1:break
        assert len(set(holding.values()))==1
        end=int(r.available_ms)*1_000_000+100_000_000
        out=dict(case_id=row["case_id"],end=end,minutes=(end-row["signal"])/(60*NS),
            final_position=next(iter(holding.values())),relative_cash=cash["fixed_0225"]-cash["unmodified"],
            fees=fees,fills=fills)
        price_chart(row,out);found.append(out)
    (ROOT/"reveal.json").write_text(json.dumps(dict(blind_sha256=sha,cases=found),indent=2))


if __name__=="__main__":
    pp=argparse.ArgumentParser()
    pp.add_argument("phase",choices=["prefix","reveal"])
    phase=pp.parse_args().phase
    ROOT.mkdir(exist_ok=True)
    if phase=="prefix":
        for row in pick():price_chart(row)
    else:reveal()
