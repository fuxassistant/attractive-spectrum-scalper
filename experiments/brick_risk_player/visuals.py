import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.small_take_player.inputs import folder
from .build import OUT,KEY
from .learn import read
from .paths import NS

V=OUT/"review"
UTC=lambda t:pd.Timestamp(t,tz="UTC").strftime("%H:%M:%S")


def cases(f,profiles,arms):
    a=arms[arms.arm=="trail4"].drop(columns="arm")
    r=arms[arms.arm=="renko4"][KEY+["cash"]].rename(columns={"cash":"renko_cash"})
    b=f[f.part.eq("sep_late")&f.eligible&f.relative.eq(f.best_full)].merge(a,on=KEY).merge(
        r,on=KEY).merge(profiles[profiles.horizon.eq("90m")],on=KEY,suffixes=("","_oracle"))
    b["delta"]=b.cash-b.renko_cash
    eligible=b[b.cash.notna()&b.renko_cash.notna()]
    ordered=eligible.sort_values(["delta","signal_ns"])
    selections=[]
    def add(label,g):
        used={(row.day,row.signal_ns) for _,row in selections}
        for _,row in g.iterrows():
            if (row.day,row.signal_ns) not in used:
                selections.append((label,row));break
    add("low_pair",ordered);add("high_pair",ordered.iloc[::-1])
    add("median_pair",ordered.iloc[len(ordered)//2:])
    add("disagree_short",eligible[eligible.side.eq(-1)&eligible.relative.eq(-1)])
    add("clean",eligible[eligible.pre8_risk.lt(1)])
    add("deep_before_hit",eligible[eligible.pre8_risk.ge(4)])
    add("unresolved_or_no_large",b[b.status.isin(["support_gap","entry_missing"])])
    add("no_touch",eligible[eligible.hit8_ns.lt(0)&eligible.side.eq(1)])
    selections.sort(key=lambda v:hashlib.sha256(str(v[1].signal_ns).encode()).hexdigest())
    return selections


def chart(case,r,outcome,store):
    seconds,br=store[r.day]
    now=r.signal_ns
    side=int(r.side)
    seconds=seconds[seconds.seg>=0].copy()
    left=now-12*60*NS
    if not outcome:
        s=seconds[seconds.t.between(left,now)]
    else:
        s=seconds[seconds.t.between(left,max(now+NS,r.end_ns_oracle))]
    ts=(s.t-now)/NS/60
    px=(s.bid+s.ask)/2
    # Mark discontinuities even if the nearest two surviving points are separated by only seconds.
    gaps=(s.t.diff()>NS)|(s.seg.diff().fillna(0)!=0)
    fig,(ax,spread)=plt.subplots(2,1,figsize=(8.0,4.55),sharex=True,
                gridspec_kw={"height_ratios":[3.0,1.0]},layout="constrained")
    ax.plot(ts,px.mask(gaps),lw=.9,color="#233e59",label="mid GC • сетка 1 с")
    for k,color,title in (("ahead","#c47a16","впереди"),("back","#607c4a","позади")):
        price=r[k+"_px"];pub=r[k+"_pub"]
        if np.isfinite(price):
            start=max(-12.,(pub-now)/NS/60)
            ax.plot([start,max(0,ts.max())],[price,price],ls="--",lw=1,color=color,
                label=f"POI {title} {price:.2f} · {r[k+'_src']}")
    ax.scatter([0],[r.mid],color="#93325f",s=22,zorder=5)
    visible=br[(br.sc==100)&br.t.between(left,now)]
    ax.scatter((visible.t-now)/NS/60,visible.px,s=14,facecolor="white",edgecolor="#526e82",lw=.7,label="закрытие Renko 1")
    spread.fill_between(ts.to_numpy(),0,(s.ask-s.bid).mask(gaps).to_numpy(),color="#ba8c39",alpha=.75,step="post")
    ax.axvline(0,color="#93325f",lw=1);spread.axvline(0,color="#93325f",lw=1)
    if outcome:
        if r.end_ns>0:
            ax.scatter([(r.entry_ns-now)/NS/60,(r.end_ns-now)/NS/60],[r.price_in,r.price_out],
                       s=44,marker="x",color="#b73a43",zorder=6,label=f"вход/выход {r.cash:+.1f}")
        if r.hit8_ns>0:
            ax.axvline((r.hit8_ns-now)/NS/60,lw=.9,ls=":",color="#306b4b",label="первое +8")
        heading=f"{case}    {r.day} • {UTC(now)} UTC    |    после сигнала"
        title=f"автомат {r.reason_y}, Renko {r.renko_cash:+.1f}  •  MFE {r.mfe:.1f} / MAE {r.mae:.1f}  •  {r.status}"
    else:
        heading=f"{case}    {r.day} • {UTC(now)} UTC    |    проверяем {'LONG' if side>0 else 'SHORT'}"
        rate=f"{np.expm1(r.back_pre30_rate):.1f}/с" if np.isfinite(r.back_pre30_rate) else "нет оценки"
        title=(f"bid/ask {r.mid-r.spread/2:.2f}/{r.mid+r.spread/2:.2f}   •   риск 4, цель +8, отставание 2"
               f"   •   задняя полоса: {r.back_pre30_visits:.0f} визитов, спред {rate}")
    fig.suptitle(heading,x=.08,ha="left",fontsize=12)
    ax.set_title(title,loc="left",fontsize=8,pad=5)
    ax.set_ylabel("USD/oz");spread.set_ylabel("спред, $");spread.set_xlabel("минуты от сигнала")
    ax.legend(loc="best",ncol=2,fontsize=7,framealpha=.85)
    for p in (ax,spread):p.grid(alpha=.12);p.ticklabel_format(useOffset=False,axis="y")
    path=V/("outcome" if outcome else "prefix")/(case+".png")
    fig.savefig(path,dpi=115);plt.close(fig)


def main():
    for d in (V/"prefix",V/"outcome"):d.mkdir(exist_ok=True,parents=True)
    f=pd.read_parquet(OUT/"decisions.parquet")
    p=pd.read_parquet(OUT/"opening_profiles.parquet")
    sel=cases(f,p,read("arms"))
    cache={}
    records=[];blind=[]
    for i,(source,r) in enumerate(sel,1):
        if r.day not in cache:
            cache[r.day]=[pd.read_parquet(folder(r.day)/(n+".parquet")) for n in ("seconds","bricks")]
        code=f"c{i:02d}"
        chart(code,r,False,cache);chart(code,r,True,cache)
        records.append(dict(case_id=code,selection=source,**r.to_dict()))
        blind.append(dict(case_id=code,decision_second=int((r.signal_ns//NS)%86400),
                          side="LONG" if r.side>0 else "SHORT"))
    pd.DataFrame(records).to_parquet(V/"revealed.parquet",index=False)
    (V/"prefix_cases.json").write_text(json.dumps({"cases":blind},indent=2),encoding="utf8")


if __name__=="__main__":
    main()
