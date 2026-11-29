import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.brick_risk_player.build import tape, asof
from .atlas_stats import joined
from .build import OUT, MIN
from .paths import LAT, NS

VIEWS = OUT/"visual"


def sample_cases(f):
    book = pd.read_parquet(OUT/"ledger.parquet")
    test = book[book.period.eq("test") & book.policy.isin(["clock_base_magnet","clock_base_bounce","clock_base_through"])]
    rows = test[test.signal>=0].merge(f.drop(columns=[c for c in f if c in test and c!="rid"]),on="rid",validate="many_to_one")
    rows["mirror"]=[r[arm+"_mirror_cash"] for arm,(_,r) in zip(rows.arm,rows.iterrows())]
    rows["difference"]=rows.cash-rows.mirror
    chosen=[]
    def pick(name,eligible,key,order):
        pool=eligible.loc[~eligible.rid.isin([r["rid"] for r in chosen])].sort_values(["day","now","rid"])
        pool=pool.dropna(subset=[key])
        if len(pool):
            pool=pool.sort_values(key,kind="stable")
            index={"low":0,"high":-1,"median":len(pool)//2}[order]
            chosen.append(dict(pool.iloc[index],selection=name))
    for arm,order in (("magnet","low"),("magnet","high"),("bounce","median"),("through","median")):
        pick(arm+"_"+order,rows[rows.arm==arm],"difference",order)
    pick("touch_after_stop",rows[(rows.arm=="magnet")&(rows.hit==1)&(rows.cash<0)],"cash","median")
    pick("no_touch",rows[(rows.arm=="magnet")&(rows.hit==0)],"cash","median")
    pick("support_gap",rows[rows.status<0],"signal","median")
    for side in (1,-1):
        if side not in [r["trade_side"] for r in chosen]:
            pick("other_side",rows[rows.trade_side==side],"cash","median")
    return [chosen[i] for i in np.random.default_rng(75313).permutation(len(chosen))]


def draw(data,r,path,reveal):
    raw,t,bid,ask,seg=data
    signal=int(r["signal"])
    side=r["trade_side"]
    level=r["bin"]*.5
    decision=asof(raw,t,seg,signal)
    limit=min(int(r["deadline"]),signal+(30 if r["arm"]=="magnet" else 15)*MIN)
    end=limit+LAT if reveal else signal
    start=max(signal-10*MIN,int(raw[0]))
    lo=max(0,t.searchsorted(start,"right")-1)
    hi=t.searchsorted(end,"right")
    ids=np.arange(lo,hi)
    mid=(bid[ids]+ask[ids])/20.
    group=(t[ids]-start)//(2*NS)
    data_plot=pd.DataFrame(dict(k=group,x=ids,y=mid))
    bars=data_plot.groupby("k",sort=False)
    pts=np.unique(np.r_[ids[0],ids[-1],ids[bars.y.idxmin().to_numpy()],ids[bars.y.idxmax().to_numpy()]])
    # Before plotting a gap, split the line so the eye cannot infer a hidden fill.
    x=(t[pts]-signal)/MIN
    y=(bid[pts]+ask[pts])/20.
    fig,ax=plt.subplots(figsize=(9.1,3.65),layout="constrained")
    for p in np.split(np.arange(len(pts)),np.flatnonzero(np.diff(seg[pts])!=0)+1):
        if len(p) and seg[pts[p[0]]]>=0:
            ax.plot(x[p],y[p],lw=.85,color="#285d6b")
    q = asof(raw,t,seg,signal+LAT) if reveal else decision
    paid = (ask[q] if side>0 else bid[q])/10 if q>=0 else np.nan
    risk=4 if r["arm"]=="magnet" else 2
    target = level-side*.5 if r["arm"]=="magnet" else paid+side*4
    ax.axhspan(level-.5,level+.5,color="#be963c",alpha=.24,label=f"уровень {level:.2f} ± 0.50")
    ax.axhline(paid-side*risk,color="#bb5249",ls=":",lw=1,label="стоп")
    ax.axhline(target,color="#3a8459",ls="--",lw=1,label="цель")
    ax.axvline(0,color="#576266",lw=.8)
    if reveal and q>=0:
        ax.scatter([LAT/MIN],[paid],s=28,marker="o",color="#22592e",zorder=4)
        if r["status"]>0:
            ax.scatter([(r["end"]-signal)/MIN],[paid+side*r["cash"]],s=48,marker="X",color="#a63b2c",zorder=5)
    else:
        ax.scatter([0],[(bid[decision]+ask[decision])/20],s=30,facecolor="white",edgecolor="#173a4a",zorder=4)
    styles={"magnet":"к уровню","bounce":"отскок на 2","through":"30 сек за уровнем"}
    title=f"{r['id']}   {r['day']}  {pd.Timestamp(signal,tz='UTC'):%H:%M:%S} UTC   ·   {'LONG' if side>0 else 'SHORT'}   ·   {styles[r['arm']]}"
    ax.set_title(title,loc="left",fontsize=11)
    ax.set_xlabel("Минуты от момента решения");ax.set_ylabel("GC, USD/oz")
    ax.grid(axis="y",alpha=.18);ax.legend(loc="best",fontsize=7,ncol=3)
    ax.set_xlim((start-signal)/MIN, max(.15,(end-signal)/MIN))
    spread=(ask[decision]-bid[decision])/10
    footer=f"{r['clock']} → {r['next_clock']}   ·   {r['source_note']}   ·   bid/ask {bid[decision]/10:.1f}/{ask[decision]/10:.1f}   ·   спред {spread:.1f}"
    if reveal:
        footer+=f"   ·   сделка {r['cash']:+.1f}   ·   зеркало {r['mirror']:+.1f}" if r["status"]>0 else "   ·   исполнение неизвестно"
    fig.suptitle(footer,fontsize=8,color="#3f4a50")
    fig.savefig(path,dpi=122)
    plt.close(fig)
    return dict(quote=[bid[decision]/10,ask[decision]/10],target=target,stop=paid-side*risk)


def main():
    for section in ("prefix","outcome"):
        (VIEWS/section).mkdir(parents=True,exist_ok=True)
    f=joined()
    links=pd.read_parquet(OUT/"links.parquet")
    selected=sample_cases(f)
    prefix=[];audit=[]
    for n,r in enumerate(selected,1):
        cid=f"c{n:02d}";r["id"]=cid
        orig=links[links.rid==r["rid"]].sort_values("published").iloc[-1]
        r["source_note"]=f"{orig.source} {orig.kind} {pd.Timestamp(orig.published,tz='UTC'):%m-%d %H:%M}"
        data=tape(r["day"])
        info=draw(data,r,VIEWS/"prefix"/(cid+".png"),False)
        draw(data,r,VIEWS/"outcome"/(cid+".png"),True)
        prefix.append(dict(case_id=cid,day=r["day"],decision_second=(r["signal"]%int(86400*NS))/NS,
                           side="LONG" if r["trade_side"]>0 else "SHORT",arm=r["arm"],risk=4 if r["arm"]=="magnet" else 2,
                           level=r["bin"]*.5,source=r["source_note"],**info))
        keys=["selection","rid","day","arm","signal","end","status","cash","mirror","touch","reject","accepted","retest","new_role","deadline"]
        audit.append(dict(case_id=cid,**{k:r[k] for k in keys}))
    (VIEWS/"prefix_cases.json").write_text(json.dumps(dict(cases=prefix),indent=2,default=float),encoding="utf8")
    pd.DataFrame(audit).to_csv(VIEWS/"revealed_cases.csv",index=False)


def verify_corrected_clocks():
    """Re-audit the same frozen examples without replacing the blind review or its pictures."""
    frame=joined().set_index("rid")
    old=pd.read_csv(VIEWS/"revealed_cases.csv")
    cases=json.loads((VIEWS/"prefix_cases.json").read_text(encoding="utf8"))["cases"]
    cases={r["case_id"]:r for r in cases}
    root=VIEWS/"exact_timer"
    root.mkdir(exist_ok=True)
    records=[]
    for example in old.itertuples():
        r=frame.loc[example.rid].to_dict()
        arm=example.arm
        signal=int(r[arm+"_signal"])
        cash=r[arm+"_cash"]
        records.append(dict(case_id=example.case_id,rid=example.rid,old_signal=example.signal,signal=signal,
                            signal_shift_ms=(signal-example.signal)/1e6,old_cash=example.cash,cash=cash,
                            old_mirror=example.mirror,mirror=r[arm+"_mirror_cash"]))
        if signal==example.signal:
            continue
        info=cases[example.case_id]
        side=1 if info["side"]=="LONG" else -1
        r.update(id=example.case_id,signal=signal,trade_side=side,arm=arm,status=r[arm+"_status"],end=r[arm+"_end"],
                 cash=cash,mirror=r[arm+"_mirror_cash"],source_note=info["source"])
        data=tape(r["day"])
        for reveal,phase in ((False,"prefix"),(True,"outcome")):
            draw(data,r,root/(example.case_id+"_"+phase+".png"),reveal)
    pd.DataFrame(records).to_csv(root/"revision.csv",index=False)


if __name__=="__main__":
    main()
