"""Four seeded nonoverlapping calendar weeks, selected before opening any paired future."""
import argparse
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .features import OUT,NS,CACHE,TAPE

V=OUT/"visual"


def cases():
    cols=["date","decision_ns","side","bid","ask","symbol","zone","take","stop","g_risk","g_reward"]
    f=pd.read_parquet(CACHE.parent/"routes.parquet",columns=cols).query(
        "'2026-06-01' <= date <= '2026-08-28' and 4 <= g_reward <= 14 and g_risk < 3.5").copy()
    f["week"]=pd.to_datetime(f.date).dt.to_period("W").astype(str)
    f=f.sort_values(["decision_ns","side"]).reset_index(drop=True)
    rng=np.random.default_rng(491127)
    chosen=np.sort(rng.choice(f.week.unique(),4,replace=False))
    rows=[]
    for i,week in enumerate(chosen):
        g=f[(f.week==week)&(f.side==(1 if i%2==0 else -1))]
        rows.append(dict(case_id=f"c{i+1:02}",**g.iloc[rng.integers(len(g))].to_dict()))
    return pd.DataFrame(rows)


def chart(r,future):
    tag="outcome" if future else "prefix"
    (V/tag).mkdir(exist_ok=True,parents=True)
    now=r.decision_ns
    left=now-720*NS
    right=now+540*NS if future else now
    q=pd.read_parquet(CACHE/r.date/"seconds.parquet",columns=["t","bid","ask","seg"]).query("@left <= t <= @right")
    b=pd.read_parquet(CACHE/r.date/"bricks.parquet").query("sc==100 and @left<=t<=@right")
    tr=pd.read_parquet(TAPE/(r.date+".parquet"),columns=["ts_recv","size"]).query("@left < ts_recv <= @right").copy()
    tr["s"]=np.floor((tr.ts_recv-now)/NS/10)*10+5
    v=tr.groupby("s")["size"].sum()
    x=(q.t-now)/NS
    fig,ax=plt.subplots(3,1,figsize=(11,6.8),height_ratios=[3.2,1,1],sharex=True,layout="constrained")
    px=ax[0]
    px.fill_between(x,q.bid,q.ask,color="#83a9ba",alpha=.28)
    px.plot(x,(q.bid+q.ask)/2,color="#20445f",lw=1.1,label="mid, полоса bid–ask")
    px.scatter((b.t-now)/NS,b.px,s=15,color="#8d58a5",marker="s",label="закрытые Renko 1 USD",zorder=4)
    for y,name,color in [(r.zone,"стартовый POI","#8c7272"),(r.stop,"стоп","#b3353c"),(r.take,"цель","#277748")]:
        px.axhline(y,linestyle="--",linewidth=.9,color=color,label=f"{name} {y:g}")
    direction="LONG" if r.side==1 else "SHORT"
    stamp=pd.Timestamp(now,unit="ns",tz="UTC").strftime("%Y-%m-%d %H:%M UTC")
    px.set_title(f"{r.case_id}   {r.symbol}   {direction}   {stamp}   bid/ask {r.bid:.1f}/{r.ask:.1f}",loc="left",fontsize=13)
    px.set_ylabel("GC, USD/oz")
    px.legend(ncol=3,fontsize=8,loc="best")
    ax[1].bar(v.index,v.values,width=8,color="#447b81");ax[1].set_ylabel("контракты\nза 10 с")
    ax[2].plot(x,q.ask-q.bid,color="#9b582a",lw=1);ax[2].set_ylabel("спред\nUSD/oz")
    if future:
        row=pd.read_parquet(OUT/"grid9.parquet").query("decision_ns==@now and side==@r.side").iloc[0]
        px.scatter((row.entry_ns-now)/NS,row.entry_px,marker="D",color="#232323",s=40,zorder=5)
        if np.isfinite(row.pay):
            px.scatter((row.end-now)/NS,row.base_exit_px,marker="X",color="#c24220",s=70,zorder=5)
        px.set_xlabel(f"Вход {row.entry_px:.1f}; выход {row.base_exit_px:.1f} ({row.base_kind}); результат {row.pay:+.2f} USD/oz")
    for a in ax:
        a.axvline(0,color="#232323",lw=1)
        a.grid(alpha=.15)
    ax[-1].set_xlabel("Секунды относительно решения")
    fig.savefig(V/tag/(r.case_id+".png"),dpi=125)
    plt.close(fig)


def run(future):
    c=cases()
    V.mkdir(exist_ok=True,parents=True)
    if not future:
        c.to_json(V/"case_index.json",orient="records",indent=2)
        (V/"prefix_cases.json").write_text(json.dumps({"case_ids":list(c.case_id)}),encoding="utf8")
    for r in c.itertuples():
        chart(r,future)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--reveal",action="store_true")
    run(p.parse_args().reveal)
