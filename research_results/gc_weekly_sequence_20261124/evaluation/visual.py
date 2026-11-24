"""Two phase review of the real sequence, physical price, and the payable direction."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ledger import HERE, RUN, RESEARCH, OLD, NS


OUT=HERE/"visual"
MIN=60*NS
def module(label,path):
    spec=importlib.util.spec_from_file_location(label,path)
    lib=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    return lib


def choose():
    book=pd.read_parquet(HERE/"ledger.parquet")
    meta=pd.read_parquet(RUN/"data/meta.parquet",columns=["origin_id","segment_start","available_history_minutes","last_minute_end_ns"])
    bands=pd.read_parquet(OLD/"data/opportunities.parquet",columns=["origin_id","x_nearest_hist_ahead","x_nearest_hist_behind"])
    other=pd.read_parquet(RESEARCH/"gc_break_risk_20261124/data/paths.parquet",columns=["origin_id","brick15_ns"])
    d=book[book.common].merge(meta,on="origin_id",validate="1:1").merge(bands,on="origin_id",validate="1:1").merge(other,on="origin_id",validate="1:1")
    # Keep examples independent of the eleven cards inspected in the earlier study.
    old_cases=json.loads((RESEARCH/"gc_break_risk_20261124/atlas/records.json").read_text(encoding="utf-8"))
    d=d[~d.origin_id.isin([e["origin_id"] for e in old_cases["cases"]])]
    enough=d.signal_ns-d.segment_start>=5*MIN
    d=d[enough].copy()
    follows=d.y_follow.eq(1)
    cf=np.where(follows,d.follow,d.opp)
    delta=d.opp-d.follow
    scarce=d.available_history_minutes.between(5,25)
    pick=[
        ("median",d.y_follow.notna() & d.follow.sub(d.follow.median()).abs().le(.1)),
        ("extreme_invert_gain",delta.eq(delta.max())),("extreme_invert_loss",delta.eq(delta.min())),
        ("failed_true_side",d.y_follow.notna()&(cf<0)&d.after_exit.eq(True)),
        ("mismatch_while_live",d.y_follow.notna()&(cf<0)&d.after_exit.eq(False)),
        ("contained",d.first_15.eq("none")&d.net_base.notna()),
        ("support_missing",d.net_base.isna()&d.entry_price.notna()),("short_visible_prefix",scarce),
    ]
    choices={}
    for name,mask in pick:
        pool=d[mask & ~d.origin_id.isin(choices)]
        if len(pool):
            i=min(pool.origin_id,key=lambda j:hashlib.sha256(f"weekly-real-v1/{name}/{j}".encode()).digest())
            choices[int(i)]=name
    ids=sorted(choices,key=lambda j:hashlib.sha256(f"weekly-real-v1/ordering/{j}".encode()).digest())
    return [(f"W{k:02d}",d[d.origin_id.eq(i)].iloc[0],choices[i]) for k,i in enumerate(ids,1)]


def add_lines(ax,row,price,window):
    scale=row.scale; side=row.side
    known=[("дневной VWAP",row.mid-side*scale*row.o_day_vwap_dist,"#9061a2","-"),
           ("POI впереди",row.mid+side*scale*row.x_nearest_hist_ahead,"#a76a2a","--"),
           ("POI позади",row.mid-side*scale*row.x_nearest_hist_behind,"#777069",":")]
    lo,hi=np.min(price[window]),np.max(price[window])
    gap=max(hi-lo,2*scale)
    for label,v,color,style in known:
        if np.isfinite(v) and lo-.25*gap<=v<=hi+.25*gap:
            ax.axhline(v,c=color,ls=style,lw=.9,alpha=.7,label=label)


def prefix(axs,row,x,sequence):
    a,b,c=axs
    z=x["rel"];prefix_=(z>=-60)&(z<=0)
    a.plot(z[prefix_],x["mid"][prefix_],color="#135670",lw=.85,label="наблюдаемый mid")
    a.scatter(0,row.mid,s=30,c="#135670")
    add_lines(a,row,x["mid"],prefix_)
    a.axvline(0,ls="--",c="#42515e",lw=.8)
    a.set(xlabel="Минуты до сигнала",ylabel="GC, USD/oz")
    a.legend(loc="upper left",fontsize=8,ncol=4)
    end=x["sig"]
    bars=x["br"][max(0,end-20):end+1]
    for j,k in enumerate(bars):
        op,close=k[1:3]/NS
        b.bar(j,abs(close-op),bottom=min(op,close),color="#168272" if close>op else "#b4642b",width=.8)
    b.set(xlabel="Закрытые пакеты Renko по порядку",ylabel="GC, USD/oz")
    vis=sequence[:,-1].astype(bool)
    ix=np.arange(-59,1)
    effort=sequence[:,4]
    colors=np.where(sequence[:,5]>=0,"#168272","#b4642b")
    c.bar(ix[vis],sequence[vis,0],color=colors[vis],width=.82)
    c.set(xlabel="Завершённые минутные интервалы, 0 — последний доступный",
          ylabel="Изменение по стороне, Re")
    c.axhline(0,c="#acaeb2",lw=.65)
    secondary=c.twinx()
    secondary.plot(ix,np.where(vis,effort,np.nan),color="#73628e",lw=1,label="log(1 + контракты / $)")
    secondary.set_ylabel("log(1 + контр./$)",color="#73628e")
    c.set_xlim(-60,1)
    if (~vis).any():c.axvspan(-60,int(ix[~vis][-1])+.5,color="#8e99a4",alpha=.15)
    return (f"На сигнале bid/ask {x['bid'][x['signal']]:.2f} / {x['ask'][x['signal']]:.2f}; "
            f"наблюдаемые минуты {vis.sum()}/60; усилие серии {row.x_contracts_per_dollar:.1f} контр./USD")


def outcome(axs,row,x):
    a,b,c=axs;z=x["rel"];mark=x["entry"]; t=x["t"]; side=row.side
    hist=(z>=-15)&(z<=0); future=z>=0
    a.plot(z[hist],x["mid"][hist],color="#135670",lw=1,label="прошлое")
    a.plot(z[future],x["mid"][future],color="#755b41",lw=.85,label="будущий mid")
    a.axhline(row.entry_mid+4,c="#7c678a",ls=":",lw=1,label="±4 от mid входа")
    a.axhline(row.entry_mid-4,c="#7c678a",ls=":",lw=1)
    add_lines(a,row,x["mid"],hist)
    a.legend(loc="upper left",fontsize=7.5,ncol=4)
    a.set(ylabel="GC, USD/oz",xlabel="Минуты к исходному сигналу")
    opposite=(x["bid"][mark]-x["ask"]) if side==1 else (x["bid"]-x["ask"][mark])
    for ax,curve,label,color in [(b,x["eq"],"Сторона механики","#125e74"),(c,opposite,"Инверсия","#a35e26")]:
        ax.plot(z[mark:],curve[mark:],color=color,lw=.9)
        ax.axhline(0,c="#424d56",lw=.7)
        for clock,title,linecolor in [(row.exit_ns,"денежный выход","#394955"),(row.maturity_15_ns,"первое ±4 или срок","#917bae")]:
            if clock>=0:ax.axvline((clock-row.signal_ns)/MIN,ls="--",lw=1,c=linecolor,label=title)
        if row.exit_ns>=0:
            j=t.searchsorted(row.exit_ns,side="right")-1
            net=row.follow if ax is b else row.opp
            np.testing.assert_allclose(curve[j],net)
            ax.scatter((row.exit_ns-row.signal_ns)/MIN,net,zorder=3,c=color,s=29)
        ax.set(ylabel=f"{label}, USD/oz",xlabel="Минуты к исходному сигналу")
        if ax is b and ax.get_legend_handles_labels()[0]:ax.legend(fontsize=7.5,ncol=2,loc="upper left")
    known=lambda v:f"{v:+.2f}" if np.isfinite(v) else "неизвестно"
    reason={"timer15":"таймер 15 мин","reverse":"встречный кирпич","unknown":"исход неизвестен"}[row.exit_reason]
    first={"none":"без касания","unknown":"неизвестно","up":"вверх","down":"вниз"}[row.first_15]
    return (f"Первое касание к 15 мин: {first}   |   Механика {known(row.follow)}   |   "
            f"Инверсия {known(row.opp)} USD/oz   |   {reason}")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--phase",choices=["prefix","outcome"],required=True)
    args=parser.parse_args()
    if args.phase=="outcome" and not (OUT/"blind_review.json").is_file():
        raise RuntimeError("Blind record must have been sealed first.")
    (OUT/args.phase).mkdir(parents=True,exist_ok=True)
    src=RESEARCH/"gc_break_risk_20261124/atlas/build_atlas.py"
    vm=module("prior_gc_chart",src)
    vm.NATIVE=vm.native.replay.source_catalog()
    vm.SESSION_ZERO=pd.read_csv(OLD/"data/sessions.csv").set_index(["date","symbol"]).zero
    cases=choose();prefix_index=[]; values=[]
    selected=[row.origin_id for _,row,_ in cases]
    full=RUN/"data/arrays.npz"
    if full.exists():
        with np.load(full) as pack:
            lookup={int(i):k for k,i in enumerate(pack["origin_id"])}
            seq=pack["seq"][[lookup[i] for i in selected]]
        if (OUT/"selected_sequence.npz").exists():
            with np.load(OUT/"selected_sequence.npz") as preview:
                np.testing.assert_allclose(seq,preview["seq"],equal_nan=True)
    else:
        generator=module("weekly_minute_sequences",RUN/"data/build.py")
        meta=pd.read_parquet(RUN/"data/meta.parquet").set_index("origin_id").loc[selected].reset_index()
        minutes=pd.read_parquet(OLD/"features/minutes.parquet",filters=[("utc_date","in",meta.utc_date.tolist())])
        seq,_=generator.sequences(meta,minutes)
        np.savez_compressed(OUT/"selected_sequence.npz",origin_id=selected,seq=seq)
    for m,(case,row,category) in enumerate(cases):
        x=vm.chart_data(row)
        fig,axs=plt.subplots(3,1,figsize=(10,7.3),gridspec_kw={"height_ratios":[1.6,.88,.82]},
                             layout="constrained")
        stamp=pd.Timestamp(row.signal_ns,tz="UTC").strftime("%Y-%m-%d %H:%M:%S")
        txt="ЛОНГ" if row.side>0 else "ШОРТ"
        fig.suptitle(f"{case}    {stamp} UTC    {row.symbol}    {txt}    {row.base}",fontsize=13)
        foot=prefix(axs,row,x,seq[m]) if args.phase=="prefix" else outcome(axs,row,x)
        fig.supxlabel(foot,fontsize=9)
        for ax in axs:
            ax.grid(alpha=.13)
            ax.spines[["right","top"]].set_visible(False)
        filename=OUT/args.phase/(case+".png")
        fig.savefig(filename,dpi=110)
        plt.close(fig)
        prefix_index.append(dict(case_id=case,side="LONG" if row.side>0 else "SHORT",
              decision_second=(int(row.signal_ns)%(86400*NS))/NS,artifact=str(filename.resolve())))
        values.append(dict(case_id=case,origin_id=int(row.origin_id),category=category,date=row.date,base=row.base,
             signal_ns=int(row.signal_ns),entry_ns=int(row.entry_ns),exit_ns=int(row.exit_ns),
             first15=row.first_15,first15_ns=int(row.maturity_15_ns),exit_reason=row.exit_reason,
             long=row.long,short=row.short,mechanical=row.follow,opposite=row.opp,
             signal_bid=x["bid"][x["signal"]],signal_ask=x["ask"][x["signal"]],
             entry_price=row.entry_price,entry_mid=row.entry_mid,mae=x["mae"],mfe=x["mfe"]))
    if args.phase=="prefix":
        (OUT/"prefix_cases.json").write_text(json.dumps({"cases":prefix_index},indent=2),encoding="utf-8")
    else:pd.DataFrame(values).to_csv(OUT/"case_outcomes.csv",index=False)
    print("Rendered",len(cases),args.phase,"records. Future values withheld from stdout.")


if __name__=="__main__":main()
