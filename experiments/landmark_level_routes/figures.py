import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from experiments.brick_risk_player.build import tape
from experiments.landmark_regimes.atlas import LABELS
from .atlas_stats import joined
from .build import OUT, MIN, NS, read_all


def broad_map(births,slots):
    v=slots[slots.day.between("2026-08-10","2026-08-21")]
    days=sorted(v.day.unique())
    ref=v[v.day.eq("2026-08-17")&v.clock.eq("London")].iloc[0]
    hist=births[(births.bank=="clock")&(births.symbol==ref.symbol)&births.day.between(days[0],"2026-08-14")]
    pool=hist.groupby("bin").agg(n=("day","nunique"),first=("published","min"),source=("source","first")).reset_index()
    pool["dist"]=abs(pool.bin*.5-ref.mid20/20)
    chosen=[]
    for row in pool.sort_values(["dist","n"],ascending=[True,False]).itertuples():
        if all(abs(row.bin-r.bin)>=12 for r in chosen):
            chosen.append(row)
        if len(chosen)==3:
            break
    fig,(ax,bx)=plt.subplots(2,1,figsize=(12.6,6.2),height_ratios=(2,1),layout="constrained")
    limit=20.75*60
    for i,day in enumerate(days):
        _,t,b,a,seg=tape(day)
        zero=pd.Timestamp(day,tz="UTC").value
        valid=(seg>=0)&(t<zero+int(limit*MIN))
        m=(t[valid]-zero)//MIN
        frame=pd.DataFrame({"m":m,"p":(a[valid]+b[valid])/20}).groupby("m").p.agg(["min","max","last"])
        xy=i+frame.index.to_numpy()/limit
        for run in np.split(np.arange(len(frame)),np.flatnonzero(np.diff(frame.index)>1)+1):
            if len(run):
                ax.fill_between(xy[run],frame["min"].to_numpy()[run],frame["max"].to_numpy()[run],color="#5c929b",alpha=.42)
                ax.plot(xy[run],frame["last"].to_numpy()[run],color="#235967",lw=.55)
        for r,color in zip(chosen,("#a54a41","#9e7424","#574b8a")):
            born=pd.Timestamp(r.first,tz="UTC")
            j=days.index(born.strftime("%Y-%m-%d"))
            origin=j+(born.hour*60+born.minute)/limit
            if i==j:
                ax.hlines(r.bin*.5,origin,len(days),color=color,lw=1.1,linestyle="--",
                          label=f"{r.bin*.5:.2f} · {LABELS.get(r.source,r.source)} · {born:%d.%m}")
                ax.scatter(origin,r.bin*.5,s=18,color=color,zorder=4)
        if day==ref.day:
            hr=np.asarray(frame.index)/60
            bx.fill_between(hr,frame["min"],frame["max"],alpha=.3,color="#5c929b")
            bx.plot(hr,frame["last"],lw=.9,color="#235967")
            for r,color in zip(chosen,("#a54a41","#9e7424","#574b8a")):
                bx.axhline(r.bin*.5,color=color,lw=.9,ls="--")
            for row in v[v.day==day].itertuples():
                h=(row.now-zero)/MIN/60
                bx.axvline(h,color="#a0a8aa",lw=.45)
            bx.set(title="17 августа · вертикальные линии обозначают моменты решений",xlabel="UTC, час",ylabel="GC, USD/oz")
    ax.axvspan(5,len(days),color="#d8e3ec",alpha=.2);ax.axvline(5,color="#7d8e95",lw=.8)
    ax.set(xlim=(0,len(days)),xticks=np.arange(len(days))+.42,xticklabels=[d[8:10]+".08" for d in days],ylabel="GC, USD/oz")
    ax.legend(fontsize=8,loc="upper left")
    ax.set_title("Где цена снова встретила уровни прошлой недели",loc="left",fontsize=15)
    fig.savefig(OUT/"weeks.png",dpi=144);plt.close(fig)


def episodes(f):
    g=f[(f.period=="test")&(f.clock_prior>0)&f.reject.eq(1)&f.complete.eq(1)]
    rows=[]
    for scenario,cond in (("Отскок, затем проход и ретест",(g.accepted==1)&(g.retest==1)&(g.new_role==1)),
                          ("Отскок без последующего удержания за уровнем",g.accepted==0)):
        trials=g[cond & g.minutes.between(20,115)].sort_values(["day","now","bin"])
        rows.append((scenario,trials.iloc[len(trials)//2]))
    fig,axes=plt.subplots(2,1,figsize=(11,6.3),layout="constrained")
    origins=pd.read_parquet(OUT/"links.parquet")
    for ax,(title,r) in zip(axes,rows):
        _,t,b,a,seg=tape(r.day)
        lo=t.searchsorted(r.now-5*MIN);hi=t.searchsorted(r.deadline)
        v=pd.DataFrame({"m":(t[lo:hi]-r.now)//(3*NS),"px":(b[lo:hi]+a[lo:hi])/20})
        bars=v.groupby("m").px.agg(["min","max","last"])
        x=bars.index.to_numpy()/20
        ax.fill_between(x,bars["min"],bars["max"],color="#548b93",alpha=.3)
        ax.plot(x,bars["last"],lw=.7,color="#275e6b")
        center=r.bin*.5
        ax.axhspan(center-.5,center+.5,color="#cd9c30",alpha=.35,label=f"зона {center:.2f} ±0.5")
        for col,label,color in (("touch_ns","касание","#a96e22"),("reaction_ns","отскок 2","#287253"),
                                ("accept_ns","30 с за уровнем","#ab493b"),("retest_ns","ретест","#664d90")):
            stamp=r[col]
            if stamp>=0:
                j=t.searchsorted(stamp,"right")-1
                ax.scatter((stamp-r.now)/MIN,(b[j]+a[j])/20,s=33,color=color,label=label,zorder=5)
        prev=origins[(origins.rid==r.rid)&(origins.age=="prior")].sort_values("published").iloc[-1]
        ax.axvline(0,color="#999",lw=.8)
        ax.set_title(f"{title}   ·   {r.day}   ·   {r.clock} → {r.next_clock}",loc="left",fontsize=11)
        ax.set_ylabel("USD/oz");ax.legend(fontsize=8,loc="best",ncol=3)
        ax.set_xlabel(f"Минуты от решения. Уровень известен с {pd.Timestamp(prev.published,tz='UTC'):%d.%m %H:%M} UTC · {prev.source} {prev.kind}")
    fig.savefig(OUT/"episodes.png",dpi=144);plt.close(fig)


def interactive():
    trials=pd.read_parquet(OUT/"route_trials.parquet",filters=[("period","==","test")])
    trials=trials[trials.age!="fresh"].merge(pd.read_parquet(OUT/"neighbors.parquet",
        columns=["rid","hold_rate_delta","role_rate_delta"]),on="rid",validate="many_to_one")
    trials=trials.merge(pd.read_parquet(OUT/"outcomes.parquet",columns=["rid","retest"]),on="rid",validate="many_to_one")
    trials=trials.merge(pd.read_parquet(OUT/"features.parquet",columns=["rid","current_and_prior"]),on="rid",validate="many_to_one")
    trials["retest_rate"]=trials.retest.where(trials.retest>=0)
    data=[]
    for age,sub in (("all",trials),("today",trials[trials.age=="today"]),("week",trials[trials.age=="week"]),
                    ("prior",trials[trials.age=="prior"]),("both",trials[trials.current_and_prior==1])):
        for (source,clock),v in sub.drop_duplicates(["rid","source","clock"]).groupby(["source","clock"]):
            row=dict(source=source,clock=clock,age=age,rows=len(v),days=v.day.nunique())
            for metric in ("hit","bounce_rate","hold_rate","retest_rate","role_rate"):
                row[metric]=v[metric].mean()
                row[metric+"_n"]=v[metric].count()
                if metric+"_delta" in v:
                    row[metric+"_delta"]=v[metric+"_delta"].mean()
                    row[metric+"_matched"]=v[metric+"_delta"].count()
            data.append(row)
    data=pd.DataFrame(data)
    from pathlib import Path
    template=Path(__file__).with_name("atlas_template.html").read_text(encoding="utf8")
    (OUT/"atlas.html").write_text(template.replace("__ROWS__",data.to_json(orient="records",double_precision=4))
                                  .replace("__LABELS__",json.dumps(LABELS,ensure_ascii=False)),encoding="utf8")


def route_examples():
    ledger=pd.read_parquet(OUT/"two_level_ledger.parquet")
    paths=pd.read_parquet(OUT/"outcomes.parquet")[["rid","accept_ns"]]
    g=ledger[(ledger.period=="test")&(ledger.bank=="clock")&(ledger.rule=="role")&ledger.route_status.gt(0)].merge(paths,on="rid")
    g=g[(g.signal-g.touch_ns<=20*MIN)&(g.source_ns//(1440*MIN)<g.now//(1440*MIN))].sort_values("signal")
    examples=g.drop_duplicates("trade_side")
    fig,axes=plt.subplots(len(examples),1,figsize=(11,6.4),layout="constrained")
    receipts=[]
    for ax,r in zip(np.atleast_1d(axes),examples.itertuples()):
        _,t,b,a,seg=tape(r.day)
        start=max(r.now,r.touch_ns-2*MIN)
        end=min(r.deadline+NS//10,r.signal+15*MIN+NS//10)
        i=t.searchsorted(start,"left");j=t.searchsorted(end,"right")
        v=pd.DataFrame({"g":(t[i:j]-r.signal)//(2*NS),"p":(b[i:j]+a[i:j])/20}).groupby("g").p.agg(["min","max","last"])
        x=v.index.to_numpy()/30
        ax.fill_between(x,v["min"],v["max"],color="#52919a",alpha=.3)
        ax.plot(x,v["last"],lw=.8,color="#275d69")
        wall=r.bin*.5;goal=r.target_bin*.5-r.trade_side*.5;stop=wall-r.trade_side*2
        ax.axhspan(wall-.5,wall+.5,color="#cca445",alpha=.28,label=f"исходная зона {wall:.2f}")
        ax.axhline(goal,color="#23865a",ls="--",label=f"цель {goal:.2f}")
        ax.axhline(stop,color="#b2463d",ls=":",label=f"стоп {stop:.2f}")
        for when,label,color in ((r.touch_ns,"первое касание","#ab792d"),(r.accept_ns,"30 с за зоной","#92466b")):
            idx=t.searchsorted(when,"right")-1
            ax.scatter((when-r.signal)/MIN,(b[idx]+a[idx])/20,color=color,s=32,zorder=6,label=label)
        entry=r.signal+NS//10;k=t.searchsorted(entry,"right")-1
        paid=(a[k] if r.trade_side>0 else b[k])/10
        ax.scatter((entry-r.signal)/MIN,paid,marker="^" if r.trade_side>0 else "v",color="#155f4e",s=66,label="вход на ретесте",zorder=7)
        ax.scatter((r.route_end-r.signal)/MIN,paid+r.trade_side*r.route_cash,marker="X",color="#7e3430",s=61,label="выход",zorder=7)
        ax.axvline(0,color="#7c8586",lw=.7)
        ax.set(ylabel="GC, USD/oz",xlabel="Минуты от ретеста. Ход после закрытия показан до исходного срока.")
        title=f"{r.day} · {pd.Timestamp(r.signal,tz='UTC'):%H:%M:%S} UTC · {'LONG' if r.trade_side>0 else 'SHORT'} {paid:.2f} · результат {r.route_cash:+.1f} USD/oz"
        ax.set_title(title,loc="left",fontsize=11);ax.legend(fontsize=7,loc="best",ncol=3)
        receipts.append(dict(day=r.day,rid=r.rid,side=r.trade_side,wall=wall,source=r.source,source_ns=r.source_ns,
                             target=goal,target_source=r.target_source,target_ns=r.target_ns,signal=r.signal,
                             paid=paid,exit=r.route_end,cash=r.route_cash))
    pd.DataFrame(receipts).to_csv(OUT/"illustrated_trades.csv",index=False)
    fig.savefig(OUT/"retest_trades.png",dpi=140);plt.close(fig)


def equity_figure():
    from .build import all_days
    data=pd.read_parquet(OUT/"target_controls.parquet")
    cash=data.groupby("day")[["real","mirror","constant"]].sum().reindex(all_days(),fill_value=0.)
    cash.index=pd.to_datetime(cash.index)
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11.8,3.9),layout="constrained",width_ratios=(1.5,1))
    cutoff=pd.Timestamp("2026-08-03")
    for chart,panel,title in ((ax,cash,"244 доступных дня"),(bx,cash.loc[cutoff:],"35 поздних дат, счёт с нуля")):
        running=panel.cumsum()
        chart.axhline(0,color="#66747a",lw=.7)
        for key,label,color,style in (("real","Вторая цель карты","#18676c","-"),
                                      ("constant","Цель 5,50 от цены","#b5813c","--"),
                                      ("mirror","Зеркальная сторона","#9a585b","-")):
            chart.plot(running.index,running[key],color=color,ls=style,lw=1.6,label=label)
        chart.set_title(title,loc="left",fontsize=12);chart.grid(axis="y",alpha=.18)
        chart.set_ylabel("Накопленный результат, USD/oz")
        chart.tick_params(axis="x",labelrotation=25)
    ax.axvline(cutoff,color="#677e88",ls=":",lw=1)
    ax.legend(fontsize=8)
    from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
    for axis in (ax,bx):
        locator=AutoDateLocator(minticks=3,maxticks=6)
        axis.xaxis.set_major_locator(locator);axis.xaxis.set_major_formatter(ConciseDateFormatter(locator))
    fig.suptitle("Один вход на первом ретесте после прохода",fontsize=14)
    fig.savefig(OUT/"equity.png",dpi=140);plt.close(fig)


if __name__=="__main__":
    broad_map(read_all("births"),read_all("slots"))
    episodes(joined())
    route_examples()
    equity_figure()
    interactive()
