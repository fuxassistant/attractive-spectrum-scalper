"""Frozen clock selection and charts rendered from columns/time prefixes available at signal."""
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
HERE=Path(__file__).resolve().parent
CROSS=HERE.parent
RUN=CROSS.parent
SMALL=RUN/"small_bricks"
sys.path.insert(0,str(CROSS))
import labels as cross
from build_small import archive,clock_features,build_bricks
NS=10**9
DAY="2026-04-16"
SOURCE=RUN.parent/"gc_session_trend_20261124"


def select():
    targets=[("L","Europe/London","08:15"),("N","America/New_York","09:15")]
    time_values=[pd.Timestamp(DAY+" "+h,tz=zone).value for _,zone,h in targets]
    d=pd.read_parquet(SMALL/"meta.parquet",columns=["origin_id","date","signal_ns","priority","fold_id","exit_ns"])
    clocks=pd.read_parquet(CROSS/"labels.parquet",columns=["origin_id","exit_2","exit_5"])
    d=d.merge(clocks,on="origin_id",validate="one_to_one")
    d=d[d.fold_id.ge(0)].sort_values(["signal_ns","priority","origin_id"])
    free=-1;pointer=0;selected=[]
    for row in d.itertuples():
        if row.signal_ns<free:continue
        if row.date==DAY and row.signal_ns>=time_values[pointer]:
            name,zone,h=targets[pointer]
            selected.append(dict(case_id=name,origin_id=int(row.origin_id),zone=zone,anchor=h))
            pointer+=1
            if pointer==len(targets):break
        # A published time of a previous position is used only to check occupancy
        # before the next signal. The choice above does not read its candidate's exit.
        free=max(c if c>=0 else row.signal_ns+901*NS for c in (row.exit_ns,row.exit_2,row.exit_5))
    assert len(selected)==2
    return selected


def native(m,end,catalog):
    data=pq.read_table(Path(catalog[m.utc_date][0]["market"])/"quotes.parquet",columns=archive.QCOL,
        filters=[("available_ns",">=",int(m.segment_start)),("available_ns","<=",int(end))],use_threads=False)
    frame=data.to_pandas().drop_duplicates("available_ns",keep="last")
    ok=frame.valid&frame.epoch.eq(m.epoch)
    first_bad=np.flatnonzero(~ok.to_numpy())
    if len(first_bad):frame=frame.iloc[:first_bad[0]]
    stamp=frame.available_ns.to_numpy();gap=np.flatnonzero(np.diff(stamp)>5*NS)
    if len(gap):frame=frame.iloc[:gap[0]+1]
    return frame


def stamp(at,zone,precision="s"):
    s=pd.Timestamp(int(at),tz="UTC").tz_convert(zone)
    return s.strftime("%H:%M:%S.%f")[:-3] if precision=="ms" else s.strftime("%H:%M:%S")


def build(pick,meta,bank,statics,catalog,zeros):
    row=meta.loc[pick["origin_id"]]
    ix=pick["origin_id"];assert bank["origin_id"][ix]==ix
    fields=json.loads((SMALL/"schema.json").read_text())["static_names"]
    x=dict(zip(fields,statics[ix]))
    seq=bank["seq"][ix];seq=seq[seq[:,-1]>0]
    qt=native(row,row.signal_ns,catalog)
    t=qt.available_ns.to_numpy();assert t[-1]==row.signal_ns
    mid=(qt.bid_nano.to_numpy()+qt.ask_nano.to_numpy())//2
    price=mid/NS
    zero=int(zeros.loc[(row.date,row.symbol)])
    coarse=pd.read_parquet(CROSS/"labels.parquet",columns=["origin_id","alignment_2","alignment_5","age_2","age_5"],
                           filters=[("origin_id","==",int(ix))]).iloc[0]
    coarse_events={}
    macro=[]
    for k in [2,5]:
        at,side=cross.clock(t,mid,zero,k)
        if not len(at):
            assert coarse[f"alignment_{k}"]==0
            macro.append(f"Re{k*100}: ещё нет пакетов");continue
        assert (at<=row.signal_ns).all() and side[-1]*row.side==coarse[f"alignment_{k}"]
        np.testing.assert_allclose((row.signal_ns-at[-1])/NS,coarse[f"age_{k}"],rtol=1e-5)
        coarse_events[k]=(at,side)
        macro.append(f"Re{k*100} {'↑' if side[-1]>0 else '↓'} · {int(round((row.signal_ns-at[-1])/NS))} с назад")
    step=int(round(row.scale*NS))
    begin=np.flatnonzero((mid-zero)%step==0)[0]
    z=np.empty(0,np.int64)
    br=build_bricks(t[begin:],mid[begin:],z,z,z,step_nano=step)
    br=br[br.complete].tail(len(seq))
    assert len(br)==len(seq) and br.end_ns.iat[-1]==row.signal_ns and br.end_ns.iat[0]==row.seq_start_ns
    np.testing.assert_array_equal(br.direction.to_numpy()*row.side,seq[:,0])
    rel=(t-row.signal_ns)/NS
    physical=(rel>=-300)&(rel<=0)
    start_sec=rel[physical][0]
    start_ns=row.signal_ns+int(start_sec*NS)
    times=np.unique(np.r_[np.arange(start_ns,row.signal_ns,5*NS),row.signal_ns]).astype(np.int64)
    minute=pd.read_parquet(SOURCE/"features/minutes.parquet",filters=[("symbol","==",row.symbol),
                                             ("utc_date","in",[DAY,"2026-04-15"])])
    minute=minute[np.maximum(minute.available_ns,minute.selector_ns)<=row.signal_ns]
    probes=pd.DataFrame(dict(signal_ns=times,date=row.date,scale=row.scale,side=row.side,
                           mid=price[t.searchsorted(times,"right")-1]))
    context=clock_features.context(probes,minute)
    fig=plt.figure(figsize=(13.3,7.6))
    grid=fig.add_gridspec(2,2,height_ratios=[1.45,1],hspace=.48,wspace=.16,left=.085,bottom=.105,right=.98,top=.81)
    a=fig.add_subplot(grid[0,:]);b=fig.add_subplot(grid[1,0]);c=fig.add_subplot(grid[1,1])
    a.fill_between(rel[physical],qt.bid_nano.to_numpy()[physical]/NS,qt.ask_nano.to_numpy()[physical]/NS,
                   color="#99a9b0",alpha=.27)
    a.plot(rel[physical],price[physical],color="#354855",lw=.8,label="mid и спред")
    lo=price[physical].min();hi=price[physical].max();pad=max(.9,.24*(hi-lo));lower=lo-pad;upper=hi+pad
    outside=[]
    for key,label,col in [("day","День","#856db2"),("london","Лондон","#528cbd"),("america","Нью-Йорк","#c3808c")]:
        f="o_"+key+"_vwap_dist"
        vw=probes.mid-row.side*row.scale*context[f]
        value=vw.iat[-1]
        if not np.isfinite(value):continue
        np.testing.assert_allclose(value,row.mid-row.side*row.scale*x[f],atol=2e-5)
        if lower<=value<=upper:
            a.step((times-row.signal_ns)/NS,vw,where="post",lw=1.5,alpha=.65,label="VWAP "+label,color=col)
        else:outside.append(label+" "+f"{value:.2f}")
    zones=[]
    for key,sign in [("zone_forward_distance",row.side),("zone_behind_distance",-row.side)]:
        val=row.mid+sign*row.scale*x[key]
        if np.isfinite(val):
            zones.append(val)
            if lower<=val<=upper:a.hlines(val,max(-52,start_sec),0,lw=1.55,ls=":",color="#ae7633")
    if zones:a.plot([],[],lw=1.55,ls=":",color="#ae7633",label="POI на сигнале")
    for k,(at,dirs) in coarse_events.items():
        within=(at>=start_ns)
        for s in [1,-1]:
            choice=at[within&(dirs==s)]
            a.scatter((choice-row.signal_ns)/NS,price[t.searchsorted(choice)],marker="^" if s==1 else "v",
                s=19 if k==2 else 50,facecolors="none",edgecolors="#259182" if s==1 else "#b96943",lw=.8)
    a.axvline(0,color="#657781",lw=1);a.scatter([0],[row.mid],color="#253d49",s=24)
    a.set(xlabel="Секунды до решения",ylabel="GC, USD/oz",xlim=(start_sec,3),ylim=(lower,upper))
    a.legend(fontsize=8,loc="best",ncol=3)
    ids=np.arange(len(seq));colors=np.where(br.direction.to_numpy()>0,"#258875","#b76b50")
    for i,bar in enumerate(br.itertuples()):
        op=bar.open_px;close=bar.close_px
        b.bar(i,abs(close-op),bottom=min(op,close),width=.72,color=colors[i])
    b.set(xlabel="Последние опубликованные пакеты, по порядку",ylabel="Цена решётки, USD/oz",
          xticks=[0,len(ids)//2,len(ids)-1],xticklabels=[1,len(ids)//2+1,len(ids)])
    v=np.expm1(seq[:,6]);obs=np.isfinite(v)
    c.bar(ids[obs],v[obs],width=.72,color=colors[obs])
    if not obs.all():c.scatter(ids[~obs],np.zeros((~obs).sum()),marker="x",c="#555555")
    c.set(xlabel="Те же пакеты",ylabel="Контракты на доллар",
          xticks=[0,len(ids)//2,len(ids)-1],xticklabels=[1,len(ids)//2+1,len(ids)])
    display_side="LONG" if row.side==1 else "SHORT"
    title=f"{pick['case_id']}  •  {stamp(row.signal_ns,pick['zone'],'ms')} {pick['zone']}  •  Re{round(100*row.scale)}/{row.confirmation}  •  {display_side}"
    fig.text(.052,.94,title,fontsize=17,weight="bold",color="#233845")
    fig.text(.052,.89,f"16 апреля 2026    ·    bid {qt.bid_nano.iat[-1]/NS:.2f}   ask {qt.ask_nano.iat[-1]/NS:.2f}    ·    "+"    |    ".join(macro),fontsize=10)
    poi_text="POI не опубликован" if not zones else ("POI "+ " / ".join(f"{p:.2f}" for p in sorted(set(zones))))
    fig.text(.052,.846,poi_text + ("     ·     VWAP вне границ графика  "+", ".join(outside) if outside else ""),
             fontsize=9,color="#586369")
    fig.text(.052,.035,"Граница справа — торговый сигнал. Треугольник — уже опубликованный крупный пакет; размер метки соответствует Re200 / Re500.",fontsize=8,color="#596771")
    for ax in [a,b,c]:ax.spines[["top","right"]].set_visible(False);ax.ticklabel_format(useOffset=False,axis="y")
    destination=HERE/"prefix"/(pick["case_id"]+".png");destination.parent.mkdir(exist_ok=True)
    fig.savefig(destination,dpi=140,facecolor="white");plt.close(fig)
    return dict(**pick,signal_ns=int(row.signal_ns),decision_second=float(row.signal_ns%int(86400*NS))/NS,
        actual_time=stamp(row.signal_ns,pick["zone"],"ms"),side=display_side,scale=float(row.scale),
        confirmation=int(row.confirmation),local_clock=pick["zone"],file=str(destination),
        prefix_last_ns=int(t[-1]),utc_date=row.utc_date,quote_start_ns=int(t[0]),symbol=row.symbol)


def main():
    if (HERE/"blind_review.json").exists():raise SystemExit("Prefix sealed")
    picks=select()
    cols=["origin_id","date","utc_date","symbol","epoch","segment_start","signal_ns","priority","side","scale",
          "confirmation","mid","session_bucket","x_spread","seq_start_ns"]
    m=pd.read_parquet(SMALL/"meta.parquet",columns=cols,filters=[("origin_id","in",[p["origin_id"] for p in picks])]).set_index("origin_id")
    z=pd.read_csv(SOURCE/"data/sessions.csv",usecols=["date","symbol","zero"]).set_index(["date","symbol"]).zero
    c=archive.replay.source_catalog()
    with np.load(SMALL/"arrays.npz") as b:
        static=b["static"]
        cases=[build(p,m,b,static,c,z) for p in picks]
    (HERE/"prefix_cases.json").write_text(json.dumps(dict(cases=cases),indent=2,ensure_ascii=False),encoding="utf-8")
    print([(p["case_id"],p["actual_time"],p["side"]) for p in cases])


if __name__=="__main__":main()
