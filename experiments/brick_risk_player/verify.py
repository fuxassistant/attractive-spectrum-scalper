"""Independent vector reference on raw observations and physically truncated feature prefixes."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from experiments.small_take_player.inputs import book,folder
from experiments.small_take_player.context import Context, main_hours
from .build import OUT,KEY,frames,tape
from .levels import LevelMemory,local_features,schedule
from .paths import NS,LAT,ARMS
from .learn import read


def check_day(day,venue=False):
    f=frames(day)
    dest=OUT/"days"/day
    a=pd.read_parquet(dest/"arms.parquet")
    y=pd.read_parquet(dest/"oracle.parquet")
    x=(pd.read_parquet(OUT/"venue_model"/"decisions.parquet",filters=[("day","==",day)]) if venue
       else pd.read_parquet(dest/"x.parquet"))
    q=book(day)
    t=q.available_ns.to_numpy()
    b=q.bid_nano.to_numpy()//LAT;ask=q.ask_nano.to_numpy()//LAT
    valid=q.valid.to_numpy()&(b>0)&(ask>b)&q.bid_size.gt(0).to_numpy()&q.ask_size.gt(0).to_numpy()
    ep=q.epoch.to_numpy()
    bricks=pd.read_parquet(folder(day)/"bricks.parquet")
    echoes=references=checks=0
    for row in f.sample(n=min(16,len(f)),random_state=17).itertuples():
        side,signal,entry=row.side,row.signal_ns,row.entry_ns
        chosen=(a.bank==row.bank)&(a.id==row.id)&(a.relative==row.relative)
        ky=(y.bank==row.bank)&(y.id==row.id)&(y.relative==row.relative)
        start=t.searchsorted(entry,"right")-1
        si=t.searchsorted(signal,"right")-1
        assert si>=0
        deadline=min(entry+5400*NS,main_hours(day)[1]-LAT)
        right=t.searchsorted(deadline+LAT,"right")
        if start<0 or not valid[si:start+1].all() or (ep[si:start+1]!=ep[si]).any():continue
        bad=(~valid[start:right])|(ep[start:right]!=ep[start])|np.r_[False,np.diff(t[start:right])>15*NS]
        first_bad=np.flatnonzero(bad)
        end=start+first_bad[0] if len(first_bad) else right
        if end<=start:continue
        native=(b if side==1 else ask)[start:end]
        paid=ask[start] if side==1 else b[start]
        values=side*(native-paid)
        times=t[start:end].copy();times[0]=entry
        for item in y[ky].itertuples():
            if item.status=="entry_missing":continue
            if item.status=="complete" and item.horizon.startswith("r"):
                scale,n=map(int,item.horizon[1:].split("_"))
                br=bricks[(bricks.sc==scale)&bricks.t.gt(entry)&bricks.t.le(item.end_ns)]
                assert int(br.batch.sum())==item.bodies and br.batch.iloc[:-1].sum()<n<=br.batch.sum()
            k=times.searchsorted(item.end_ns,"right")
            if not k:continue
            v=values[:k]
            assert abs(item.mfe-max(0,v.max())/10)<1e-8 and abs(item.mae+min(0,v.min())/10)<1e-8
            for target in (1,4,8):
                hits=np.flatnonzero(v>=target*10)
                expected=times[hits[0]] if len(hits) else -1
                assert getattr(item,f"hit{target}_ns")==expected
                if len(hits):
                    p=v[:hits[0]+1]
                    assert abs(getattr(item,f"pre{target}_risk")+min(0,p.min())/10)<1e-8
            checks+=1
        for item in a[chosen].itertuples():
            if item.reason=="unknown":continue
            risk={"trail2":20,"trail4":40,"trail8":80,"renko4":40}[item.arm]
            peak=np.maximum.accumulate(values)
            floor=np.where(peak>=10,-20,-risk)
            armed=peak>=20
            floor[armed]=0 if item.arm=="renko4" else peak[armed]-20
            touch=np.flatnonzero(values<=floor)
            trigger=min(deadline,times[touch[0]]) if len(touch) else deadline
            if armed.any() and item.arm=="renko4":
                armed_ns=times[np.flatnonzero(armed)[0]]
                br=bricks[(bricks.sc==100)&bricks.t.gt(armed_ns)&bricks.t.le(trigger)]
                seq=0
                for rb in br.itertuples():
                    seq=seq+rb.batch if rb.di==-side else 0
                    if seq>=2:
                        trigger=rb.t;break
            assert item.trigger_ns==trigger and item.end_ns==trigger+LAT
            k=times.searchsorted(item.end_ns,"right")-1
            np.testing.assert_allclose([item.cash,item.low,item.high],
                                       [values[k]/10,min(0,values[:k+1].min())/10,max(0,values[:k+1].max())/10])
            references+=1
    # Cut raw BBO, levels, prints/VWAP and news-price observations at one signal.
    row=f[f.signal_ok].iloc[len(f[f.signal_ok])//2]
    now=int(row.signal_ns)
    qs=q[q.available_ns<=now]
    inherited=Context(day,row.symbol,qs,cutoff=now).snapshot(now,int(row.side))
    for k,v in inherited.items():
        np.testing.assert_allclose(row[k],v,equal_nan=True,atol=1e-8)
    _,ct,cb,ca,cs=tape(day)
    cut=ct.searchsorted(now,"right")
    ct,cb,ca,cs=(v[:cut] for v in (ct,cb,ca,cs))
    m=(cb+ca)/20
    st=ct[np.flatnonzero(cs!=cs[-1])[-1]+1] if np.any(cs!=cs[-1]) else ct[0]
    prev=ct.searchsorted(now-30*NS,"right")-1
    z=pd.read_parquet(folder(day)/"zones.parquet",filters=[("t","<=",now),("origin","==",0),("sc",">=",100)]).sort_values("t")
    refs=[]
    for stamp,name in schedule(day):
        if stamp>now:continue
        if venue:
            from .calendar_review import open_ref
            name="+".join(k for k in name.split("+") if open_ref(k,day))
            if not name:continue
        j=ct.searchsorted(stamp,"right")-1
        jj=t.searchsorted(stamp,"right")-1
        refs.append((stamp,name,m[j] if j>=0 and cs[j]>=0 and stamp-t[jj]<=15*NS else np.nan))
    p=prev>=0 and cs[prev]==cs[-1]
    result=local_features(SimpleNamespace(side=row.side),m[-1],m[prev] if p else np.nan,
        min(m[prev:]) if p else np.nan,max(m[prev:]) if p else np.nan,now,
        (z.t.to_numpy(),z.center.to_numpy(),("RE"+z.sc.astype(str)).to_numpy()),refs,LevelMemory(ct,cb,ca,cs),st)
    cached=x[(x.id==row.id)&(x.bank==row.bank)&(x.relative==row.relative)].iloc[0]
    for k,v in result.items():
        if isinstance(v,str):assert cached[k]==v
        else:np.testing.assert_allclose(cached[k],v,atol=1e-8,equal_nan=True)
        echoes+=1
    return dict(day=day,raw_horizons=checks,raw_exits=references,prefix_features=len(inherited)+echoes)


if __name__=="__main__":
    selected=["2026-04-01","2026-07-14","2026-08-03","2026-09-11","2026-09-23","2026-09-25"]
    checks=[check_day(d) for d in selected]
    f=pd.read_parquet(OUT/"decisions.parquet")
    p=read("oracle");a=read("arms")
    assert len(p)==12*len(f) and len(a)==4*len(f) and not f.duplicated(KEY).any()
    assert not p.duplicated(KEY+["horizon"]).any() and not a.duplicated(KEY+["arm"]).any()
    assert a.loc[a.reason.eq("unknown"),"cash"].isna().all()
    assert a.loc[a.reason.ne("unknown"),"cash"].notna().all()
    assert not any(k in f for k in ("mfe","cash","status","hit8_ns","outcome","trigger_ns","pre8_risk"))
    permitted=f[f.request_full]
    assert permitted.relative.eq(permitted.best_full).all() and permitted.eligible.all()
    report=dict(days=int(f.day.nunique()),entry_pairs=len(f)//2,counterfactual_sides=len(f),horizon_rows=len(p),
                exit_rows=len(a),commission=0,latency_ms=100,raw_checks=checks)
    if (OUT/"venue_model"/"models.json").exists():
        from scipy.special import expit
        from .calendar_review import open_ref
        d=OUT/"venue_model"
        v=pd.read_parquet(d/"decisions.parquet")
        for name,m in json.loads((d/"models.json").read_text()).items():
            prep=m["preprocessing"]
            src=v[m["features"]].astype(float)
            scaled=src.fillna(pd.Series(prep["median"])).clip(pd.Series(prep["floor"]),pd.Series(prep["ceiling"]),axis=1)
            scaled=pd.concat([scaled,src[prep["missing"]].isna().astype(float).add_suffix("_missing")],axis=1)
            scaled=(scaled-pd.Series(prep["center"]))/pd.Series(prep["sd"])
            p8=expit(m["direction_intercept"]+scaled@pd.Series(m["direction_weights"]))
            ev=m["cash_intercept"]+scaled@pd.Series(m["cash_weights"])
            np.testing.assert_allclose(p8,v["p_"+name],atol=1e-10)
            np.testing.assert_allclose(ev,v["ev_"+name],atol=1e-10)
        for col in ("ahead_src","back_src","next_clock"):
            assert all(open_ref(k,day) for s,day in zip(v[col],v.day) if isinstance(s,str) for k in s.split("+"))
        t=pd.read_parquet(d/"ledger.parquet").query("policy=='full' and arm=='trail4'")
        for day,g in t.groupby("day"):
            free=-1
            for r in g.sort_values("signal_ns").itertuples():
                assert r.signal_ns>=free
                free=r.end_ns if r.end_ns>=0 else min(r.signal_ns+5400*NS+2*LAT,main_hours(day)[1])
        report["venue_prefix_checks"]=[check_day(day,True) for day in ("2026-08-31","2026-09-25")]
        report["venue_scores_reconstructed"]=len(v)*3*2
    (OUT/"verification.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report))
