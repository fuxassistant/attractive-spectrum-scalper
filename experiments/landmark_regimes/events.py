import zlib
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from experiments.brick_risk_player.build import dates
from experiments.brick_risk_player.learn import split
from .calendar import active_clocks,CONTROL,MACRO,MIN,NAMES,OFFSETS,REGULAR_NAMES
from .native import OUT,load_grid

METRICS=("range","big8","flat2","chop")


def seed(value):
    return zlib.crc32(str(value).encode("utf8"))


def week_interval(values,days):
    """Ratio-of-sums cluster bootstrap so a day, not the length of its week, sets its weight."""
    a=pd.DataFrame({"v":np.asarray(values,dtype=float),"d":np.asarray(days)}).dropna()
    if a.empty:return np.nan,np.nan
    w=pd.to_datetime(a.d).dt.to_period("W-SUN")
    counts=a.groupby(w).v.agg(["sum","count"]).to_numpy()
    if len(counts)<3:return np.nan,np.nan
    pick=np.random.default_rng(54191).integers(0,len(counts),(4000,len(counts)))
    sums=counts[pick].sum(axis=1)
    return tuple(np.quantile(sums[:,0]/sums[:,1],[.025,.975]))


def holm(p):
    out=p.copy()
    v=p.dropna().sort_values()
    out.loc[v.index]=np.minimum(1,np.maximum.accumulate(v.to_numpy()*np.arange(len(v),0,-1)))
    return out


def panel(grid):
    windows={(r.start,r.h):r for r in grid.itertuples(index=False)}
    symbols=grid.groupby("day").symbol.first().to_dict()
    evidence=[]; pairs=[]; trend=[]
    all_marks=sorted({t for day in dates() for t,_ in active_clocks(day)})
    marks=np.asarray(all_marks,np.int64)
    for day in dates():
        def window(t,h=5):
            r=windows.get((t,h))
            return r if r is not None and r.symbol==symbols[day] and r.supported else None
        for stamp,bundle in active_clocks(day):
            slices={k:window(stamp+k*MIN) for k in OFFSETS}
            def nearby(k):
                left=stamp+(k-5)*MIN; right=stamp+(k+5)*MIN
                return marks[marks.searchsorted(left,"right"):marks.searchsorted(right,"left")]
            candidates=[k for k in CONTROL if slices[k] is not None and slices[k].fill_supported and not len(nearby(k))]
            left=[k for k in candidates if k<0];right=[k for k in candidates if k>0]
            for name in bundle:
                common=dict(day=day,clock=name,stamp=stamp,bundle="+".join(bundle))
                for k,v in slices.items():
                    if v is not None:
                        evidence.append(dict(common,offset=k,reset=v.reset_start,**{col:getattr(v,col) for col in (*METRICS,"dx","efficiency","range_bp","spread0")}))
                if left and right:
                    # One prespecified donor per event for a paired sign/McNemar test. Report
                    # the higher-precision bilateral mean separately. Donors never affect X.
                    rng=np.random.default_rng(seed((day,stamp)))
                    source=left if rng.random()<.5 else right
                    one=slices[rng.choice(source)]
                    for k in (-5,0,5):
                        v=slices[k]
                        if v is None or not v.fill_supported:continue
                        values=dict(common,offset=k,n_left=len(left),n_right=len(right),
                                    isolated=len(bundle)==1 and not np.any(nearby(k)!=stamp))
                        for m in METRICS:
                            values[m]=getattr(v,m)
                            values[m+"_control"]=(np.mean([getattr(slices[j],m) for j in left])+
                                                  np.mean([getattr(slices[j],m) for j in right]))/2
                            values[m+"_one"]=getattr(one,m)
                        pairs.append(values)
                for k in (-5,0,5):
                    past=slices[k-5]; forward=window(stamp+k*MIN,15)
                    if past is None or forward is None or not forward.fill_supported:continue
                    sign=int(np.sign(past.dx))
                    strong=abs(past.dx)>=1 and past.efficiency>=.5
                    trend.append(dict(common,offset=k,pre_dx=past.dx,strong=strong,
                        follow=forward.long4 if sign>0 else forward.short4,
                        fade=forward.short4 if sign>0 else forward.long4,
                        signed15=sign*forward.dx,raw_dx15=forward.dx,up15=forward.dx>0))
    frames=[pd.DataFrame(v) for v in (evidence,pairs,trend)]
    for f in frames:f["part"]=split(f.day)
    return frames


def periods(f):
    yield "fit",f[f.part.eq("fit")]
    yield "july",f[f.part.eq("july")]
    late=f[~f.part.isin(["fit","july"])]
    yield "test",late
    yield "archive",late[late.part.eq("archive")]
    yield "september",late[late.part.str.startswith("sep")]
    yield "all",f


def contrasts(pairs):
    results=[]
    for part,f in periods(pairs):
        for (clock,k),g in f.groupby(["clock","offset"]):
            for m in METRICS:
                col=m+"_control"
                dif=g[m]-g[col]
                votes=g[m]-g[m+"_one"]
                neq=votes[votes!=0]
                p=binomtest(int((neq>0).sum()),len(neq)).pvalue if len(neq) else 1.
                lo,hi=week_interval(dif,g.day)
                results.append(dict(part=part,clock=clock,offset=k,metric=m,n=len(g),actual=g[m].mean(),
                    control=g[col].mean(),delta=dif.mean(),week_lo=lo,week_hi=hi,p_one=p,
                    isolated_n=g.isolated.sum(),isolated_delta=dif[g.isolated].mean()))
    f=pd.DataFrame(results);f["holm_primary"]=np.nan
    eligible=(f.part=="test")&f.clock.isin(REGULAR_NAMES)&f.offset.isin([-5,0])&f.metric.isin(["range","big8","flat2"])&(f.n>=12)
    f.loc[eligible,"holm_primary"]=holm(f.loc[eligible,"p_one"])
    return f


def directions(f):
    rows=[]
    for part,subset in periods(f):
        for (clock,offset),g in subset.groupby(["clock","offset"]):
            strong=g[g.strong]
            duel=strong[strong.follow!=strong.fade]
            lo,hi=week_interval(duel.follow,duel.day)
            result=binomtest(int(duel.follow.sum()),len(duel)) if len(duel) else None
            exact=result.proportion_ci() if result is not None else (np.nan,np.nan)
            rows.append(dict(part=part,clock=clock,offset=offset,observed=len(g),up_rate=g.up15.mean(),
                      established=len(strong),duels=len(duel),wins=duel.follow.sum(),accuracy=duel.follow.mean(),
                      follow4=strong.follow.mean(),fade4=strong.fade.mean(),mean_oriented15=strong.signed15.mean(),
                      week_lo=lo,week_hi=hi,exact_lo=exact[0],exact_hi=exact[1],
                      p_coin=result.pvalue if result is not None else np.nan))
    d=pd.DataFrame(rows);d["holm_primary"]=np.nan
    ok=d.part.eq("test") & d.clock.isin(REGULAR_NAMES) & d.duels.ge(10)
    d.loc[ok,"holm_primary"]=holm(d.loc[ok,"p_coin"])
    return d


def macro_pairs(grid):
    w={(r.start,r.h):r for r in grid.itertuples(index=False) if r.supported}
    days=dates();local={d:{n:t for t,g in active_clocks(d) for n in g} for d in days}
    rows=[]
    for d in days:
        for n in MACRO:
            if n not in local[d]:continue
            t=local[d][n]
            base=w.get((t-20*MIN,5))
            if base is None:continue
            weekday=pd.Timestamp(d).weekday()
            hm=pd.Timestamp(t,tz="UTC").tz_convert("America/New_York").strftime("%H:%M")
            pool=[]
            for other in days:
                dist=(pd.Timestamp(other)-pd.Timestamp(d)).days
                if not dist or abs(dist)>42 or pd.Timestamp(other).weekday()!=weekday:continue
                clock=pd.Timestamp(other+" "+hm,tz="America/New_York").value
                if any(abs(local[other][m]-clock)<=15*MIN for m in MACRO if m in local[other]):continue
                v=w.get((clock-20*MIN,5))
                if v is not None and all((clock+k*MIN,5) in w for k in (-5,0)):
                    pool.append((abs(np.log((v.range+.1)/(base.range+.1))),abs(dist),dist,clock,other))
            for k in (-5,0):
                a=w.get((t+k*MIN,5))
                if not pool or a is None:continue
                pair=[min(sub) for sign in (-1,1) if (sub:=[p for p in pool if sign*p[2]>0])]
                ctr=[w[p[3]+k*MIN,5] for p in pair]
                rec=dict(day=d,clock=n,offset=k,n_donors=len(ctr),donors=" ".join(p[4] for p in pair))
                for m in METRICS:
                    rec[m]=getattr(a,m);rec[m+"_control"]=np.mean([getattr(c,m) for c in ctr])
                rows.append(rec)
    out=pd.DataFrame(rows);out["part"]=split(out.day)
    return out


def existing_spot():
    pieces=[]; releases=[]
    for label,dirname in (("2012–22","spot_clock_development_v1"),("2023–25","spot_clock_2023_25_v1")):
        base=OUT.parent/"amplitude_trailing_v1"/dirname
        f=pd.read_parquet(base/"clock_observations.parquet")
        b=f.pivot(index=["date","clock"],columns="shift",values=["pre_range_bps","post_range_bps","price_efficiency","net_move_bps"])
        for name,g in b.groupby(level="clock"):
            for m in ("pre_range_bps","post_range_bps","price_efficiency","net_move_bps"):
                valid=g[m][[0,-30,30]].dropna()
                ctr=(valid[-30]+valid[30])/2
                pieces.append(dict(era=label,clock=name,metric=m,n=len(valid),event=valid[0].mean(),
                                   control=ctr.mean(),delta=(valid[0]-ctr).mean()))
        releases.append(pd.read_csv(base/"month_cluster_sensitivity.csv").assign(era=label))
    pd.DataFrame(pieces).to_csv(OUT/"spot_replication.csv",index=False)
    pd.concat(releases).to_csv(OUT/"spot_release_replication.csv",index=False)


def main():
    grid=load_grid()
    path,paired,trend=panel(grid)
    for name,f in (("event_windows",path),("paired_events",paired),("trend_trials",trend)):
        f.to_parquet(OUT/(name+".parquet"),index=False)
    contrasts(paired).to_csv(OUT/"effects.csv",index=False)
    directions(trend).to_csv(OUT/"directions.csv",index=False)
    macro=macro_pairs(grid)
    macro.to_csv(OUT/"macro_matches.csv",index=False)
    a=grid[(grid.h==5)&(grid.minute%5==0)&grid.fill_supported&grid.session.ne("late")].copy()
    a["part"]=split(a.day)
    by_day=a.groupby(["part","day","session"]).agg(n=("start","size"),big8=("big8","mean"),
            flat2=("flat2","mean"),chop=("chop","mean"),width=("range","mean")).reset_index()
    by_day.to_csv(OUT/"sessions_daily.csv",index=False)
    existing_spot()


if __name__=="__main__":main()
