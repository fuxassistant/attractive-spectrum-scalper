import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from experiments.landmark_regimes.events import week_interval
from .build import OUT, read_all, week_of


def joined():
    f = pd.read_parquet(OUT/"features.parquet").merge(pd.read_parquet(OUT/"outcomes.parquet"),on="rid",validate="one_to_one")
    f["hit"] = f.touch.where(f.touch>=0)
    f["bounce_rate"] = f.reject.where(f.reject>=0)
    f["hold_rate"] = f.accepted.where(f.accepted>=0)
    f["retest_rate"] = f.retest.where(f.retest>=0)
    f["role_rate"] = f.new_role.where(f.new_role>=0)
    f["elapsed"] = ((f.touch_ns-f.now)/60e9).where(f.touch==1)
    return f


def attach_controls(f):
    cols = ["rid","now","bin","side","clock_n"]
    # Bracket the actual distance continuously; the opportunity time and side are identical.
    ordinary = f[f.clock_n.eq(0)][cols].copy()
    key = ["now","side","bin"]
    out = f.copy()
    for sign,name in ((-1,"lo"),(1,"hi")):
        for n in (1,2):
            nb = ordinary[key+["rid"]].copy()
            nb["bin"] -= sign*n
            alias = f"{name}_{n}"
            out = out.merge(nb.rename(columns={"rid":alias}),on=key,how="left",validate="one_to_one")
        out[name] = out[name+"_1"].fillna(out[name+"_2"])
        out[name+"_step"] = np.where(out[name+"_1"].notna(),1.,2.)
    for metric in ("hit","bounce_rate","hold_rate","role_rate"):
        rates = f.set_index("rid")[metric]
        a,b = out.lo.map(rates),out.hi.map(rates)
        ctl = (a*out.hi_step+b*out.lo_step)/(out.hi_step+out.lo_step)
        out[metric+"_delta"] = out[metric]-ctl
    return out


def stats(g,keys):
    def summarize(v):
        d = dict(rows=len(v),days=v.day.nunique(),weeks=v.week.nunique(),distance=v.distance.mean(),
                 jumps=v.touch.eq(-2).sum(),unknown_touch=v.touch.eq(-1).sum(),unresolved_duels=((v.touch==1)&(v.reject<0)).sum(),
                 elapsed_median=v.elapsed.median(),dwell_median_s=v.loc[v.touch.eq(1),"dwell_ns"].median()/1e9,
                 crossings_mean=v.loc[v.touch.eq(1),"crossings"].mean())
        for m in ("hit","bounce_rate","hold_rate","retest_rate","role_rate"):
            d[m] = v[m].mean()
            d[m+"_n"] = v[m].count()
            if m+"_delta" in v:
                delta = v[m+"_delta"].dropna()
                d[m+"_matched"] = len(delta)
                d[m+"_delta"] = delta.mean()
                d[m+"_lo"],d[m+"_hi"] = np.nan,np.nan
                if len(delta) and v.loc[delta.index,"week"].nunique()>=3:
                    d[m+"_lo"],d[m+"_hi"] = week_interval(delta,v.loc[delta.index,"day"])
        return pd.Series(d)
    return g.groupby(keys,observed=True).apply(summarize,include_groups=False).reset_index()


def compare(f):
    groups = {"grid":np.ones(len(f),bool),"ordinary":f.clock_n==0,"named":f.clock_n>0,
              "prior_only":(f.clock_prior>0)&(f.clock_week+f.clock_today+f.clock_fresh==0),
              "both_weeks":f.current_and_prior==1,"current_only":(f.clock_n>0)&(f.clock_prior==0),
              "shift_only":(f.shift_n>0)&(f.clock_n==0)}
    frames = [stats(f.loc[mask],["period"]).assign(group=name) for name,mask in groups.items()]
    pd.concat(frames).to_csv(OUT/"level_comparison.csv",index=False)
    links = pd.read_parquet(OUT/"links.parquet")
    routes = f.merge(links,on="rid")
    routes["dist6"] = abs(routes.distance-6.)
    key = ["now","side","source","kind","age"]
    routes = routes.sort_values([*key,"dist6","published","bin"],ascending=[True]*len(key)+[True,False,True]).drop_duplicates(key)
    metrics = ["rid","day","week","period","source","clock","next_clock","kind","age","side","bin","distance",
               "hit","bounce_rate","hold_rate","role_rate","hit_delta","bounce_rate_delta"]
    routes[metrics].to_parquet(OUT/"route_trials.parquet",index=False,compression="zstd")
    test = routes[routes.period.eq("test") & routes.age.ne("fresh")]
    # One physical trial per source, receiving clock, and level even if several origin labels apply.
    dedup = test.drop_duplicates(["rid","source","clock"])
    stats(dedup,["source","clock"]).to_csv(OUT/"route_pairs.csv",index=False)
    stats(test,["kind","age"]).to_csv(OUT/"source_shapes.csv",index=False)
    return routes


def rank_interval(x,y,cluster):
    """Weighted midranks are recalculated on each sample, including repeated values."""
    count = cluster.max()+1
    if count<3:
        return np.nan,np.nan
    _,ix=np.unique(x,return_inverse=True)
    _,iy=np.unique(y,return_inverse=True)
    rng=np.random.default_rng(76520)
    correlations=[]
    for copies in rng.multinomial(count,np.full(count,1/count),size=1200):
        w=copies[cluster]
        nx=np.bincount(ix,weights=w)
        ny=np.bincount(iy,weights=w)
        rx=(np.cumsum(nx)-nx/2)[ix]-w.sum()/2
        ry=(np.cumsum(ny)-ny/2)[iy]-w.sum()/2
        denom=np.sqrt(np.sum(w*rx*rx)*np.sum(w*ry*ry))
        if denom>0:
            correlations.append(np.sum(w*rx*ry)/denom)
    return np.quantile(correlations,[.025,.975]) if correlations else (np.nan,np.nan)


def weekly_series(frame,keys,label):
    measures = [k for k in ("hit","bounce_rate","hold_rate","role_rate","hit_resid","bounce_rate_resid") if k in frame]
    pieces = []
    for metric in measures:
        v = frame.groupby(["week",*keys])[metric].agg(["count","mean"]).reset_index()
        v = v[v["count"]>=2]
        old = v.copy()
        old["week"] = (pd.to_datetime(old.week)+pd.Timedelta(days=7)).dt.strftime("%Y-%m-%d")
        paired = v.merge(old,on=["week",*keys],suffixes=("","_last"))
        for part, g in (("all",paired),("test_full_weeks",paired[paired.week>="2026-08-03"])):
            if len(g)<3:
                continue
            current,last = g["mean"].to_numpy(),g.mean_last.to_numpy()
            by_week = pd.factorize(g.week)[0]
            block = pd.factorize((pd.to_datetime(g.week)-pd.Timestamp("2025-09-29")).dt.days//14)[0]
            lo,hi = rank_interval(current,last,by_week)
            blo,bhi = rank_interval(current,last,block)
            pieces.append(dict(group=label,part=part,metric=metric,n=len(g),weeks=len(np.unique(by_week)),
                               rho=spearmanr(current,last).statistic,lo=lo,hi=hi,fortnight_lo=blo,fortnight_hi=bhi))
    return pieces


def lifetime():
    births = read_all("births")
    slots = read_all("slots")
    visits = read_all("visits")
    first = {(r.now,r.bin):r.first_ns for r in visits.itertuples(index=False)}
    slots["week"] = slots.day.map(week_of)
    by_week = {(s,w):list(g.itertuples(index=False)) for (s,w),g in slots.groupby(["symbol","week"])}
    weeks = {w:(pd.Timestamp(w)+pd.Timedelta(days=7)).strftime("%Y-%m-%d") for _,w in by_week}
    rows=[]
    for r in births.itertuples(index=False):
        w = week_of(r.day)
        nxt = by_week.get((r.symbol,weeks.get(w,"")),[])
        for age, chosen in (("same_day",[s for s in by_week.get((r.symbol,w),[]) if s.day==r.day and s.now>r.published]),
                            ("later_week",[s for s in by_week.get((r.symbol,w),[]) if s.day>r.day]),
                            ("next_week",nxt)):
            avail = [s for s in chosen if s.available]
            eligible = [s for s in avail if abs(s.mid20-r.bin*10)>=40]
            hits = [(s,first[(s.now,r.bin)]) for s in eligible if (s.now,r.bin) in first]
            days = len({s.day for s in avail})
            rows.append(dict(day=r.day,source=r.source,kind=r.kind,bank=r.bank,bin=r.bin,age=age,days=days,
                             observed_slots=len(avail),attempts=len(eligible),hit=bool(hits),
                             missing=any(not s.complete for s in chosen),first_clock=hits[0][0].clock if hits else "",
                             published=r.published,first_ns=hits[0][1] if hits else -1))
    frame=pd.DataFrame(rows)
    frame.to_parquet(OUT/"birth_cohorts.parquet",index=False,compression="zstd")
    frame["period"] = np.where(frame.day>="2026-08-01","test","earlier")
    # The final Friday and rollovers must have an actually observed later same-contract week.
    cohort=frame[(frame.age.ne("next_week")&frame.observed_slots.gt(0))|(frame.age.eq("next_week")&frame.days.ge(3))]
    for name,keys in (("lifetime",["period","age","bank"]),("lifetime_by_clock",["period","age","bank","source"])):
        cohort.groupby(keys).agg(marks=("bin","size"),dates=("day","nunique"),verified=("hit","sum"),rate=("hit","mean"),
                                 breaks=("missing","sum")).reset_index().to_csv(OUT/(name+".csv"),index=False)


if __name__ == "__main__":
    f = attach_controls(joined())
    f[["rid","lo","hi","hit_delta","bounce_rate_delta","hold_rate_delta","role_rate_delta"]].to_parquet(OUT/"neighbors.parquet",index=False)
    compare(f)
    lifetime()
