"""Sealed entry review of overnight-edge attempts, using the published quote clock."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at
from spectrum.features.renko import _crossings

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "research_results/adaptive_poi_route"
OUT = DATA / "visual"
NS = 1_000_000_000
MIN = 60 * NS
STRUCTURE = "poi_edge_clock"
FIXED = "fixed_15"


def dt(n):
    return pd.to_datetime(n, unit="ns", utc=True)


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def candidates():
    return pd.read_parquet(DATA / "candidates.parquet").set_index("candidate_id", verify_integrity=True)


def select():
    """Private selector: returns anonymized IDs only; rationale opens after sealing."""
    x = candidates().query("split == 'test'").copy()
    y = pd.read_parquet(DATA / "outcomes.parquet", columns=["candidate_id", "arm", "pnl", "known"])
    wide = y[y.known].pivot(index="candidate_id", columns="arm", values="pnl")
    x["delta"] = (wide[STRUCTURE] - wide[FIXED]).reindex(x.index)
    x["f"] = wide[FIXED].reindex(x.index)
    x["s"] = wide[STRUCTURE].reindex(x.index)
    selected = {}

    def pick(tag, options):
        options = options[~options.index.isin(selected)]
        if len(options):
            selected[options.index[0]] = tag

    # Four calendar weeks drawn without consulting the rewards. One entry per week
    # gets a second independent, stable draw. Additional cases exercise failure modes.
    day = pd.to_datetime(x.day.astype(str))
    monday = (day - pd.to_timedelta(day.dt.dayofweek, unit="D")).dt.strftime("%Y-%m-%d")
    rng = np.random.default_rng(20261128)
    weeks = sorted(rng.choice(sorted(monday.unique()), size=4, replace=False))
    for week in weeks:
        entries = x[monday.eq(week)].sort_values("signal_ns")
        start = int(rng.integers(len(entries)))
        pick(f"random week {week}", entries.iloc[[start]])
    pairs = x.dropna(subset=["delta"]).sort_values(["delta", "signal_ns"], kind="stable")
    if len(pairs) and pairs.index[0] not in selected:
        pick("minimum paired delta", pairs)
    if len(pairs) and pairs.index[-1] not in selected:
        pick("maximum paired delta", pairs.iloc[::-1])
    med = pairs.assign(dist=(pairs.delta-pairs.delta.median()).abs()).sort_values(["dist", "signal_ns"])
    if not med.empty and not x.loc[list(selected), "delta"].eq(med.delta.iloc[0]).any():
        pick("median paired delta", med)
    opposed = pairs[pairs.f*pairs.s < 0]
    if not opposed.index.isin(selected).any():
        pick("sign disagreement", opposed.sort_values("signal_ns"))
    for side in (1, -1):
        if not x.loc[list(selected),"side"].eq(side).any():
            pick("opposite side", pairs[pairs.side.eq(side)].sort_values("signal_ns"))
    if not x.loc[list(selected), "poi_target"].isna().any():
        pick("no published destination ahead", x[x.poi_target.isna()].sort_values("signal_ns"))
    incomplete = x[x.s.isna() & x.poi_target.notna()]
    if not incomplete.index.isin(selected).any():
        pick("unsupported structural outcome", incomplete.sort_values("signal_ns"))
    order = sorted(selected, key=lambda k:hashlib.sha256(f"adaptive-entry-review|{k}".encode()).digest())
    cases = [dict(case_id=f"c{i:02}", candidate_id=str(k)) for i,k in enumerate(order,1)]
    save_json(OUT/"prefix_cases.json", {"cases":cases})
    save_json(OUT/"selection_reveal.json", {c["case_id"]:selected[k] for c,k in zip(cases,order)})


def price_trace(ax, t, price, left, right, color):
    sel=(t>=left)&(t<=right)
    stamps, marks=t[sel], price[sel]
    if not len(stamps):
        return
    # Retain actual highs/lows in each horizontal pixel group; no future values in prefix mode.
    groups=(stamps-left)//max(1,(right-left)//850)
    frame=pd.DataFrame({"g":groups,"p":marks})
    extrema=frame.groupby("g",sort=False).p.agg(["idxmin","idxmax"]).values.ravel()
    keep=np.unique(np.r_[0,extrema,len(stamps)-1])
    ax.plot(dt(stamps[keep]),marks[keep],color=color,linewidth=.9)


def horizontal(ax, level, color, label, bounds):
    if not np.isfinite(level):
        return
    if bounds[0]<=level<=bounds[1]:
        ax.axhline(level, color=color, linewidth=1.2, linestyle="--", label=label)


def observed_context(ax, t, b, a, seg, i, moment, left):
    """Only process the available segment prefix. The held line is a chart coordinate."""
    first = np.flatnonzero(seg[:i+1] == seg[i])[0]
    qtime = t[first:i+1]
    units = b[first:i+1].astype(np.int64) + a[first:i+1]
    bricks = np.asarray(_crossings(units, 40, 2), dtype=np.int64)[:-1]
    stamps = qtime[bricks[:, 0]]
    close = bricks[:, 2] / 20.
    if len(stamps):
        j = max(0, stamps.searchsorted(left, side="right")-1)
        ax.step(dt(np.r_[stamps[j:], moment]), np.r_[close[j:], close[-1]], where="post",
                lw=1, alpha=.85, color="#6755a2", label="Renko 2 USD")
    secs = moment + np.arange(-299, 1, dtype=np.int64) * NS
    if qtime[0] > moment-5*MIN:
        return "Пять минут непрерывных котировок недоступны."
    eq = qtime.searchsorted(secs, side="right")-1
    dwell = np.count_nonzero(np.abs(units[eq]-units[-1]) <= 10)
    k = qtime.searchsorted(moment-5*MIN, side="right")-1
    churn = np.count_nonzero(np.diff((a-b)[first+k:i+1])) / 300.
    n = int(bricks[stamps > moment-5*MIN, 5].sum())
    return f"5 мин: {dwell} c в ±0.50 от текущей цены  ·  спред менялся {churn:.2f} раз/с  ·  Renko {n} тел"


def shadow(t,b,a,seg,opening,entry,side,target,stop,end):
    """Follow liquidation BBO through deadline/first coverage break, irrespective of any real exit."""
    start=t.searchsorted(opening,"right")-1
    h=min(t.searchsorted(end,"right"),len(t))
    if start<0 or h<=start or seg[start]<0:
        return {}
    lost=np.flatnonzero(seg[start:h]!=seg[start])
    if len(lost): h=start+int(lost[0])
    liquidation=(b if side==1 else a)[start:h]/10.
    cash=side*(liquidation-entry)
    stamps=np.maximum(t[start:h],opening)
    goal=np.flatnonzero((liquidation-target)*side>=-1e-8) if np.isfinite(target) else []
    slip=np.flatnonzero((liquidation-stop)*side<=1e-8) if np.isfinite(stop) else []
    end_of_risk=int(goal[0])+1 if len(goal) else len(cash)
    before=cash[:end_of_risk]
    peaks=np.maximum.accumulate(np.maximum(before,0.))
    return dict(shadow_end_ns=int(stamps[-1]),shadow_censored=bool(len(lost) or t[-1]<end),
                first_target_ns=int(stamps[goal[0]]) if len(goal) else None,
                first_invalidation_ns=int(stamps[slip[0]]) if len(slip) else None,
                adverse_until_touch_or_end_usd=float(max(0.,-before.min())),
                peak_drawdown_until_touch_or_end_usd=float((peaks-before).max()),
                best_until_end_usd=float(cash.max()))


def draw(case,row,truth=None):
    revealed=truth is not None
    T=int(row.signal_ns);side=int(row.side)
    raw,t,b,a,seg=tape(str(row.day))
    if not revealed:
        limit = t.searchsorted(T, side="right")
        raw = raw[:raw.searchsorted(T, side="right")]
        t,b,a,seg = (v[:limit] for v in (t,b,a,seg))
    i=t.searchsorted(T,side="right")-1
    j=raw.searchsorted(T,side="right")-1
    if min(i,j)<0 or seg[i]<0 or T-raw[j]>15*NS:
        raise ValueError("Decision has no supported quote")
    bid,ask=b[i]/10.,a[i]/10.
    np.testing.assert_allclose([bid,ask],[row.decision_bid,row.decision_ask])
    known_stop=float(row.edge-side*row.guard_distance)
    target=float(row.poi_target)
    expected_entry=ask if side==1 else bid
    deadline=int(row.next_clock_ns)
    if np.isfinite(target) and row.poi_published_ns>T:
        raise ValueError("Unpublished destination")
    left=T-25*MIN
    qseg=seg==seg[i]
    mid=(b+a)/20.
    fig,axes=plt.subplots(2,1,figsize=(10,6),height_ratios=[1.5,1],layout="constrained")
    ax,detail=axes
    lower=t.searchsorted(left,"left")
    upper=t.searchsorted(T,"right")
    pre=mid[lower:upper][qseg[lower:upper]]
    lo,hi=min(pre.min(),float(row.edge)),max(pre.max(),float(row.edge)); margin=max(.45,(hi-lo)*.17)
    pre_bounds=(lo-margin,hi+margin)
    price_trace(ax,t[qseg],mid[qseg],left,T,"#334b5b")
    context_note = observed_context(ax,t,b,a,seg,i,T,left)
    for level,color,label in [(row.edge,"#8e691d","ночной край"),(target,"#287953","POI"),(known_stop,"#a24549","отмена")]:
        horizontal(ax,level,color,label,pre_bounds)
    ax.scatter(dt(T),mid[i],s=20,color="#213c4a",zorder=4)
    ax.set_xlim(dt(left),dt(T+NS*5));ax.set_ylim(pre_bounds)
    ax.set_title("Последние 25 минут до решения",loc="left",fontsize=11)
    ax.legend(loc="upper left",fontsize=8,ncol=3)
    ax.set_ylabel("Mid, USD/oz")
    result=None
    if revealed:
        detail_tmax=deadline
        records={}
        for arm,color,mark,label in [
                (FIXED,"#a65c22","X","фиксированный выход"),
                (STRUCTURE,"#1b745d","D","выход по POI/краю"),
                ("trail_edge_session","#755293","^","следящий выход")]:
            y=truth.loc[arm]
            rec=dict(status=str(y.status),known=bool(y.known))
            if pd.notna(y.entry_px) and np.isfinite(y.entry_px) and y.entry_ns>=T:
                open_ns=int(y.entry_ns)
                if open_ns != T+NS//10:
                    raise ValueError("Entry arrival must equal signal + 100 ms")
                ei=index_at(raw,t,seg,open_ns)
                if ei<0: raise ValueError("Recorded entry lacks quote")
                paid=(a if side==1 else b)[ei]/10.
                np.testing.assert_allclose(paid,y.entry_px)
                rec.update(entry_ns=open_ns,entry_px=round(float(paid),3),
                           deadline_ns=int(y.deadline_ns),take_px=float(y.take_px) if np.isfinite(y.take_px) else None,
                           stop_px=float(y.stop_px) if np.isfinite(y.stop_px) else None,
                           final_stop_px=float(y.final_stop_px) if np.isfinite(y.final_stop_px) else None,
                           mfe=float(y.mfe),mae=float(y.mae))
                if bool(y.known) and pd.notna(y.exit_px) and np.isfinite(y.exit_px):
                    ex=int(y.exit_ns);j=index_at(raw,t,seg,ex)
                    if ex != int(y.trigger_ns)+NS//10 or not open_ns <= y.trigger_ns <= y.deadline_ns:
                        raise ValueError("Exit arrival or trigger is inconsistent with the event clock")
                    if j<0 or seg[j]!=seg[ei]: raise ValueError("Recorded exit lacks continuous quote")
                    actual=(b if side==1 else a)[j]/10.
                    np.testing.assert_allclose([actual,side*(actual-paid)],[y.exit_px,y.pnl],atol=1e-7)
                    rec.update(exit_ns=ex,exit_px=round(float(actual),3),pnl=round(float(y.pnl),3),trigger_ns=int(y.trigger_ns))
                    if arm != "trail_edge_session" or ex <= deadline:
                        detail.scatter(dt(ex),actual,s=60,c=color,marker=mark,label=f"{label} {y.pnl:+.2f}",zorder=4)
                        detail_tmax=max(detail_tmax,ex)
            records[arm]=rec
        if "entry_px" in records[STRUCTURE]:
            np.testing.assert_allclose(records[FIXED]["entry_px"], records[STRUCTURE]["entry_px"])
        shadow_entry=records[FIXED].get("entry_ns")
        if shadow_entry is not None:
            audit=shadow(t,b,a,seg,shadow_entry,records[FIXED]["entry_px"],side,target,known_stop,deadline)
        else:
            audit={}
        detail_tmax=max(T+NS,detail_tmax)
        mark=(b if side==1 else a)/10.
        price_trace(detail,t[qseg],mark[qseg],T,detail_tmax,"#314956")
        visible=mark[qseg & (t>=T) & (t<=detail_tmax)]
        lo,hi=min(visible.min(initial=expected_entry),row.edge),max(visible.max(initial=expected_entry),row.edge)
        margin=max(.5,(hi-lo)*.10)
        detail_bounds=(lo-margin,hi+margin)
        for level,color,label in [(row.edge,"#8e691d","ночной край"),(target,"#287953","POI"),(known_stop,"#a24549","отмена")]:
            horizontal(detail,level,color,label,detail_bounds)
        detail.set_ylim(detail_bounds)
        detail.set_xlim(dt(T),dt(detail_tmax));detail.set_title("Продолжение до рыночного ориентира",loc="left",fontsize=11)
        detail.legend(loc="best",fontsize=7,ncol=3)
        detail.set_ylabel("Bid" if side==1 else "Ask")
        result=dict(case_id=case["case_id"],candidate_id=case["candidate_id"],arms=records,**audit)
    else:
        last=T-120*NS
        price_trace(detail,t[qseg],b[qseg]/10.,last,T,"#26766c")
        price_trace(detail,t[qseg],a[qseg]/10.,last,T,"#ab5146")
        detail.set_title("Последние две минуты: bid и ask",loc="left",fontsize=11)
        detail.axhline(row.edge,lw=.9,ls="--",color="#8e691d")
        detail.set_xlim(dt(last),dt(T+NS))
        detail.set_ylabel("BBO, USD/oz")
    for panel in axes:
        panel.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S",tz=timezone.utc))
        panel.grid(axis="y",alpha=.15);panel.spines[["top","right"]].set_visible(False)
    name="LONG" if side==1 else "SHORT"
    goal=f"{target:.2f}" if np.isfinite(target) else "отсутствует"
    fig.suptitle(f"{case['case_id']}  ·  {row.symbol}  ·  {dt(T):%d.%m.%Y %H:%M:%S} UTC  ·  {name}",fontsize=14)
    fig.supxlabel(f"Решение {bid:.2f} / {ask:.2f}   ·   край {row.edge:.2f}   ·   POI {goal}   ·   отмена {known_stop:.2f}\n"
                  f"Попытка {row.attempt}   ·   риск до отмены {side*(expected_entry-known_stop):.2f} USD/oz   ·   {row.next_clock} в {dt(deadline):%H:%M} UTC\n"
                  +context_note,fontsize=9)
    folder=OUT/("outcome" if revealed else "prefix");folder.mkdir(parents=True,exist_ok=True)
    fig.savefig(folder/(case["case_id"]+".png"),dpi=125);plt.close(fig)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["prefix","outcome","weeks","extra-prefix","extra-outcome"])
    args=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.phase.startswith("extra-"):
        extra_case(args.phase)
        return
    if args.phase=="weeks":
        if not (OUT/"blind_review.json").exists():
            raise ValueError("Complete prefix reading first")
        full_weeks(candidates())
        return
    reveal=args.phase=="outcome"
    if reveal:
        if not (OUT/"blind_review.json").exists(): raise ValueError("Seal blind review before reveal")
    elif not (OUT/"prefix_cases.json").exists():
        select()
    x=candidates();x.index=x.index.astype(str)
    cases=json.loads((OUT/"prefix_cases.json").read_text(encoding="utf8"))["cases"]
    if reveal:
        y=pd.read_parquet(DATA/"outcomes.parquet");y["candidate_id"]=y.candidate_id.astype(str)
    rows=[]
    for case in cases:
        key=case["candidate_id"]
        truth=y[y.candidate_id==key].set_index("arm") if reveal else None
        rows.append(draw(case,x.loc[key],truth))
    if reveal:
        save_json(OUT/"case_paths.json",rows)
        week_audit(cases,x,y)


def week_audit(cases,x,y,selected=None,filename="weeks.csv"):
    """Descriptive distribution for every accepted attempt in the four sampled weeks."""
    if selected is None:
        selected=json.loads((OUT/"selection_reveal.json").read_text(encoding="utf8"))
    recs=[]
    for case in cases:
        tag=selected[case["case_id"]]
        if not tag.startswith("random week "):
            continue
        start=pd.Timestamp(tag.split()[-1])
        g=x[x.day.astype(str).between(str(start.date()),str((start+pd.Timedelta(days=6)).date()))]
        yy=y[y.candidate_id.isin(g.index)]
        pair=yy[yy.known].pivot(index="candidate_id",columns="arm",values="pnl").reindex(columns=[FIXED,STRUCTURE]).dropna()
        struct=yy[yy.arm.eq(STRUCTURE)]
        def median(c):
            observed=g[c].dropna()
            return round(float(observed.median()),3) if len(observed) else np.nan
        recs.append(dict(week=str(start.date()),case_id=case["case_id"],attempts=len(g),days=g.day.nunique(),
                         long=int((g.side==1).sum()),short=int((g.side==-1).sum()),
                         poi_available=int(g.poi_target.notna().sum()),poi_distance_median=median("poi_distance"),
                         night_range_median=median("night_width"),dwell_seconds_median=median("dwell5"),
                         spread_churn_per_s_median=median("churn5"),range5_median=median("range5"),
                         renko_bodies_median=median("renko2_bodies"),paired=len(pair),
                         structural_take=int(struct.status.eq("TAKE").sum()),structural_stop=int(struct.status.eq("STOP").sum()),
                         structural_time=int(struct.status.eq("TIME").sum()),
                         fixed_paired_usd=round(float(pair[FIXED].sum(min_count=1)),3),
                         structural_paired_usd=round(float(pair[STRUCTURE].sum(min_count=1)),3)))
    pd.DataFrame(recs).sort_values("week").to_csv(OUT/filename,index=False)


def choose_complete():
    c=pd.read_csv(DATA/"coverage.csv").query("split=='test'").copy()
    day=pd.to_datetime(c.day)
    c["week"]=(day-pd.to_timedelta(day.dt.dayofweek,unit="D")).dt.strftime("%Y-%m-%d")
    complete=sorted(w for w,g in c.groupby("week") if len(g)==5 and (g.candidates>0).all() and
                    g[["reference_complete","day_complete","selection_known"]].all().all())
    selected=pd.read_csv(OUT/"weeks.csv").week.tolist()
    retained=[w for w in selected if w in complete]
    rng=np.random.default_rng(20261129)
    extra=sorted(map(str,rng.choice(sorted(set(complete)-set(retained)),size=4-len(retained),replace=False)))
    return c,selected,retained,extra,rng


def extra_case(phase):
    _,_,_,extra,rng=choose_complete()
    if len(extra)!=1:raise ValueError("One additional complete week expected")
    x=candidates()
    start=pd.Timestamp(extra[0])
    g=x[x.day.astype(str).between(str(start.date()),str((start+pd.Timedelta(days=6)).date()))].sort_values("signal_ns")
    key=str(g.index[rng.integers(len(g))])
    case=dict(case_id="c08",candidate_id=key)
    if phase=="extra-prefix":
        save_json(OUT/"extra_cases.json",dict(cases=[case],week=extra[0],seed=20261129))
        draw(case,x.loc[key])
    else:
        if not (OUT/"extra_blind.json").exists():raise ValueError("Seal the extra case before reveal")
        y=pd.read_parquet(DATA/"outcomes.parquet")
        row=draw(case,x.loc[key],y[y.candidate_id==key].set_index("arm"))
        save_json(OUT/"extra_path.json",row)
        week_audit([case],x,y,{"c08":f"random week {extra[0]}"},"extra_week.csv")


def full_weeks(x):
    """Daily high/low paths in four full weeks. Replace truncated weeks using coverage alone."""
    c,selected,retained,extra,_=choose_complete()
    weeks=sorted(retained+list(extra))
    save_json(OUT/"full_weeks.json",dict(weeks=weeks,replacements=list(extra),dropped=sorted(set(selected)-set(retained))))
    fig,axes=plt.subplots(2,2,figsize=(12.5,7.6),layout="constrained")
    for ax,week in zip(axes.flat,weeks):
        group=c[c.week.eq(week)]
        for pos,day in enumerate(group.day):
            raw,t,b,a,seg=tape(day)
            start=pd.Timestamp(day+" 08:00",tz="Europe/London").value
            end=pd.Timestamp(day+" 16:00",tz="America/New_York").value
            i=index_at(raw,t,seg,start)
            grid=np.arange(start,end+1,30*NS,dtype=np.int64)
            ix=t.searchsorted(grid,side="right")-1
            if (seg[ix]!=seg[i]).any():raise ValueError("Selected full session crosses a discontinuity")
            mid=(b+a)/20.
            x_axis=(grid-start)/MIN/60.
            line=ax.plot(x_axis,mid[ix]-mid[i],lw=.95,label=day[5:],alpha=.85)[0]
            slots=x[x.day.eq(day)]
            for side,marker in [(1,"^"),(-1,"v")]:
                g=slots[slots.side.eq(side)]
                ax.scatter((g.signal_ns-start)/MIN/60.,(g.decision_bid+g.decision_ask)/2.-mid[i],
                           marker=marker,color=line.get_color(),s=25,zorder=3,edgecolors="white",linewidths=.3)
        ax.axhline(0,color="#999",lw=.7)
        ax.set_title(f"Неделя с {week}",loc="left")
        ax.set_xlabel("Часы от открытия Лондона");ax.set_ylabel("От открытия, USD/oz")
        ax.grid(axis="y",alpha=.15);ax.legend(fontsize=7,ncol=5,loc="best")
    fig.suptitle("GC от Лондона до закрытия в Нью-Йорке\nКаждая линия — торговый день, ▲ и ▼ — подтверждённые выходы за ночной край",fontsize=13)
    fig.savefig(OUT/"full_weeks.png",dpi=125);plt.close(fig)


if __name__=="__main__":
    main()
