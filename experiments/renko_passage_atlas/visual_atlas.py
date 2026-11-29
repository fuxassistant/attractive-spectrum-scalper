"""Build paired, independently readable GC reversal maps and two-sided executable paths."""
from pathlib import Path
import hashlib
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research_results/gc_renko100_20261123/data"))
import build as archive

DATA = ROOT / "research_results/renko_passage_atlas"
OUT = DATA / "visual"
RESEARCH = ROOT / "research_results"
NS = 10**9
COLORS = {1: "#9b693b", 2: "#187e7c", 5: "#7362a4", 10: "#276293"}
LONG, SHORT = "#147958", "#b8513c"


def utc(ns):
    return pd.Timestamp(int(ns), unit="ns", tz="UTC")


def integer_ns(value):
    return int(value) if pd.notna(value) else -1


def fmt_seconds(seconds):
    if seconds < 1:
        return f"{seconds:.3f} с"
    return f"{seconds:.1f} с" if seconds < 60 else f"{int(seconds//60)} мин {seconds%60:.0f} с"


def select_cases(rows):
    frame = rows[rows.entry_bid.notna() & rows.entry_ask.notna() &
                 ((rows.signal_ns - rows.segment_start) >= 5*60*NS)].copy()
    frame = frame.sort_values(["signal_ns", "origin_id"], kind="stable")
    frame["paired"] = frame.long_cash - frame.short_cash
    selections, missing = {}, []
    days = set()

    def choose(label, candidates):
        available = candidates[~candidates.date.isin(days)]
        if available.empty:
            missing.append(label)
            return
        row = available.iloc[0]
        selections[row.origin_id] = label
        days.add(row.date)

    # Cases illustrate specific contrasts. Each selection comes from a different session.
    choose("лучший LONG против SHORT по плану", frame.sort_values("paired", ascending=False, kind="stable").dropna(subset=["paired"]))
    choose("лучший SHORT против LONG по плану", frame.sort_values("paired", kind="stable").dropna(subset=["paired"]))
    l, s = frame.long_state8_30, frame.short_state8_30
    choose("обе цели, первым LONG", frame[l.eq("HIT") & s.eq("HIT") & frame.race8_30.eq("LONG")])
    choose("обе цели, первым SHORT", frame[l.eq("HIT") & s.eq("HIT") & frame.race8_30.eq("SHORT")])
    choose("цели не достигнуты", frame[l.eq("MISS") & s.eq("MISS")])
    choose("неполное наблюдение", frame[(l.eq("UNKNOWN") | s.eq("UNKNOWN")) & (frame.support_end_ns-frame.entry_ns > 5*NS)])
    known = frame.dropna(subset=["paired"])
    choose("около медианы разницы выплат", known.iloc[(known.paired-known.paired.median()).abs().argsort(kind="stable")])
    choose("цель против направления механики", frame[((frame.side.eq(1) & frame.race8_30.eq("SHORT")) |
                                                       (frame.side.eq(-1) & frame.race8_30.eq("LONG"))) &
                                                      (l.eq("MISS") | s.eq("MISS"))])
    order = sorted(selections, key=lambda i: hashlib.sha256(f"atlas entry {i}".encode()).digest())
    return frame.set_index("origin_id").loc[order].assign(selection=[selections[i] for i in order]), missing


def book(row, catalog):
    lo, hi = archive.session_hours.session_bounds_ns(row.date)
    path = Path(catalog[row.utc_date][0]["market"]) / "quotes.parquet"
    tab = pq.read_table(path, columns=archive.QCOL, filters=[("available_ns", ">=", lo), ("available_ns", "<", hi)])
    raw = {k:tab[k].to_numpy() for k in tab.column_names}
    keep = np.r_[np.diff(raw["available_ns"]) != 0, True]
    raw = {k:v[keep] for k,v in raw.items()}
    a,b = next((a,b) for a,b in archive.runs(raw) if raw["available_ns"][a] == row.segment_start)
    return tuple(raw[k][a:b] for k in ("available_ns", "bid_nano", "ask_nano"))


def window(t, values, begin, end):
    left = t.searchsorted(begin, "right") - 1
    right = t.searchsorted(end, "right")
    assert left >= 0 and begin <= end <= t[-1]
    return np.r_[begin, t[left+1:right], end], np.r_[values[left:right], values[right-1]]


def sample_extrema(times, prices, max_points=4000):
    if len(times) <= max_points:
        return np.arange(len(times))
    # Keep actual high/low and both endpoints per slice strictly for plotting.
    bounds = np.linspace(0, len(times), max_points//4 + 1, dtype=int)
    ids = []
    for a,b in zip(bounds[:-1],bounds[1:]):
        y = prices[a:b]
        ids.extend((a,a+y.argmin(),a+y.argmax(),b-1))
    return np.unique(ids)


def style(ax):
    ax.spines[["right","top"]].set_visible(False)
    ax.grid(axis="y", color="#d9ddde", linewidth=.7, alpha=.83)
    ax.set_axisbelow(True)


def chart_prefix(key, row, q, history):
    t,bid,ask = q
    signal = int(row.signal_ns)
    begin = max(int(t[0]), signal-30*60*NS)
    tx, bp = window(t,bid,begin,signal)
    _, ap = window(t,ask,begin,signal)
    b, a = bp[-1]/NS, ap[-1]/NS
    # Separate fixed accessible levels from historical event values throughout the window.
    eligible_dates = [str(row.date), str((pd.Timestamp(row.date)-pd.offsets.BDay(1)).date())]
    mapped = history[history.date.isin(eligible_dates) & history.symbol.eq(row.symbol) &
                     history.available_ns.le(signal)]
    day_events = mapped[(mapped.date==str(row.date)) &
                       mapped.segment_start.eq(row.segment_start)]
    inside = day_events[day_events.available_ns.ge(begin)]
    fig=plt.figure(figsize=(9.3,5.8),layout="constrained")
    grid=fig.add_gridspec(2,2,height_ratios=[3.3,1.5],width_ratios=[4.1,1.3])
    ax=fig.add_subplot(grid[0,0])
    places=fig.add_subplot(grid[0,1],sharey=ax)
    lane=fig.add_subplot(grid[1,0],sharex=ax)
    detail=fig.add_subplot(grid[1,1])
    detail.axis("off")
    x = (tx-signal)/NS/60
    for prices, color, lab in [(bp,"#203748","bid"),(ap,"#78a7b7","ask")]:
        ii=sample_extrema(tx,prices)
        ax.step(x[ii],prices[ii]/NS,where="post",lw=.9,color=color,label=lab)
    for sign in [1,-1]:
        subset = inside[inside.direction.eq(sign)]
        for scale, group in subset.groupby("scale"):
            ax.scatter((group.available_ns-signal)/NS/60,group.level,s=21 if scale<5 else 33,
                       facecolor=COLORS[int(scale)],edgecolor="white",linewidth=.3,
                       marker="^" if sign>0 else "v",zorder=4)
    for side in ["up","down"]:
        level = getattr(row,"poi_"+side+"_level")
        if not np.isfinite(level):
            continue
        ax.scatter([0],[level],marker="_",color="#18242a",s=150,zorder=5)
        # Short right-hand projection starts at the signal; no historical look-ahead line.
        ax.plot([0,1.4],[level,level],color="#5b6770",lw=1,ls="--")
    ax.set_title(f"{key}   ·   {row.symbol}   ·   {utc(signal):%d.%m.%Y  %H:%M:%S} UTC",
                 loc="left",fontweight="bold",fontsize=13)
    ax.set_ylabel("Цена GC, USD/oz")
    ax.legend(loc="upper left",fontsize=8,ncol=2,framealpha=.87)
    scales=sorted(COLORS)
    lo,hi=ax.get_ylim()
    profile=(mapped[mapped.level.between(lo,hi)].groupby(["scale","level"]).size().rename("visits").reset_index())
    for col,scale in enumerate(scales):
        points=profile[profile.scale.eq(scale)]
        places.scatter(np.full(len(points),col),points.level,s=8+12*np.log1p(points.visits),
                       color=COLORS[scale],alpha=.75,edgecolor="none")
    places.axhline((b+a)/2,color="#203748",lw=.7,ls=":")
    places.set_ylim(lo,hi)
    places.set_xticks(range(len(scales)),scales)
    places.tick_params(axis="y",labelleft=False)
    places.set_xlim(-.6,len(scales)-.4)
    places.set_title("POI на сигнале",fontsize=11)
    places.set_xlabel("Шаг Renko, $",fontsize=9)
    style(places)
    for lane_id, scale in enumerate(scales):
        group=inside[inside.scale.eq(scale)]
        lane.hlines(lane_id,x[0],0,color="#e1e4e4",lw=.8)
        for dr,marker in [(1,"^"),(-1,"v")]:
            sub=group[group.direction.eq(dr)]
            lane.scatter((sub.available_ns-signal)/NS/60,np.full(len(sub),lane_id),s=24,
                         marker=marker,color=COLORS[scale],linewidths=0)
    lane.set_yticks(range(len(scales)),[f"Re {s}" for s in scales])
    lane.set_ylim(-.65,len(scales)-.35)
    lane.set_xlabel("Минуты до сигнала · ▲ подтверждённый поворот вверх, ▼ вниз")
    lane.set_xlim(x[0],1.45)
    ax.set_xlim(x[0],1.45)
    recent=day_events[day_events.scale.eq(row.scale)].sort_values("available_ns").tail(1)
    if not recent.empty:
        event=recent.iloc[0]
        detail.text(0,.99,f"Последний поворот · Re {int(row.scale)}",va="top",fontsize=8.5,fontweight="bold")
        detail.text(0,.80,f"Прежний ход {event.prior_net:.1f} $\n{int(event.prior_bricks)} кирп. / {fmt_seconds(event.prior_seconds)}\n"
                    f"До последней печати {event.net_before_last_print:.1f} $\n"
                    f"Подтверждение {event.confirm_net:.1f} $\n{int(event.confirm_batch)} кирп. / {fmt_seconds(event.confirm_seconds)}",
                    va="top",fontsize=8.4,linespacing=1.35)
    for axis in (ax,lane):
        style(axis);axis.axvline(0,color="#5a656b",lw=1,ls=":")
    fig.savefig(OUT/"prefix"/f"{key}.png",dpi=145)
    plt.close(fig)
    return float(b),float(a),day_events


def chart_outcome(key,row,q):
    t,bid,ask=q
    entry=int(row.entry_ns)
    end=min(entry+1800*NS,int(row.support_end_ns),int(t[-1]))
    tx,bp=window(t,bid,entry,end)
    _,ap=window(t,ask,entry,end)
    long=(bp-int(ap[0]))/NS
    short=(int(bp[0])-ap)/NS
    np.testing.assert_allclose([bp[0]/NS,ap[0]/NS],[row.entry_bid,row.entry_ask],rtol=0,atol=1e-8)
    fig,ax=plt.subplots(figsize=(8.7,4.5),layout="constrained")
    for side,values,color in [("long",long,LONG),("short",short,SHORT)]:
        ix=sample_extrema(tx,values)
        ax.step((tx[ix]-entry)/NS/60,values[ix],where="post",lw=1.2,color=color,label=side.upper())
        for target in (4,8,12):
            hit=integer_ns(getattr(row,f"{side}_hit{target}_ns"))
            actual=np.flatnonzero(values>=target)
            if len(actual):
                assert tx[actual[0]]==hit,(key,side,target,hit,tx[actual[0]])
                j=actual[0]
                ax.scatter((hit-entry)/NS/60,values[j],color=color,edgecolor="white",s=58 if target==8 else 24,
                           zorder=4,marker="o",linewidth=.7)
            else:
                assert hit < 0
        close=integer_ns(getattr(row,side+"_exit_ns"))
        if close>=0:
            cash=getattr(row,side+"_cash")
            k=t.searchsorted(close,"right")-1
            val=(bid[k]-ap[0])/NS if side=="long" else (bp[0]-ask[k])/NS
            np.testing.assert_allclose(cash,val,atol=1e-8,rtol=0)
            ax.scatter((close-entry)/NS/60,cash,color=color,s=64,marker="x",lw=1.6,zorder=5)
    for target in (4,8,12):
        ax.axhline(target,lw=1 if target==8 else .6,color="#748289",ls="--")
        ax.text(30.05,target,f"+{target}",fontsize=8,ha="left",va="center")
    ax.axhline(0,color="#333",lw=.7)
    if end<entry+1800*NS:
        ax.axvspan((end-entry)/NS/60,30,facecolor="#eceeeb",hatch="//",edgecolor="#c5ccca",alpha=.72)
    ax.set_xlim(0,31)
    ax.set_title(f"{key}   ·   Исполнимая переоценка после входа",loc="left",fontweight="bold",fontsize=13)
    ax.set_xlabel("Минуты от исполнения · точки — первые достижения, × — фактический выход плана")
    ax.set_ylabel("Результат, USD/oz")
    ax.legend(ncol=2,loc="best",fontsize=9)
    style(ax)
    fig.savefig(OUT/"outcome"/f"{key}.png",dpi=145)
    plt.close(fig)


def overview(d):
    rows=[]
    for level in [4,8,12]:
        for horizon in [5,15,30]:
            race=d[f"race{level}_{horizon}"]
            l,s=(d[f"{side}_state{level}_{horizon}"] for side in ("long","short"))
            counts=[int(race.eq(v).sum()) for v in ["LONG","SHORT","TIE","NONE","UNKNOWN"]]
            assert sum(counts)==len(d)
            rows.append(dict(level=level,horizon=horizon,n=len(d),**dict(zip(["long","short","tie","none","unknown"],counts)),
                             both=int((l.eq("HIT") & s.eq("HIT")).sum())))
    tab=pd.DataFrame(rows)
    tab.to_csv(OUT/"overview.csv",index=False)
    fig,axes=plt.subplots(1,3,figsize=(10.6,3.6),sharex=True,sharey=True,layout="constrained")
    for ax,(level,g) in zip(axes,tab.groupby("level")):
        y=np.zeros(len(g))
        for cat,label,color in [("long","LONG первым",LONG),("short","SHORT первым",SHORT),
                                ("tie","Совпадение","#a575a7"),("none","Нет цели","#d0d7db"),
                                ("unknown","Неизвестно","#6f7980")]:
            frac=100*g[cat].to_numpy()/g.n.to_numpy()
            if frac.max()==0:continue
            ax.bar(range(3),frac,bottom=y,color=color,width=.67,label=label)
            y+=frac
        ax.set_title(f"Цель +{level} USD/oz",loc="left")
        ax.set_xticks(range(3),["5 мин","15 мин","30 мин"])
        style(ax)
    axes[0].set_ylabel("Доля механических открытий, %")
    axes[0].set_ylim(0,100)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=4,frameon=False,fontsize=9)
    fig.savefig(OUT/"overview.png",dpi=150)
    plt.close(fig)
    return tab


def main():
    for sub in ("prefix","outcome"):
        (OUT/sub).mkdir(parents=True,exist_ok=True)
    raw=pd.read_parquet(RESEARCH/"gc_session_trend_20261124/data/opportunities.parquet")
    origin=raw[raw.fixed_slot].copy()
    allowed=pd.read_parquet(RESEARCH/"gc_weekly_sequence_20261124/evaluation/ledger.parquet",columns=["origin_id"])
    paths=pd.read_parquet(DATA/"paths.parquet")
    d=origin.merge(paths.drop(columns=[c for c in origin if c in paths and c!="origin_id"]),on="origin_id",validate="one_to_one")
    d=d.merge(allowed,on="origin_id",validate="one_to_one")
    assert len(d)==44200
    tab=overview(d)
    features=pd.read_parquet(DATA/"map_features.parquet")
    cols=[c for c in features if c not in d or c=="origin_id"]
    d=d.merge(features[cols],on="origin_id",validate="one_to_one")
    events=pd.read_parquet(DATA/"map_events.parquet")
    events["date"]=events.date.astype(str)
    cases,absent=select_cases(d)
    catalog=archive.replay.source_catalog()
    sealed,reveal=[],[]
    for i,row in enumerate(cases.itertuples(),1):
        key=f"c{i:02d}"
        q=book(row,catalog)
        b,a,day=chart_prefix(key,row,q,events)
        chart_outcome(key,row,q)
        levels=[]
        for side in ["down","up"]:
            level=getattr(row,f"poi_{side}_level")
            levels.append(None if not np.isfinite(level) else dict(price=float(level),
                          scales=int(getattr(row,f"poi_{side}_scales")),age_s=float(getattr(row,f"poi_{side}_age_s"))))
        last=day[day.scale.eq(row.scale)].sort_values("available_ns").tail(1)
        geom=None if last.empty else {k:float(last.iloc[0][k]) for k in
                    ("prior_net","prior_bricks","prior_seconds","net_before_last_print","last_print_net",
                     "last_print_seconds","confirm_net","confirm_seconds","confirm_batch","direction")}
        if geom:
            assert last.pivot_ns.iat[0] < last.available_ns.iat[0] <= row.signal_ns
            np.testing.assert_allclose(geom["prior_net"],geom["net_before_last_print"]+geom["last_print_net"],atol=1e-8)
        sealed.append(dict(case_id=key,decision_kind="ENTRY",side="LONG" if row.side==1 else "SHORT",symbol=row.symbol,
                    decision_second=int(row.signal_ns//NS%86400),decision_utc=utc(row.signal_ns).isoformat(),
                    scale=float(row.scale),family=row.family,seen_bid=b,seen_ask=a,
                    support="Нативный непрерывный сегмент, окно оканчивается на сигнале. Цены в USD/oz.",
                    nearest_below=levels[0],nearest_above=levels[1],prior_reversal=geom,
                    risk="Одна единица. Для сделки план TP +8, SL −4, таймер 15 мин. Обе задержки 100 мс; bid/ask, дополнительная комиссия 0. Фактическая цена входа ещё неизвестна.",
                    plot=f"prefix/{key}.png"))
        info=dict(case_id=key, selection=row.selection, origin_id=int(row.Index),entry_ns=int(row.entry_ns),
                  entry_utc=utc(row.entry_ns).isoformat(),entry_bid=float(row.entry_bid),entry_ask=float(row.entry_ask),
                  race8_30=row.race8_30, support_end_ns=int(row.support_end_ns),outcome=f"outcome/{key}.png")
        for side in ["long","short"]:
            for target in [4,8,12]:
                info[f"{side}_hit{target}_ns"]=integer_ns(getattr(row,f"{side}_hit{target}_ns"))
                info[f"{side}_state{target}_30"]=getattr(row,f"{side}_state{target}_30")
            for field in ["mae8","cash","exit_ns"]:
                value=getattr(row,f"{side}_{field}")
                info[f"{side}_{field}"]=None if pd.isna(value) else (int(value) if field=="exit_ns" else float(value))
        reveal.append(info)
    (OUT/"prefix_cases.json").write_text(json.dumps(dict(cases=sealed),ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    (OUT/"reveal.json").write_text(json.dumps(dict(cases=reveal,absent=absent),ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    write_html(sealed,reveal,tab)
    artifacts=[OUT/"index.html",OUT/"overview.png",OUT/"overview.csv",OUT/"prefix_cases.json",OUT/"reveal.json",
               *sorted((OUT/"prefix").glob("c*.png")),*sorted((OUT/"outcome").glob("c*.png"))]
    hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in artifacts}
    receipt=dict(cases=len(cases),oot_offers=len(d),distinct_case_dates=int(cases.date.nunique()),
                 target_time_checks_each=6,exec_side_cash_checks=True,
                 source_files={n:hashlib.sha256((DATA/n).read_bytes()).hexdigest()
                               for n in ["paths.parquet","map_events.parquet","map_features.parquet"]},
                 sha256=hashes)
    (OUT/"verification.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")
    print("Rendered",len(cases),"independent paired maps on",len(d),"OOT openings")


def write_html(blind, reveal, summary):
    template=Path(__file__).with_name("visual_template.html").read_text(encoding="utf-8")
    clocks={}
    clocks_file=DATA/"clock/arrival.parquet"
    if clocks_file.exists():
        records=pd.read_parquet(clocks_file).set_index("origin_id",verify_integrity=True)
        for row in reveal:
            item=records.loc[row["origin_id"]]
            values={}
            for scale in COLORS:
                for side in ("long","short"):
                    fields=[item[f"{side}8_s{scale}_{k}"] for k in ("packets","bodies","reversals")]
                    values[f"{side}{scale}"]=None if pd.isna(fields[0]) else list(map(int,fields))
            clocks[row["case_id"]]=values
    cases=json.dumps(dict(blind=blind,reveal=reveal,summary=summary.to_dict("records"),clocks=clocks),ensure_ascii=False,allow_nan=False)
    (OUT/"index.html").write_text(template.replace("/*CASE_DATA*/",cases.replace("</","<\\/")),encoding="utf-8")


if __name__=="__main__":
    if sys.argv[1:] == ["--refresh-html"]:
        read=lambda name:json.loads((OUT/name).read_text(encoding="utf-8"))
        write_html(read("prefix_cases.json")["cases"],read("reveal.json")["cases"],pd.read_csv(OUT/"overview.csv"))
        receipt=read("verification.json")
        receipt["sha256"]["index.html"]=hashlib.sha256((OUT/"index.html").read_bytes()).hexdigest()
        (OUT/"verification.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")
    else:
        main()
