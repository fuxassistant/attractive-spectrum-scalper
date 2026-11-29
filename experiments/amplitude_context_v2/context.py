"""As-of weekday context and multiscale quote-activity-weighted price and dispersion."""
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.amplitude_player_v1 import events
from experiments.amplitude_player_v1 import learner as v1

OUT = Path("research_results/amplitude_context_v2")
WINDOWS = (3, 15, 60)


def features(bars, ev):
    b = bars.reset_index(drop=True)
    m = b.minute.to_numpy()
    d = ev.decision_minute.to_numpy()
    i = m.searchsorted(d) - 1
    assert (i >= 0).all() and np.array_equal(m[i], d - 1)
    assert np.array_equal(b.close.to_numpy()[i], ev.signal_close.to_numpy())
    day = m // 1440
    g = b.groupby(day, sort=True)
    totals = g.agg(o=("open","first"), h=("high","max"), l=("low","min"),
                   c=("close","last"), n=("minute","size"))
    # Previous observed weekday, even when a short Sunday record exists.
    weekdays = totals.index[(totals.index + 3) % 7 < 5].to_numpy()
    prev = weekdays.searchsorted(day[i]) - 1
    assert (prev >= 0).all()
    yesterday = weekdays[prev]
    past = totals.loc[yesterday]
    first = m.searchsorted(day[i]*1440)
    close = b.close.to_numpy()[i]
    width = ev.width.to_numpy()
    side = ev.side.to_numpy()
    result = {"event_id": ev.event_id.to_numpy()}
    marks = dict(today_open=b.open.to_numpy()[first], today_high=g.high.cummax().to_numpy()[i],
                 today_low=g.low.cummin().to_numpy()[i], prev_open=past.o,
                 prev_high=past.h, prev_low=past.l, prev_close=past.c)
    for name, value in marks.items():
        result[name] = side*(close-np.asarray(value))/width
    result.update(prev_days_ago=day[i]-yesterday, prev_minutes=past.n.to_numpy(),
                  today_minutes=i-first+1)
    ticks = b.tick_volume.to_numpy(dtype=float)
    price = (b.high+b.low+b.close).to_numpy()/3
    # Center the price before summation to improve the variance's numerical accuracy.
    origin = b.open.iloc[0]
    z = price-origin
    prefixes = [np.r_[0.,np.cumsum(a)] for a in (ticks,ticks*z,ticks*z*z)]
    bounds = {"today":(first,i+1),
              "prev":(m.searchsorted(yesterday*1440),m.searchsorted((yesterday+1)*1440))}
    for w in WINDOWS:
        bounds[str(w)] = (np.maximum(first,m.searchsorted(d-w)),i+1)
    for label,(start,end) in bounds.items():
        mass, one, two = (p[end]-p[start] for p in prefixes)
        mean = np.divide(one,mass,out=np.zeros_like(one),where=mass>0)
        variance = np.divide(two,mass,out=np.zeros_like(two),where=mass>0)-mean**2
        result["vw_gap_"+label] = np.where(mass>0,side*(close-origin-mean)/width,0.)
        result["vw_std_"+label] = np.where(mass>0,np.sqrt(variance.clip(0))/width,0.)
        result["vw_ticks_per_bar_"+label] = mass/(end-start)
        if label.isdigit():
            result["vw_coverage_"+label] = (end-start)/int(label)
    return pd.DataFrame(result)


def prepare():
    tail = pd.read_parquet(v1.EVENT_ROOT/"2012/bars.parquet").tail(12000)
    for y in range(2013,2027):
        folder = (v1.EVENT_ROOT if y<2026 else v1.ROOT/"events_test_v1")/str(y)
        if y<2026:
            b = pd.read_parquet(folder/"bars.parquet")
        else:
            _, raw, _ = next(events.source_years(events.SOURCE,"xauusd_m1_full.csv",y,y))
            b = events.as_bars(raw)
        bars = pd.concat([tail,b],ignore_index=True)
        ev = pd.read_parquet(folder/"events.parquet")
        out = features(bars,ev)
        # Independent recomputation after removing every bar at and after decision.
        for j in [0,len(ev)//2,len(ev)-1]:
            row = ev.iloc[[j]]
            prefix = features(bars[bars.minute<row.decision_minute.iloc[0]],row)
            np.testing.assert_allclose(out.iloc[j],prefix.iloc[0],rtol=1e-7,atol=1e-7)
        out.to_parquet(OUT/f"context_{y}.parquet",index=False)
        tail = b.tail(12000)
