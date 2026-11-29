"""Decision-time state for the XAUUSD range game. Bar m is visible at clock m+1."""
from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit

from experiments.amplitude_player_v1 import events, learner

FEATURE_GROUPS = {
    "base": ["width48","position48","center_drift8","width_change8","body_w","step_w",
             "range_w","touch_side","alternations48","center_cross48","outside12",
             "path_eff12","hour_sin","hour_cos","slot_fraction","today_open_gap","today_location",
             "prev_close_gap","prev_location","prev_days_ago"],
    "multi": [f"{name}{w}" for w in (12,96) for name in
              ("width_ratio","location","center_offset","center_shift","ready")],
    "vwap": [f"{name}{w}" for w in (3,15,60) for name in
             ("vwap_gap","vwap_slope","dispersion","vwap_ready")] +
            ["cross_vwap15_count12","ticks_ratio","vwap_day_gap","vwap_prev_gap"]
}
FEATURES = sum(FEATURE_GROUPS.values(), [])


@njit(cache=True)
def _transitions(touch, valid, minute):
    result = np.zeros(len(touch))
    previous = 0
    for i in range(len(touch)):
        if not valid[i] or (i and minute[i] != minute[i-1]+1):
            previous = 0
        if valid[i] and touch[i]:
            result[i] = int(previous == -touch[i])
            previous = touch[i]
    return result


def snapshot(b):
    """All output rows correspond to the most recently completed bar, never its successor."""
    b = b.reset_index(drop=True)
    m = b.minute
    close = b.close
    clock = m + 1
    columns = {}
    def contiguous(n):
        return m.sub(m.shift(n-1)).eq(n-1)

    # At decision t these walls are based on [t-w-1,t-2]. Test them with close[t-1].
    def walls(w):
        win = close.shift(1).rolling(w)
        return win.quantile(.10), win.quantile(.90)
    lo, hi = walls(48)
    width = hi-lo
    denom = width.clip(lower=.20)
    mid = (lo+hi)*.5
    valid = contiguous(49)&width.ge(.20)
    pos = (close-lo)/denom
    side = np.select([pos.between(-.15,.15),pos.between(.85,1.15)],[1,-1],default=0)
    side = np.where(valid,side,0).astype(np.int8)
    alternations = _transitions(side,valid.to_numpy(),m.to_numpy())
    center_cross = ((close>=mid)!=(close>=mid).shift(1)) & valid & valid.shift(1,fill_value=False)
    columns.update(width48=width,position48=pos,center_drift8=((mid-mid.shift(8))/denom).where(contiguous(57)),
                   width_change8=((width-width.shift(8))/denom).where(contiguous(57)),body_w=(close-b.open)/denom,
                   step_w=close.diff()/denom,range_w=(b.high-b.low)/denom,touch_side=side,
                   alternations48=pd.Series(alternations).rolling(48).sum(),
                   center_cross48=center_cross.rolling(48).sum(),
                   outside12=((~pos.between(0,1))&valid).rolling(12).mean(),
                   path_eff12=(close-close.shift(12)).abs()/close.diff().abs().rolling(12).sum().clip(lower=.01),
                   hour_sin=np.sin(clock%1440*(2*np.pi/1440)),hour_cos=np.cos(clock%1440*(2*np.pi/1440)),
                   slot_fraction=((clock%1440-15)%120)/119)
    for w in (12,96):
        low,high = walls(w)
        center = (low+high)*.5
        ready = contiguous(w+1)&(high>low)
        columns[f"width_ratio{w}"] = ((high-low)/denom).where(ready)
        columns[f"location{w}"] = ((close-low)/(high-low).clip(lower=.01)).where(ready)
        columns[f"center_offset{w}"] = ((center-mid)/denom).where(ready)
        columns[f"center_shift{w}"] = ((center-center.shift(4))/denom).where(ready&contiguous(w+5))
        columns[f"ready{w}"] = ready

    # Use local rolling weighted price centers and weighted dispersion about each center.
    vol = b.tick_volume
    typical = (b.high+b.low+close)/3.
    z = typical - b.open.iloc[0]
    for w in (3,15,60):
        mass = vol.rolling(w).sum()
        mean = (z*vol).rolling(w).sum()/mass.where(mass>0)
        ready = contiguous(w)&mass.gt(0)
        gap = (z-mean)+(close-typical)
        columns[f"vwap_gap{w}"] = (gap/denom).where(ready)
        columns[f"vwap_slope{w}"] = (mean.diff(2)/denom).where(contiguous(w+2)&ready)
        var = ((z*z*vol).rolling(w).sum()/mass.where(mass>0)-mean*mean).clip(lower=0)
        columns[f"dispersion{w}"] = (np.sqrt(var)/denom).where(ready)
        columns[f"vwap_ready{w}"] = ready
        if w==15:
            crosses = ((gap>=0)!=(gap>=0).shift(1)) & ready & ready.shift(1,fill_value=False)
            columns["cross_vwap15_count12"] = crosses.rolling(12).sum()
    columns["ticks_ratio"] = vol/vol.rolling(15).mean().clip(lower=1)
    day = m//1440
    g = b.groupby(day)
    h = g.high.cummax()
    l = g.low.cummin()
    columns["today_open_gap"] = (close-g.open.transform("first"))/denom
    columns["today_location"] = (close-l)/(h-l).clip(lower=.01)
    weighted = typical*vol
    daily_mass = vol.groupby(day).cumsum()
    today_vw = weighted.groupby(day).cumsum()/daily_mass.where(daily_mass>0)
    columns["vwap_day_gap"] = (close-today_vw)/denom
    last = g.agg(h=("high","max"),l=("low","min"),c=("close","last"))
    last["vw"] = today_vw.groupby(day).last()
    previous_days = last.index[(last.index+3)%7<5].to_numpy()
    j = previous_days.searchsorted(day,side="left")-1
    previous = last.reindex(np.where(j>=0,previous_days[j],-1)).reset_index(drop=True)
    columns["prev_close_gap"] = (close-previous.c)/denom
    columns["prev_location"] = (close-previous.l)/(previous.h-previous.l).clip(lower=.01)
    columns["prev_days_ago"] = np.where(j>=0,day-previous_days[j],0)
    columns["vwap_prev_gap"] = (close-previous.vw)/denom
    frame = pd.DataFrame(columns)[FEATURES]
    matrix = np.nan_to_num(frame.to_numpy(dtype=np.float32),nan=0.,posinf=0.,neginf=0.)
    return matrix,lo.to_numpy(),hi.to_numpy(),side,valid.to_numpy()


def assemble(bars, births):
    """Gather fixed clocks, represent missing source opens explicitly."""
    b = bars.reset_index(drop=True)
    m = b.minute.to_numpy()
    assert np.all(np.diff(m)>0)
    matrix,lo,hi,side,valid = snapshot(b)
    clocks = births[:,None]+np.arange(121)
    def locate(wanted):
        ids = np.minimum(m.searchsorted(wanted),len(m)-1)
        return ids,(m[ids]==wanted)
    opens_i,have_open = locate(clocks)
    signal_i,have_signal = locate(clocks[:,:-1]-1)
    opens = np.where(have_open,b.open.to_numpy()[opens_i],np.nan)
    close = np.where(have_signal,b.close.to_numpy()[signal_i],np.nan)
    good = have_signal&valid[signal_i]
    x = matrix[signal_i]
    x[~good] = 0
    lows = np.where(good,lo[signal_i],np.nan)
    highs = np.where(good,hi[signal_i],np.nan)
    sides = np.where(good,side[signal_i],0)
    return [dict(episode_id=int(t),x=x[i],signal_close=close[i],opens=opens[i],
                 lower=lows[i],upper=highs[i],touch=sides[i],valid=good[i])
            for i,t in enumerate(births)]


def load_year(y):
    """All scheduled UTC weekdays for a historical year, through last archive day for 2026."""
    y = int(y)
    if not 2013<=y<=2026:
        raise ValueError("supported years 2013 to 2026")
    tail = pd.read_parquet(learner.EVENT_ROOT/str(y-1)/"bars.parquet").tail(12000)
    if y==2026:
        _,raw,_ = next(events.source_years(events.SOURCE,"xauusd_m1_full.csv",y,y))
        b = events.as_bars(raw)
        end = pd.to_datetime(b.minute.iloc[-1],unit="m",utc=True).normalize()
    else:
        b = pd.read_parquet(learner.EVENT_ROOT/str(y)/"bars.parquet")
        end = pd.Timestamp(f"{y}-12-31",tz="UTC")
    births = events.schedule(pd.bdate_range(pd.Timestamp(f"{y}-01-01",tz="UTC"),end))
    return assemble(pd.concat([tail,b],ignore_index=True),births)

