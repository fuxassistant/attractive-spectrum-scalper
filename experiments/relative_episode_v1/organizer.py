"""Native quote directional-change states, published only at causal clocks.

This organizer describes a moving prefix. Each emitted forecast later freezes
its own anchors and amplitude; no completed future swing enters this module.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from numba import njit

NS = 1_000_000_000
INT_COLUMNS = ['side','episode_number','anchor_ns','extreme_ns','recognized_ns',
               'epoch','price2','anchor2','extreme2','phase_index']
FLOAT_COLUMNS = ['amplitude','reversal_threshold','known_depth','leg_seconds',
                 'extreme_age','efficiency','previous_amplitude','previous_seconds',
                 'previous_efficiency','age_since_recognition']


@njit(cache=True)
def _states(qt, qp, good, qe, clocks, atr, multiplier, minimum, counter, gap_ns):
    ii = np.full((len(clocks), 10), -1, np.int64)
    ii[:,0] = 0  # Unknown direction is not a downward leg.
    ff = np.full((len(clocks), 10), np.nan)
    j=0; mode=0; active=False; episode=0; last_epoch=-1
    last_t=0; last_p=0; running_path=0.; anchor_path=0.; extreme_path=0.
    anchor=0; extreme=0; anchor_t=0; extreme_t=0; recognized=0
    low=0; high=0; low_t=0; high_t=0; low_path=0.; high_path=0.
    threshold=0.; previous_a=np.nan; previous_t=np.nan; previous_eff=np.nan
    previous_atr=np.nan
    for k in range(len(clocks)):
        clock=clocks[k]
        # ATR of the current closed minute becomes available only at clock.
        # Quotes before that clock therefore use the previous published ATR.
        while j<len(qt) and qt[j]<=clock:
            p=qp[j]; t=qt[j]; epoch=qe[j]
            continuity=active and good[j] and epoch==last_epoch and t-last_t<=gap_ns
            if not good[j] or not np.isfinite(previous_atr):
                active=False; mode=0
            else:
                if not continuity:
                    mode=0; running_path=0.; low=p; high=p; low_t=t; high_t=t
                    low_path=0.; high_path=0.
                    threshold=max(minimum, multiplier*previous_atr)*2*NS
                    previous_a=np.nan; previous_t=np.nan; previous_eff=np.nan
                    active=True
                else:
                    running_path+=abs(p-last_p)
                if mode==0:
                    if p<low: low=p; low_t=t; low_path=running_path
                    if p>high: high=p; high_t=t; high_path=running_path
                    if p-low>=threshold:
                        mode=1; anchor=low; anchor_t=low_t; anchor_path=low_path
                    elif high-p>=threshold:
                        mode=-1; anchor=high; anchor_t=high_t; anchor_path=high_path
                    if mode!=0:
                        extreme=p; extreme_t=t; extreme_path=running_path
                        recognized=t; episode+=1
                else:
                    if mode*(p-extreme)>0:
                        extreme=p; extreme_t=t; extreme_path=running_path
                    if mode*(extreme-p)>=threshold:
                        previous_a=abs(extreme-anchor)/(2*NS)
                        previous_t=(extreme_t-anchor_t)/NS
                        previous_eff=abs(extreme-anchor)/max(1.,extreme_path-anchor_path)
                        anchor=extreme; anchor_t=extreme_t; anchor_path=extreme_path
                        mode=-mode; extreme=p; extreme_t=t; extreme_path=running_path
                        recognized=t; episode+=1
                        threshold=max(minimum,multiplier*previous_atr)*2*NS
            last_t=t; last_p=p; last_epoch=epoch; j+=1
        if active and mode!=0 and clock-last_t<=gap_ns:
            amplitude=abs(extreme-anchor)
            if amplitude>=threshold and amplitude>0:
                depth=mode*(extreme-last_p)/amplitude
                phase=1 if depth>=counter else 0
                ii[k]=np.array([mode,episode,anchor_t,extreme_t,recognized,last_epoch,
                                last_p,anchor,extreme,phase],np.int64)
                ff[k]=np.array([amplitude/(2*NS),threshold/(2*NS),depth,
                    (clock-anchor_t)/NS,(clock-extreme_t)/NS,
                    amplitude/max(1.,running_path-anchor_path),previous_a,previous_t,
                    previous_eff,(clock-recognized)/NS])
        previous_atr=atr[k]
    return ii,ff


def organize(quotes, bars, multiplier, config):
    for frame,names in ((quotes,('available_ns','bid_nano','ask_nano','epoch')),(bars,('t_ns',))):
        for name in names:
            if frame[name].dtype.kind not in 'iu':raise TypeError(f'{name} must be integer')
    if (np.diff(quotes.available_ns.to_numpy(np.int64))<0).any() or (np.diff(bars.t_ns.to_numpy(np.int64))<0).any():
        raise ValueError('Publication clock regressed')
    qt=quotes.available_ns.to_numpy(np.int64)
    qp=quotes.bid_nano.to_numpy(np.int64)+quotes.ask_nano.to_numpy(np.int64)
    good=(quotes.valid.to_numpy(bool)&quotes.epoch.ge(0).to_numpy()
          &quotes.bid_nano.gt(0).to_numpy()&quotes.ask_nano.gt(quotes.bid_nano).to_numpy())
    ii,ff=_states(qt,qp,good,quotes.epoch.to_numpy(np.int64),
        bars.t_ns.to_numpy(np.int64),bars.atr14.to_numpy(float),float(multiplier),
        config['min_reversal_usd'],config['counter_fraction'],
        config['max_quote_gap_seconds']*NS)
    result=pd.concat([pd.DataFrame(ii,columns=INT_COLUMNS),pd.DataFrame(ff,columns=FLOAT_COLUMNS)],axis=1)
    result['t_ns']=bars.t_ns.to_numpy(np.int64)
    return result
