from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
import pandas as pd

from experiments.brick_risk_player.build import dates, tape
from experiments.landmark_regimes.native import observe
from experiments.small_take_player.inputs import HISTORY, RESULTS, is_sep
from .calendar import market_clocks
from .paths import NS, fill_trade, first_visits, index_at, observe_route

OUT = RESULTS / "landmark_level_routes"
MIN = 60 * NS
ROUTE = ("touch","reject","accepted","retest","new_role","touch_ns","reaction_ns",
         "accept_ns","retest_ns","dwell_ns","crossings","complete")
ARMS = ("magnet", "bounce", "through")
KINDS = ("low", "high", "dwell")


def all_days():
    return sorted(set(dates()) | set(HISTORY))


def week_of(day):
    return (pd.Timestamp(day) - pd.Timedelta(days=pd.Timestamp(day).weekday())).strftime("%Y-%m-%d")


def source_levels(data, start, end, midnight):
    raw, t, bid, ask, seg = data
    i = int(t.searchsorted(start, "left")) - 1
    j = int(t.searchsorted(end, "left"))
    obs = observe(data, start, end, start == midnight)
    if not obs["supported"]:
        return {}
    if obs["reset_start"]:
        inside = np.flatnonzero(seg[max(0,i+1):j] >= 0)
        if not len(inside):
            return {}
        i = max(0,i+1) + inside[0]
    bins = (bid[i:j] + ask[i:j] + 5) // 10
    starts = np.maximum(t[i:j], start)
    durations = np.diff(np.r_[starts, end])
    low = int(bins.min())
    dwell = np.bincount(bins - low, weights=durations)
    return dict(low=low, high=int(bins.max()), dwell=int(dwell.argmax()) + low)


def payoffs(data, row, mid, deadline):
    side = row["side"]
    for arm in ARMS:
        if arm == "magnet":
            signal, direction, limit = row["now"], side, 30*MIN
        elif arm == "bounce":
            signal = row["reaction_ns"] if row["reject"] == 1 else -1
            direction, limit = -side, 15*MIN
        else:
            signal, direction, limit = row["accept_ns"], side, 15*MIN
        row[arm+"_signal"] = signal
        unknown_monitor = (row["complete"] == 0 and row["touch"] != -2 and
                           (arm == "through" or (arm == "bounce" and row["reject"] < 0)))
        for label, trade_side in ((arm,direction), (arm+"_mirror",-direction)):
            absolute = -1.
            if arm == "magnet":
                absolute = (mid + trade_side * (abs(row["bin"]*10-mid)-10)) / 2.
            if signal >= 0:
                pnl, exit_at, code = fill_trade(*data, signal, trade_side, 40, 40 if arm=="magnet" else 20,
                                                min(deadline,signal+limit), absolute)
            else:
                code = -1 if unknown_monitor else 0
                pnl, exit_at = np.nan, -1
            row[label+"_cash"], row[label+"_end"], row[label+"_status"] = pnl, exit_at, code


def one_day(day):
    data = tape(day)
    raw,t,b,a,seg = data
    mid = b+a
    origin = pd.Timestamp(day, tz="UTC").value
    clocks = market_clocks(day)
    symbol = "GCZ6" if is_sep(day) else HISTORY[day]["symbol"]
    marks, paths, slots, visits = [], [], [], []
    for k,(stamp, name) in enumerate(clocks):
        now = stamp+5*MIN
        context = None
        for bank, start in (("clock",stamp),("shift",stamp-20*MIN)):
            if start < origin:
                continue
            levels = source_levels(data,start,start+5*MIN,origin)
            if bank == "clock":
                context = observe(data,start,now,start==origin)
            for kind, price in levels.items():
                marks.append(dict(day=day, symbol=symbol, bank=bank, source=name, kind=kind, bin=price,
                                  published=now, observed_end=start+5*MIN))
        if k+1==len(clocks):
            continue
        end, next_name = clocks[k+1]
        i = index_at(raw,t,seg,now)
        slot = dict(day=day,symbol=symbol,clock=name,next_clock=next_name,now=now,deadline=end)
        receipt = dict(slot, available=i>=0 and now<end, prefix_ok=bool(context and context["supported"]),
                       complete=False, mid20=np.nan)
        slots.append(receipt)
        if i<0 or now>=end:
            continue
        price = int(mid[i])
        end_idx = index_at(raw,t,seg,end-1)
        supported_end = end_idx>=0 and seg[end_idx]==seg[i]
        stop = t.searchsorted(end, "left")
        receipt.update(complete=supported_end, mid20=price)
        base, first = first_visits(t,mid,seg,i,stop,now)
        for index in np.flatnonzero(first >= 0):
            visits.append(dict(now=now,bin=base+index,first_ns=first[index]))
        hist = context if context and context["supported"] else {}
        previous = index_at(raw,t,seg,now-30*MIN)
        drift = (price-mid[previous])/20 if previous>=0 and seg[i]==seg[previous] else np.nan
        common = dict(slot, mid20=price, spread=(a[i]-b[i])/10, range5=hist.get("range",np.nan),
                      drift5=hist.get("dx",np.nan),drift30=drift, minutes=(end-now)/MIN)
        for center in range((price-240+9)//10,(price+240)//10+1):
            distance = abs(center*10-price)/20
            if distance < 2:
                continue
            side = 1 if center*10>price else -1
            result = observe_route(t,mid,seg,i,stop,now,end,supported_end,center*10,side)
            row = dict(common,bin=center,side=side,distance=distance,**dict(zip(ROUTE,result)))
            payoffs(data,row,price,end)
            paths.append(row)
    for name, rows in (("births",marks),("grid",paths),("slots",slots),("visits",visits)):
        pd.DataFrame(rows).to_parquet(OUT/name/(day+".parquet"),index=False,compression="zstd")
    return day


def read_all(name):
    return pd.concat([pd.read_parquet(path) for path in sorted((OUT/name).glob("*.parquet"))],ignore_index=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dates",nargs="+")
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    for name in ("grid","births","slots","visits"):
        (OUT/name).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for n,day in enumerate(pool.map(one_day,args.dates or all_days()),1):
            if n%40==0:
                print(n, day, flush=True)
