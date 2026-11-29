"""Recover the historical GRU's closed trades, excursion and continuation economics."""
import argparse
from datetime import datetime, timezone
import json
import time

import numpy as np
import pandas as pd

from .legacy import RESULT, SCRATCH


MIN = 60000
CAPS = (6, 15, 30, 60)


def minute_tape():
    folder = SCRATCH / "market_repr_v1/lines"
    frames = []
    for p in sorted(folder.glob("*.parquet")):
        if p.stem[:4] not in ("2025", "2026"):
            continue
        frames.append(pd.read_parquet(p, columns=["timestamp_ms", "open", "high", "low", "close", "atr_prior20"]))
    frame = pd.concat(frames, ignore_index=True)
    assert frame.timestamp_ms.is_monotonic_increasing and frame.timestamp_ms.is_unique
    return frame


def alternatives(clocks, price, high, low, close, atr, start, end, side, fee):
    base = price[start]
    end_base = price[end]
    pnl = lambda buy, sell: side * (sell-buy)-2*fee
    out = {"parent": pnl(base, end_base)}
    out["parent_exit"] = clocks[end]
    if end < start:
        raise ValueError("trade closes before opening")
    duration = (clocks[end] - clocks[start]) / MIN
    continuous = np.all(np.diff(clocks[start:end+1]) == MIN)
    out.update(duration=duration, continuous=bool(continuous), mfe=np.nan, mae=np.nan,
               r=atr[start], original_exit=end_base, original_entry=base)
    if end > start and continuous:
        maxima = max(high[start:end].max(), end_base)
        minima = min(low[start:end].min(), end_base)
        out["mfe"] = (maxima-base) if side == 1 else (base-minima)
        out["mae"] = (base-minima) if side == 1 else (maxima-base)
    for cap in CAPS:
        cash = out["parent"]
        exit_at = clocks[end]
        if duration > cap:
            t = clocks[start] + MIN * cap
            j = clocks.searchsorted(t)
            cash = pnl(base, price[j]) if clocks[j] == t else np.nan
            exit_at = t
        out[f"timer{cap}"] = cash
        out[f"timer{cap}_exit"] = exit_at
    # At original entry, choose to stand aside for one further decision. The
    # virtual parent continues, so original trades that ended early never fill.
    t = clocks[start] + 3 * MIN
    idx = clocks.searchsorted(t)
    out["wait3"] = (0. if duration <= 3 else
                    pnl(price[idx], end_base) if clocks[idx] == t else np.nan)
    out["wait3_filled"] = duration > 3 and idx < len(clocks) and clocks[idx] == t
    out["wait3_entry"] = t
    out["wait3_exit"] = clocks[end]
    for mode in ("confirm", "pullback", "trail"):
        out[mode] = np.nan
        out[mode+"_filled"] = False
        out[mode+"_entry"] = clocks[start]
        out[mode+"_exit"] = clocks[end]
    # The OHLC high and low only describe extrema. Orders below are triggered
    # by observed closes, with the action filled at the next minute open.
    if not continuous or not np.isfinite(atr[start]) or atr[start] <= 0:
        return out
    m = side*(close[start:end] - base)
    unit = atr[start]
    for mode, signed in (("confirm", 1.), ("pullback", -1.)):
        hit = np.flatnonzero(signed*m >= unit)
        out[mode] = (pnl(price[start+hit[0]+1], end_base)
                     if len(hit) and start+hit[0]+1 < end else 0.)
        if len(hit) and start+hit[0]+1 < end:
            out[mode+"_filled"] = True
            out[mode+"_entry"] = clocks[start+hit[0]+1]
    highs = np.maximum.accumulate(m) if len(m) else m
    trigs = np.flatnonzero((highs >= 2*unit) & (highs-m >= unit))
    out["trail"] = pnl(base, price[min(end, start+trigs[0]+1)]) if len(trigs) else out["parent"]
    if len(trigs):
        out["trail_exit"] = clocks[min(end, start+trigs[0]+1)]
    return out


def extract(meta, src, fee):
    traces = sorted((src / "weeks").glob("*/enriched_adaptive_decisions.parquet"))
    columns = ["available_ms","fill_ms","position","previous_position","predicted_advantage","phase","fill_price"]
    trace = pd.concat([pd.read_parquet(p, columns=columns) for p in traces], ignore_index=True)
    changes = trace[trace.position.ne(trace.previous_position)].reset_index(drop=True)
    clocks, prices, highs, lows, closes, atr = (
        meta[n].to_numpy() for n in ["timestamp_ms","open","high","low","close","atr_prior20"])
    ix = clocks.searchsorted(changes.fill_ms.to_numpy())
    assert np.array_equal(clocks[ix], changes.fill_ms.to_numpy())
    assert np.allclose(prices[ix], changes.fill_price.to_numpy(), atol=1e-7, rtol=0.)
    rows = []
    for k, r in enumerate(changes.itertuples()):
        if not r.position or k+1 == len(changes):
            continue
        z = alternatives(clocks, prices, highs, lows, closes, atr, ix[k], ix[k+1], r.position, fee)
        z.update(phase=int(r.phase), side=int(r.position), reverse=r.previous_position!=0,
                 advantage=r.predicted_advantage, start=int(r.fill_ms), end=int(changes.fill_ms.iloc[k+1]),
                 signal=int(r.available_ms))
        rows.append(z)
    return pd.DataFrame(rows), pd.to_datetime(trace.available_ms, unit="ms").dt.normalize().unique()


def summarize(frame, calendar, out, cost):
    from .weekly import scores
    f = frame.copy()
    variants = ["parent", *[f"timer{cap}" for cap in CAPS], "wait3", "confirm", "pullback", "trail"]
    f["day"] = pd.to_datetime(f.end, unit="ms").dt.normalize()
    f["gain_group"] = pd.cut(f.duration, [-1,6,15,30,60,240,np.inf])
    measures = []
    for key in ("gain_group", "phase", "reverse", "side"):
        for value, g in f.groupby(key, observed=True):
            measures.append(dict(group=key, value=str(value), n=len(g), signed_cash=g.parent.sum(),
                mean=g.parent.mean(), median=g.parent.median(), success=(g.parent>0).mean(),
                q90=g.parent.quantile(.90), profit_share=g.parent.clip(lower=0).sum()/f.parent.clip(lower=0).sum(),
                mae_median=g.mae.median(), mfe_median=g.mfe.median(), observed=g.continuous.sum()))
    pd.DataFrame(measures).to_csv(out/"trade_character.csv", index=False)
    f["value_rank"] = np.nan
    for week, sub in f.groupby(pd.to_datetime(f.start, unit="ms").dt.to_period("W-SUN")):
        t = week.start_time.value // 1000000
        prior = f[f.end.lt(t) & f.end.ge(t-84*86400000)]
        if len(prior) >= 100:
            bounds = np.quantile(prior.advantage, [.25,.50,.75])
            f.loc[sub.index,"value_rank"] = np.searchsorted(bounds, sub.advantage, side="right")
    ranks = []
    for (year, bucket), g in f.groupby([f.day.dt.year, "value_rank"]):
        ranks.append(dict(year=year, quartile=int(bucket)+1, n=len(g), avg_score=g.advantage.mean(),
                          avg_pnl=g.parent.mean(), median=g.parent.median(), total=g.parent.sum(),
                          hit=(g.parent>0).mean(), delay_incremental=(g.parent-g.wait3).mean(),
                          med_hold=g.duration.median(), med_mae=g.mae.median(), med_mfe=g.mfe.median()))
    pd.DataFrame(ranks).to_csv(out / "trade_score_rank.csv", index=False)
    f.assign(gain_group=f.gain_group.astype(str)).to_parquet(out / "trade_paths.parquet", index=False)
    results = []
    for name in variants:
        realized = pd.to_datetime(f[name+"_exit"], unit="ms").dt.normalize()
        grp = f.groupby(realized)[name]
        assert pd.Index(grp.size().index).isin(calendar).all()
        day = grp.sum().where(grp.count()==grp.size()).reindex(calendar)
        missing = ~pd.Index(calendar).isin(grp.size().index)
        day.iloc[np.flatnonzero(missing)] = 0.
        opened = pd.Series(True, index=f.index)
        if name in ("wait3","confirm","pullback"):
            # A paid trade can exactly break even. Rely on the recorded entry flag.
            opened = f[name+"_filled"].eq(True)
        begin = f[name+"_entry"] if name+"_entry" in f else f.start
        fills = opened.groupby(pd.to_datetime(begin, unit="ms").dt.normalize()).sum().reindex(calendar, fill_value=0)
        for yr, select in (("all",np.ones(len(day),bool)),("2025",day.index.year==2025),("2026",day.index.year==2026)):
            results.append(dict(variant=name,year=yr,cost=cost,unknown_trades=int(f.loc[
                f.day.dt.year.eq(int(yr)) if yr!="all" else np.ones(len(f),bool),name].isna().sum()),
                **scores(day.iloc[select], fills.iloc[select])))
    pd.DataFrame(results).to_csv(out/"trade_alternatives.csv", index=False)


def run(meta, cost, until):
    key=f"seed31_oneway{cost:g}"
    out=RESULT/key
    if (out/"trade_alternatives.csv").exists():
        return
    while not (out/"metrics.csv").exists():
        if datetime.now(timezone.utc)>=until:
            return
        time.sleep(30)
    frame, days=extract(meta,SCRATCH/key,cost)
    audit=json.loads((out/"account_audit.json").read_text())["policies"]["enriched_adaptive"]
    assert len(frame)==audit["closed_trades"]
    assert abs(frame.parent.sum()-audit["closed_trade_pnl"])<1e-5
    summarize(frame,days,out,cost)
    print(key, "closed trades verified", len(frame), flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--until",required=True)
    args=parser.parse_args()
    tape=minute_tape()
    for c in (.1,.225,.25,.2):
        run(tape,c,datetime.fromisoformat(args.until))
