"""Observable native BBO activity between the first stop fill and the public reconsideration."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from experiments.poi_persistence.evaluate import LATERAL, OUT as PLAYER
from experiments.poi_route_risk.prepare import CACHE, NS, ROOT


OUT = Path("research_results/poi_stop_evidence")
FEATURE_COLUMNS = [
    "post_elapsed_s", "post_move_r", "post_mid_move_r", "post_path_r", "post_adverse_r",
    "post_recovery_r", "post_inside_fraction", "post_wall_crossings", "post_price_changes",
    "post_publications", "post_quote_age_s", "post_max_gap_s", "post_spread_r",
    "post_longest_flat_fraction",
]
RAW = ["available_ns", "bid_nano", "ask_nano", "valid", "epoch"]
DEFINITIONS = {
    "post_elapsed_s": ("с", "Время от исполнения первого стопа до публичного сигнала."),
    "post_move_r": ("R", "Изменение цены ликвидации от исполненного стопа, со знаком первой позиции. Для лонга используется bid, для шорта ask."),
    "post_mid_move_r": ("R", "Изменение середины bid/ask от исполнения стопа, со знаком первой позиции."),
    "post_path_r": ("R", "Сумма абсолютных изменений цены ликвидации на всех публикациях."),
    "post_adverse_r": ("R", "Максимальный уход цены ликвидации против первой позиции после стопа, положительной величиной."),
    "post_recovery_r": ("R", "Сколько цена ликвидации вернула от худшей для первой позиции цены за это окно."),
    "post_inside_fraction": ("доля времени", "Длительность пребывания mid с внутренней стороны первой стенки, делённая на время наблюдения. Равенство относится к внутренней стороне."),
    "post_wall_crossings": ("раз", "Число переходов mid между внутренней и внешней стороной первой стенки."),
    "post_price_changes": ("раз", "Число публикаций после исполнения стопа, изменивших bid или ask."),
    "post_publications": ("раз", "Число различных времён публикаций книги после времени исполнения стопа, включая обновления с неизменными ценами."),
    "post_quote_age_s": ("с", "Время между последней доступной публикацией и сигналом."),
    "post_max_gap_s": ("с", "Самый длинный интервал между публикациями в окне, включая время от последней публикации до сигнала."),
    "post_spread_r": ("R", "Видимый ask минус bid в момент сигнала, делённый на исходный риск."),
    "post_longest_flat_fraction": ("доля времени", "Самый длинный непрерывный период с неизменной парой bid/ask, делённый на время наблюдения."),
}


def measure(time, bid, ask, valid, epoch, start, end, wall, side, risk):
    """Use one coherent quote per publication time, with inclusive endpoints.

    Signed move/path are based on the liquidation price of the stopped side.
    Time on the corridor side is integrated at mid, with equality counted inside.
    """
    if side not in (-1, 1) or not np.isfinite(risk) or risk <= 0 or not np.isfinite(wall):
        raise ValueError("Undefined side, risk or wall")
    left = time.searchsorted(start)
    right = time.searchsorted(end, side="right")
    t = time[left:right]
    if end <= start or not len(t) or t[0] != start:
        return None
    durations = np.diff(np.r_[t, end])
    if (not valid[left:right].all() or (epoch[left:right] != epoch[left]).any()
            or durations.max() > 15 * NS):
        return None
    b, a = bid[left:right], ask[left:right]
    if (b <= 0).any() or (a <= b).any():
        return None
    mark = b if side == 1 else a
    moves = side * (mark - mark[0]) / (NS * risk)
    mid_twice = a + b
    inside = side * (mid_twice - 2 * round(wall * NS)) >= 0
    change = (np.diff(b) != 0) | (np.diff(a) != 0)
    flat_durations = np.diff(np.r_[start, t[1:][change], end])
    elapsed = end - start
    return {
        "quote_ns": int(t[-1]),
        "stop_px": mark[0] / NS,
        "post_elapsed_s": elapsed / NS,
        "post_move_r": moves[-1],
        "post_mid_move_r": side * (mid_twice[-1]-mid_twice[0]) / (2*NS*risk),
        "post_path_r": np.abs(np.diff(moves)).sum(),
        "post_adverse_r": -moves.min(),
        "post_recovery_r": moves[-1] - moves.min(),
        "post_inside_fraction": durations[inside].sum() / elapsed,
        "post_wall_crossings": int(np.count_nonzero(inside[1:] != inside[:-1])),
        "post_price_changes": int(change.sum()),
        "post_publications": len(t) - 1,
        "post_quote_age_s": (end-t[-1]) / NS,
        "post_max_gap_s": durations.max() / NS,
        "post_spread_r": (a[-1]-b[-1]) / (NS*risk),
        "post_longest_flat_fraction": flat_durations.max() / elapsed,
    }


def consolidated(table):
    t,b,a,valid,epoch = (table[c].to_numpy() for c in RAW)
    if not len(t) or np.any(t[1:] < t[:-1]):
        raise ValueError("Empty or unordered native quote selection")
    start = np.r_[0, np.flatnonzero(t[1:] != t[:-1]) + 1]
    last = np.r_[start[1:]-1,len(t)-1]
    valid = np.logical_and.reduceat(valid & (a>b) & (b>0),start)
    valid &= np.minimum.reduceat(epoch,start) == np.maximum.reduceat(epoch,start)
    return t[last], b[last], a[last], valid, epoch[last]


def reference(path, row):
    """Independent scalar replay from individual parquet rows, including duplicate timestamps."""
    start, end = row.initial_end_ns, row.decision_ns
    raw = pd.read_parquet(path, columns=RAW, filters=[
        ("available_ns", ">=", start), ("available_ns", "<=", end)])
    assert raw.valid.all() and raw.epoch.nunique() == 1
    records = raw.drop_duplicates("available_ns",keep="last")
    points = list(records.itertuples(index=False))
    assert points[0].available_ns == start and records.available_ns.is_monotonic_increasing
    def liquidation(p):
        return p.bid_nano if row.side == 1 else p.ask_nano
    def is_inside(p):
        return row.side * (p.bid_nano + p.ask_nano - 2*round(row.paid*NS)) >= 0

    worst = moved = total = longest = inside_ns = crossings = changes = 0
    flat_since = start
    max_gap = 0
    for i, p in enumerate(points):
        if i:
            prev = points[i-1]
            delta = row.side * (liquidation(p) - liquidation(prev))
            moved += delta
            worst = min(moved, worst)
            total += abs(delta)
            crossings += is_inside(prev) != is_inside(p)
            if (prev.bid_nano,prev.ask_nano) != (p.bid_nano,p.ask_nano):
                longest = max(longest, p.available_ns - flat_since)
                flat_since = p.available_ns
                changes += 1
        until = points[i+1].available_ns if i+1 < len(points) else end
        dt = until-p.available_ns
        max_gap = max(max_gap,dt)
        if is_inside(p):
            inside_ns += dt
    scale = row.risk*NS
    elapsed = end-start
    first, last = points[0], points[-1]
    mid_move = row.side*(last.bid_nano+last.ask_nano-first.bid_nano-first.ask_nano)
    return dict(zip(FEATURE_COLUMNS, (
        elapsed/NS, moved/scale, mid_move/(2*scale), total/scale, -worst/scale,
        (moved-worst)/scale, inside_ns/elapsed, crossings, changes, len(points)-1,
        (end-last.available_ns)/NS, max_gap/NS, (last.ask_nano-last.bid_nano)/scale,
        max(longest,end-flat_since)/elapsed,
    ), strict=True))


def describe_clocks(frame, old_features):
    old = old_features[["episode_id","speed_6s_r"]]
    data = frame.merge(old,on="episode_id",validate="one_to_one")
    windows = {
        "all": data, "pre_june":data[data.date < "2026-06-01"],
        "late":data[data.date >= "2026-06-01"],
        "atlas_8_weeks":data[data.date.between("2026-07-06","2026-08-30")],
    }
    rows = []
    for name, group in windows.items():
        for age, sample in [("all",group),("less_than_6s",group[group.post_elapsed_s < 6])]:
            old_speed = sample.speed_6s_r
            both = old_speed.abs().gt(1e-8) & sample.post_mid_move_r.abs().gt(1e-8)
            rows.append(dict(window=name,age=age,n=len(sample),days=sample.date.nunique(),
                median_elapsed_s=sample.post_elapsed_s.median(),
                median_publications=sample.post_publications.median(),
                median_price_changes=sample.post_price_changes.median(),
                unchanged_bbo=int(sample.post_price_changes.eq(0).sum()),
                no_publication=int(sample.post_publications.eq(0).sum()),
                old_new_both_nonzero=int(both.sum()),
                old_new_opposite=int(((np.sign(old_speed)!=np.sign(sample.post_mid_move_r))&both).sum()),
                median_unchanged_fraction=sample.post_longest_flat_fraction.median()))
    pd.DataFrame(rows).to_csv(OUT/"feature_clock_comparison.csv",index=False)
    audit = windows["atlas_8_weeks"]
    definitions = []
    for field in FEATURE_COLUMNS:
        unit, definition = DEFINITIONS[field]
        sample = audit[field]
        definitions.append(dict(field=field,unit=unit,definition=definition,n=sample.count(),
                                minimum=sample.min(),median=sample.median(),maximum=sample.max()))
    pd.DataFrame(definitions).to_csv(OUT/"feature_definitions.csv",index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    paths = pd.read_parquet(PLAYER/"paths.parquet",
        filters=[("latency_ms","==",100),("rule","==","signal_same_1"),("signal","in",list(LATERAL))],
        columns=["episode_id","decision_ns","date","initial_end_ns","initial_exit_px",
                 "paid","risk","signal","side","initial_reason","split"])
    keys = ["episode_id","decision_ns","date","signal","side","risk"]
    old = pd.read_parquet(PLAYER/"features_at_signal.parquet",filters=[("latency_ms","==",100)],
                          columns=keys+["spread_now_r","seconds_to_signal","wall_gap_r","speed_6s_r"])
    assert len(paths) == len(old) and paths.episode_id.is_unique and paths.initial_reason.eq("stop").all()
    episodes = paths.merge(old, on=keys, validate="one_to_one")
    assert len(episodes) == len(old)
    sources = {s["date"]:s for s in json.loads((CACHE.parent/"sources.json").read_text())}
    checks = set(episodes.sample(n=min(32,len(episodes)),random_state=19409).episode_id)
    results, spot, sources_used = [], [], []
    for day, rows in episodes.groupby("date",sort=True):
        source = sources[day]
        path = ROOT/"market"/source["key"]/"quotes.parquet"
        filters = [[("available_ns",">=",int(r.initial_end_ns)),
                    ("available_ns","<=",int(r.decision_ns))] for r in rows.itertuples()]
        table = pq.read_table(path,columns=RAW,filters=filters,use_threads=False)
        t,b,a,valid,epoch = consolidated(table)
        sources_used.append(dict(date=day,capture=source["key"],raw_rows=len(table),
                                 published_clocks=len(t),windows=len(rows)))
        for r in rows.itertuples():
            features = measure(t,b,a,valid,epoch,r.initial_end_ns,r.decision_ns,r.paid,r.side,r.risk)
            rec = dict(episode_id=r.episode_id,date=day,split=r.split,decision_ns=r.decision_ns,
                       stop_ns=r.initial_end_ns,wall=r.paid,side=r.side,risk=r.risk,signal=r.signal,
                       supported=features is not None)
            if features is not None:
                last = t.searchsorted(r.decision_ns,"right")-1
                gap = r.side*((b[last]+a[last])/(2*NS)-r.paid)/r.risk
                np.testing.assert_allclose([features["stop_px"],features["post_spread_r"],
                                            features["post_elapsed_s"],gap],
                                           [r.initial_exit_px,r.spread_now_r,r.seconds_to_signal,
                                            r.wall_gap_r],rtol=0,atol=1e-10)
                rec.update(features)
                if r.episode_id in checks:
                    independent = reference(path, r)
                    delta = max(abs(features[k]-independent[k]) for k in FEATURE_COLUMNS)
                    assert delta < 1e-9
                    spot.append(dict(date=day,episode_id=r.episode_id,side=r.side,
                                     publications=features["post_publications"],max_abs_delta=delta))
            results.append(rec)
    frame = pd.DataFrame(results).sort_values(["date","decision_ns","episode_id"])
    assert set(frame.episode_id) == set(old.episode_id)
    frame.to_parquet(OUT/"features.parquet",index=False)
    describe_clocks(frame,old)
    pd.DataFrame(spot).to_csv(OUT/"feature_spot_checks.csv",index=False)
    pd.DataFrame(sources_used).to_csv(OUT/"feature_sources.csv",index=False)
    audit = dict(rows=len(frame),days=frame.date.nunique(),supported=int(frame.supported.sum()),
                 fields=FEATURE_COLUMNS,first=frame.date.min(),last=frame.date.max(),
                 stop_anchor="actual fill at native bid for long, ask for short",
                 quote_cut="available_ns <= decision_ns; same-timestamp final book, all rows valid",
                 reference_cases=len(spot),max_reference_error=max(r["max_abs_delta"] for r in spot),
                 known_duplicate_features=["post_elapsed_s = seconds_to_signal","post_spread_r = spread_now_r",
                                           "post_recovery_r = post_move_r + post_adverse_r"],
                 output_sha256=hashlib.sha256((OUT/"features.parquet").read_bytes()).hexdigest())
    (OUT/"feature_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
