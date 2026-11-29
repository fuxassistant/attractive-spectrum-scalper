"""Two post-outcome illustrations, selected by within-cause median cash difference."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter
import numpy as np
import pandas as pd

from experiments.small_take_player.inputs import book, HISTORY, RESULTS


OUT = RESULTS / "adaptive_poi_route"
NS = 10**9
LAT = NS // 10


def choose(frame):
    known = frame[(frame.split == "test") & frame.hold_cash.notna() & frame.close_cash.notna()].copy()
    known["delta"] = (known.hold_cash - known.close_cash).round(8)
    for cause in ("NEXT_ZONE", "LOST_ZONE"):
        group = known[known.end_cause == cause]
        median = group.delta.median()
        ranked = group.assign(distance=(group.delta - median).abs().round(8))
        yield ranked.sort_values(["distance", "candidate_id"]).iloc[0], len(group), median


def inspect(row):
    # Read the uncompressed BBO and independently find the first crossed barrier.
    q = book(row.day)
    t = q.available_ns.to_numpy()
    side, contact = int(row.side), int(row.contact_ns)
    entry_at = int(row.signal_ns) + LAT
    close_at, hold_at = contact + LAT, int(row.hold_exit)
    start = contact - 60 * NS
    prev = lambda stamp: int(t.searchsorted(stamp, side="right")) - 1
    left, end = prev(min(start, entry_at)), prev(hold_at)
    s = q.iloc[left:end + 1]
    assert (s.valid & (s.bid_size > 0) & (s.ask_size > 0) & (s.ask_nano > s.bid_nano)).all()
    assert s.epoch.nunique() == 1 and np.diff(t[left:end + 1]).max() <= 15 * NS
    for when in (start, entry_at, contact, close_at, hold_at):
        assert left <= prev(when) <= end and when - t[prev(when)] <= 15 * NS
    quote = "bid_nano" if side == 1 else "ask_nano"
    liquid = q[quote].to_numpy() / NS
    entry = q["ask_nano" if side == 1 else "bid_nano"].iloc[prev(entry_at)] / NS
    close_px, hold_px = liquid[prev(close_at)], liquid[end]
    np.testing.assert_allclose([entry, liquid[prev(contact)], side*(close_px-entry), side*(hold_px-entry)],
                              [row.entry_px, row.contact_liquid, row.close_cash, row.hold_cash], atol=1e-7, rtol=0)
    i, j = prev(entry_at), prev(contact)
    first = i + np.flatnonzero(side*(liquid[i:j+1]-row.first_lip) >= -1e-8)[0]
    assert max(entry_at, t[first]) == contact
    post = liquid[j:end+1]
    at_stop = side*(post-row.moved_stop) <= 1e-8
    at_target = side*(post-row.second_lip) >= -1e-8
    hit = np.flatnonzero(at_stop | at_target)[0]
    trigger = max(contact, int(t[j+hit]))
    assert trigger == row.hold_trigger and trigger + LAT == hold_at
    assert ("LOST_ZONE" if at_stop[hit] else "NEXT_ZONE") == row.end_cause

    monday = pd.Timestamp(row.day) - pd.Timedelta(days=pd.Timestamp(row.day).weekday()+7)
    files = RESULTS / "landmark_level_routes/births"
    paths = [files / f"{day.date()}.parquet" for day in pd.date_range(monday, row.day)]
    births = pd.concat([pd.read_parquet(p) for p in paths if p.exists()])
    births = births[(births.symbol == HISTORY[row.day]["symbol"]) & (births.bank == "clock")]
    lips = births.bin * .5 - side * .5
    first_pubs = births[lips.eq(row.first_lip) & births.published.le(row.signal_ns)]
    second_pubs = births[lips.eq(row.second_lip) & births.published.eq(row.second_published_ns)]
    assert len(first_pubs) and len(second_pubs) and row.second_published_ns <= contact
    receipt = dict(candidate_id=row.candidate_id, end_cause=row.end_cause, symbol=HISTORY[row.day]["symbol"],
            side=side, quote=quote.split("_")[0], entry_ns=entry_at, entry_px=entry, contact_ns=contact,
            first_lip=row.first_lip, first_publication_verified_ns=int(first_pubs.published.max()),
            second_lip=row.second_lip, second_published_ns=int(row.second_published_ns), moved_stop=row.moved_stop,
            contact_liquid=row.contact_liquid, close_ns=close_at, close_px=close_px, hold_trigger_ns=trigger,
            hold_ns=hold_at, hold_px=hold_px, close_cash=round(row.close_cash, 4), hold_cash=round(row.hold_cash, 4),
            delta=round(row.delta, 4), trigger_liquid=post[hit], verified_raw_quotes=int(len(s)))
    z = np.r_[start, t[prev(start)+1:end+1], hold_at]
    levels = np.r_[liquid[prev(start):end+1], hold_px]
    return receipt, (z-contact)/NS, levels


def run():
    f = pd.read_parquet(OUT / "contact_decisions.parquet")
    fig, axs = plt.subplots(2, 1, figsize=(10, 7.35), layout="constrained")
    colors = dict(quote="#263a51", first="#3878aa", second="#16865c", stop="#ae613c", close="#69448f")
    receipts = []
    for ax, (row, count, median) in zip(axs, choose(f), strict=True):
        r, seconds, quotes = inspect(row)
        receipts.append(dict(**r, eligible_in_class=count, median_class_delta=median))
        last = seconds[-1]
        ax.step(seconds, quotes, where="post", lw=1.1, color=colors["quote"], zorder=3)
        ax.hlines(row.first_lip, -60, last, color=colors["first"], ls="--")
        ax.hlines(row.second_lip, 0, last, color=colors["second"], ls="--")
        ax.hlines(row.moved_stop, 0, last, color=colors["stop"], ls=":")
        ax.axvline(0, color="#969da3", lw=.85)
        ax.scatter(0, row.contact_liquid, marker="o", s=39, facecolor="white", edgecolor=colors["quote"], zorder=5)
        ax.scatter(.1, r["close_px"], marker="D", s=44, color=colors["close"], zorder=6)
        ax.scatter(last, r["hold_px"], marker="s", s=49, color=colors["second"], zorder=6)
        event = pd.Timestamp(r["contact_ns"], tz="UTC").strftime("%d.%m.%Y %H:%M:%S")
        cause = "Достигнут второй POI" if row.end_cause == "NEXT_ZONE" else "Сработала перенесённая защита"
        side_name = "SHORT · ask" if r["side"] < 0 else "LONG · bid"
        ax.set_title(f"{cause}\n{event} UTC  ·  {side_name}", loc="left", fontsize=11, fontweight="bold")
        ax.set_title(f"Закрыть {r['close_cash']:+.1f}   |   Держать {r['hold_cash']:+.1f} USD", loc="right", fontsize=10)
        ax.set_ylabel("Цена, USD/oz")
        ax.set_xlabel("Секунды от касания первого POI")
        ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        ax.grid(axis="y", alpha=.14)
        ax.spines[["top", "right"]].set_visible(False)
    legend = [Line2D([], [], color=colors[k], ls=ls, label=lbl) for k, ls, lbl in
              (("first","--","Первый POI"),("second","--","Второй POI"),("stop",":","Перенесённая защита"))]
    legend += [Line2D([], [], ls="", marker=m, color=colors[k], markerfacecolor=fill, label=lbl)
               for k, m, fill, lbl in (("quote","o","white","Касание"),("close","D",colors["close"],"Закрытие сразу"),
                                        ("second","s",colors["second"],"Выход при удержании"))]
    fig.legend(handles=legend, loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle("Что меняет удержание позиции после касания POI", fontweight="bold", fontsize=16)
    fig.savefig(OUT / "contact_cases.png", dpi=165)
    plt.close(fig)
    (OUT / "contact_cases.json").write_text(json.dumps(dict(
        selection="Post-outcome examples nearest within-cause median hold_cash minus close_cash. Ties by candidate_id.",
        cases=receipts), indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    run()
