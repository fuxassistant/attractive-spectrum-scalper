"""Render a synthetic skipped-POI control using the production BID ledger.

Run from the repository root:
    .venv/Scripts/python.exe -m experiments.poi_interaction_v1.plot_jump_control

The two publications are supported quotes. Their connecting chart segment is
not an observation at intermediate prices. No retest origin or target is made.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.zone_episode_lab.episodes import NS, build_episodes


DEFAULT_OUTPUT = Path("research_results/poi_interaction_v1/visual_review/jump_control.png")


def build_control():
    """Return exactly two valid publications and the unmodified ledger result."""
    start_ns = int(pd.Timestamp("2026-08-24T07:00:00Z").value)
    quotes = pd.DataFrame(
        {
            "available_ns": np.array([start_ns, start_ns + NS], dtype=np.int64),
            "bid_nano": np.array([99_800_000_000, 101_200_000_000], dtype=np.int64),
            "ask_nano": np.array([99_900_000_000, 101_300_000_000], dtype=np.int64),
            "valid": np.array([True, True]),
            "epoch": np.array([1, 1], dtype=np.int64),
            "source_ordinal": np.array([0, 1], dtype=np.int64),
        }
    )
    events, episodes = build_episodes(
        quotes,
        end_ns=start_ns + 2 * NS,
        price_basis="bid",
        symmetric_departure=True,
        bin_ticks=10,
        departure_ticks=10,
        confirmation_seconds=3,
        max_quote_age_seconds=30,
    )
    low = 100 * NS
    cell_events = events.loc[events.zone_low_nano.eq(low)]
    jumps = cell_events.loc[cell_events.event_type.eq("JUMP_OVER")]
    arrivals = cell_events.loc[cell_events.event_type.eq("ARRIVAL")]
    cell_episodes = episodes.loc[episodes.zone_low_nano.eq(low)]
    assert len(quotes) == 2
    assert ((quotes.bid_nano < low) | (quotes.bid_nano >= low + NS)).all()
    assert len(jumps) == 1, "The production ledger must record a skipped cell"
    assert len(arrivals) == 0, "A drawn connecting line must not fabricate ARRIVAL"
    assert cell_episodes.empty, "The skipped POI must not obtain an episode"
    jump = jumps.iloc[0]
    assert int(jump.available_ns) == start_ns + NS
    assert int(jump.source_ordinal) == 1
    assert int(jump.episode_id) == -1
    receipt = {
        "scope": "SYNTHETIC_CONTROL_NOT_MARKET_EVIDENCE",
        "price_basis": "BID",
        "poi_low": 100,
        "poi_high_exclusive": 101,
        "publications": [
            {
                "available_ns": str(int(q.available_ns)),
                "available_utc": pd.Timestamp(q.available_ns, unit="ns", tz="UTC").isoformat(),
                "source_ordinal": int(q.source_ordinal),
                "bid": int(q.bid_nano) / NS,
                "ask": int(q.ask_nano) / NS,
            }
            for q in quotes.itertuples()
        ],
        "crossed_cell_jump_over_count": len(jumps),
        "crossed_cell_arrival_count": len(arrivals),
        "crossed_cell_episode_count": len(cell_episodes),
        "origin_created": False,
        "target_created": False,
        "assertions_passed": True,
        "ledger": "experiments.zone_episode_lab.episodes.build_episodes",
        "note": "The jump is a change of supported published BID. No intermediate-price contact is inferred.",
    }
    return quotes, receipt


def render(output: Path):
    quotes, receipt = build_control()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#30434b",
            "text.color": "#23373f",
            "xtick.color": "#50656c",
            "ytick.color": "#50656c",
            "figure.facecolor": "#f7f8f6",
            "axes.facecolor": "#ffffff",
            "savefig.facecolor": "#f7f8f6",
        }
    )
    fig = plt.figure(figsize=(14, 8), layout=None)
    fig.text(.065, .94, "JUMP_OVER: котировка перескочила ценовой адрес", fontsize=20, weight="bold")
    fig.text(.065, .901, "Синтетический контроль · две поддержанные публикации Bid · проверка определения контакта", color="#64767b", fontsize=11)
    ax = fig.add_axes([.075, .24, .57, .59])
    panel = fig.add_axes([.70, .24, .265, .59])
    panel.axis("off")
    ax.axhspan(100, 101, color="#eedba6", alpha=.57, zorder=0)
    for price in (100, 101):
        ax.axhline(price, color="#b59345", linewidth=1, linestyle=(0, (4, 4)), zorder=1)
    times = (quotes.available_ns.to_numpy() - int(quotes.available_ns.iloc[0])) / NS
    prices = quotes.bid_nano.to_numpy() / NS
    # Post-step holds the latest published quote. The vertical segment denotes
    # a publication change, not traded/observed intermediate price values.
    ax.step([times[0], times[1], 1.72], [prices[0], prices[1], prices[1]],
            where="post", color="#477e98", linewidth=2.0, zorder=3)
    ax.plot([1, 1], [99.8, 101.2], color="#ffffff", linewidth=3.3, zorder=4)
    ax.plot([1, 1], [99.8, 101.2], color="#477e98", linewidth=1.7,
            linestyle=(0, (3, 4)), zorder=5)
    ax.scatter(times, prices, s=92, facecolor="#245974", edgecolor="white", linewidth=1.4, zorder=7)
    ax.annotate("Публикация №0\nBid 99,8", xy=(0, 99.8), xytext=(.06, 99.47),
                fontsize=11, arrowprops={"arrowstyle": "->", "color": "#6c8189"},
                color="#245974", ha="left")
    ax.annotate("Публикация №1\nBid 101,2", xy=(1, 101.2), xytext=(1.24, 101.39),
                fontsize=11, arrowprops={"arrowstyle": "->", "color": "#6c8189"},
                color="#245974", ha="left")
    ax.text(.09, 100.66, "POI: 100 ≤ Bid < 101", color="#84641f", fontsize=12, weight="bold")
    ax.text(.09, 100.48, "Внутри — ни одной публикации", color="#84641f", fontsize=10)
    ax.annotate("Смена котировки\nв момент +1 с", xy=(1, 100.25), xytext=(1.20, 100.10),
                arrowprops={"arrowstyle": "->", "color": "#64767b"},
                fontsize=10, color="#50656c", ha="left")
    ax.set_xlim(-.12, 1.94)
    ax.set_ylim(99.35, 101.7)
    ax.set_xticks([0, .5, 1, 1.5])
    ax.set_xticklabels(["0", "0,5", "1", "1,5"])
    ax.set_yticks([99.5, 100, 100.5, 101, 101.5])
    ax.set_yticklabels(["99,5", "100", "100,5", "101", "101,5"])
    ax.set_xlabel("Секунды от первой публикации", labelpad=12)
    ax.set_ylabel("Опубликованный Bid, $/oz", labelpad=10)
    ax.grid(axis="x", color="#dce3e3", linewidth=.7, alpha=.8)
    ax.spines["bottom"].set_color("#becbce")
    ax.spines["left"].set_color("#becbce")

    panel.text(0, .95, "Результат существующего ledger", fontsize=13, weight="bold", va="top")
    panel.text(0, .86, "Именно для ячейки [100; 101)", fontsize=10, color="#687c80", va="top")
    rows = [("JUMP_OVER", "1", "#245974"), ("ARRIVAL", "0", "#986345"),
            ("Эпизод у этого POI", "0", "#986345")]
    for index, (title, value, color) in enumerate(rows):
        yy = .73 - index * .14
        panel.text(0, yy, title, fontsize=12, va="center")
        panel.text(.94, yy, value, fontsize=22, weight="bold", color=color, ha="right", va="center")
        panel.axhline(yy - .064, color="#dce3e3", linewidth=1)
    panel.text(0, .29, "Нового t0 нет.\nТаргет не создаётся.", fontsize=17, weight="bold", color="#986345", linespacing=1.5, va="top")
    panel.text(0, .08, "Проверено кодом build_episodes\nна двух исходных публикациях BID.", fontsize=10, color="#687c80", linespacing=1.6, va="top")
    fig.text(.075, .125,
             "Две точки — два наблюдения. Пунктирная вертикаль соединяет состояния на графике;\n"
             "она не доказывает касание промежуточных цен. Линейная интерполяция создала бы ложный контакт.",
             fontsize=11, color="#445b63", linespacing=1.6, va="top")
    fig.text(.075, .03,
             "СИНТЕТИКА · Не рыночный пример, не торговый результат. Проверяется только допустимость события открытия.",
             fontsize=10, color="#7a6750")
    fig.savefig(output, dpi=160)
    plt.close(fig)
    output.with_suffix(".json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = render(args.output)
    print(f"PASS JUMP_OVER={result['crossed_cell_jump_over_count']} ARRIVAL=0 episode=0; {args.output}")
