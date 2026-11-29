"""Deterministic blinded two-sided post-stop review. Render outcomes only after sealing."""
import argparse
import hashlib
import json
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.poi_persistence.replay import OUT as PREVIOUS, native, bracket
from experiments.poi_range_ssl.charts import BLUE, GOLD, GREEN, RED, set_style
from experiments.poi_range_ssl.data import OUT as RANGE
from experiments.poi_route_risk.prepare import CACHE, NS

DEST = Path("research_results/poi_stop_evidence/review")
ARMS = {"repeat": "signal_same_1", "flip": "signal_flip_1"}


def select():
    paths = pd.read_parquet(PREVIOUS / "paths.parquet",
                            filters=[("latency_ms", "==", 100), ("rule", "in", list(ARMS.values()))])
    paths = paths[paths.eligible & paths.signal.isin(["reclaim", "acceptance"])
                  & paths.date.between("2026-07-06", "2026-08-30")]
    prior = ["research_results/poi_atlas/review/market.json", PREVIOUS / "review/receipts.json"]
    exclude = {row["episode_id"] for name in prior for row in json.loads(Path(name).read_text())}
    paths = paths[~paths.episode_id.isin(exclude)]
    original = pd.read_parquet(RANGE / "fills.parquet", columns=["episode_id", "seg", "support_end_ns"],
                               filters=[("latency_ms", "==", 100)])
    rows = paths[paths.rule.eq(ARMS["repeat"])].merge(original, on="episode_id", validate="one_to_one")
    flip = paths[paths.rule.eq(ARMS["flip"])].set_index("episode_id")
    rows["diff"] = (rows.episode_id.map(flip.incremental_pnl) - rows.incremental_pnl) / rows.risk
    rows["same_pair"] = False
    for date, group in rows.groupby("date"):
        grid = pd.read_parquet(CACHE / date / "seconds.parquet", columns=["t", "bid", "ask"]).set_index("t")
        for r in group.itertuples():
            second = grid.loc[r.decision_ns + np.array([-2, -1, 0])*NS]
            rows.loc[r.Index, "same_pair"] = second.nunique().eq(1).all()
    picks = []

    def add(candidates, criterion, column, descending=False):
        candidates = candidates[~candidates.episode_id.isin([r.episode_id for r in picks])]
        if len(candidates):
            entry = candidates.sort_values([column, "decision_ns"], ascending=[not descending, True]).iloc[0].copy()
            entry["criterion"] = criterion
            picks.append(entry)

    add(rows[rows.same_pair], "identical_three_BBO", "decision_ns")
    add(rows[rows.signal.eq("reclaim")], "reclaim", "decision_ns")
    add(rows, "best_flip_minus_repeat", "diff", True)
    add(rows, "worst_flip_minus_repeat", "diff")
    median = rows[rows.side.eq(-picks[0].side)].copy()
    median["gap"] = (median["diff"]-median["diff"].median()).abs()
    add(median, "opposite_side_median", "gap")
    add(rows[rows["diff"].isna()], "unknown_branch", "decision_ns")
    ordered = sorted(picks, key=lambda r: hashlib.sha256(("stop-bbo-v1/"+r.episode_id).encode()).hexdigest())
    return [(f"s{i+1:02d}", r, flip.loc[r.episode_id]) for i, r in enumerate(ordered)]


def steps(ax, book, segment, seg, start, end, origin):
    ix0 = max(0, int(book.t.searchsorted(start, "right")) - 1)
    ix1 = int(book.t.searchsorted(end, "right"))
    idx = np.arange(ix0, ix1)
    assert len(idx) and book.t[ix0] <= start
    x = (np.r_[start, book.t[idx[1:]], end] - origin) / NS
    for price, color, label in [(book.bid, BLUE, "Bid"), (book.ask, RED, "Ask")]:
        y = np.where(segment[idx] == seg, price[idx], np.nan)
        ax.step(x, np.r_[y, y[-1]], where="post", color=color, lw=1.05, label=label)
    ax.set_xlim(x[0], x[-1])
    ax.ticklabel_format(axis="y", useOffset=False, style="plain")
    ax.set_ylabel("GC, USD/oz")
    ax.grid(axis="y", alpha=.18)


def audit_arm(row, book, seg, segment, support_end):
    receipt = dict(side=int(row.action_side), reason=row.reason, qty=int(row.qty),
                   incremental=float(row.incremental_pnl) if np.isfinite(row.incremental_pnl) else None)
    receipt["budget_after_stop"] = float(row.budget+row.initial_pnl)
    if row.reason == "entry_support":
        i = int(book.t.searchsorted(row.decision_ns+100_000_000))
        if i < len(book.t) and segment[i] == seg and book.t[i] <= support_end:
            receipt["next_publication_ms"] = (int(book.t[i])-row.decision_ns)/1e6
            assert receipt["next_publication_ms"] > 1000
    if row.reason == "budget":
        assert receipt["budget_after_stop"] < row.risk-1e-8
    checks = [("initial_stop_fill", row.initial_end_ns, row.initial_exit_px, -row.side)]
    if row.qty > 0:
        checks += [("entry", row.entry_ns, row.entry_px, row.action_side),
                   ("exit", row.action_exit_ns, row.exit_px, -row.action_side)]
    for name, stamp, price, side in checks:
        if stamp <= 0 or not np.isfinite(price):
            continue
        i = int(book.t.searchsorted(stamp))
        p, size = book.touch(side)
        assert book.t[i] == stamp and segment[i] == seg and stamp <= support_end
        assert abs(p[i] - price) < 1e-8 and size[i] >= 1
        receipt[name] = dict(time_ns=int(stamp), price=float(p[i]), size=int(size[i]), side=int(side))
    if row.entry_ns > 0 and row.qty > 0:
        k = int(book.t.searchsorted(row.decision_ns + 100_000_000))
        assert book.t[k] == row.entry_ns
        receipt["entry_delay_ms"] = (row.entry_ns - row.decision_ns) / 1e6
        if np.isfinite(row.incremental_pnl):
            assert abs(row.incremental_pnl - row.qty*row.action_side*(row.exit_px-row.entry_px)) < 1e-8
            mark, _ = book.touch(-row.action_side)
            end = book.t.searchsorted(min(row.visit_ns+301*NS, support_end), "right")
            reason, trigger, k, px = bracket(book.t[:end], mark[:end], row.entry_ns+100_000_000,
                                              row.trigger_px, row.goal_px, row.action_side,
                                              row.visit_ns+300*NS, 100_000_000)
            assert (reason, int(book.t[k]), px) == (row.reason, row.action_exit_ns, row.exit_px)
            receipt["trigger_delay_ms"] = (row.action_exit_ns - trigger) / 1e6
    return receipt


def render(case, row, other, source, phase):
    book, segment = native(source)
    cut, stop = int(row.decision_ns), int(row.initial_end_ns)
    before = int(book.t.searchsorted(stop))
    last = int(book.t.searchsorted(cut, "right"))-1
    assert book.t[before] == stop and (segment[before:last+1] == row.seg).all()
    pairs = np.column_stack((book.bid[before:last+1], book.ask[before:last+1]))
    changes = int(np.any(pairs[1:] != pairs[:-1], axis=1).sum())
    grid = cut + np.array([-2, -1, 0])*NS
    at = book.t.searchsorted(grid, "right")-1
    assert stop < grid[0] and (segment[at] == row.seg).all()
    sec = (cut % (86400*NS)) / NS
    rec = dict(case_id=case, date=row.date, decision_second=sec, stop_ns=stop, decision_ns=cut,
               original_side=int(row.side), wall=row.paid, risk=row.risk, segment=int(row.seg),
               changes=changes, groups=last-before, age_s=(cut-book.t[last])/NS,
               sampled_bbo=np.column_stack((book.bid[at], book.ask[at])).tolist())
    fig, axes = plt.subplots(2, 1, figsize=(10.1, 6.45), layout="constrained")
    fig.suptitle(f"{case.upper()}    {row.date}    {pd.Timestamp(cut,tz='UTC'):%H:%M:%S} UTC", weight="bold")
    side = "лонг" if row.side == 1 else "шорт"
    prefix = phase == "prefix"
    starts = [min(stop-8*NS, cut-25*NS), stop] if prefix else [stop, stop]
    end = min(row.visit_ns+300*NS, row.support_end_ns, max(cut+45*NS, row.exit_ns+2*NS, other.exit_ns+2*NS))
    ends = [cut, cut] if prefix else [min(end, cut+15*NS), end]
    for i, (ax, left, right) in enumerate(zip(axes, starts, ends)):
        steps(ax, book, segment, row.seg, left, right, cut)
        ax.axhline(row.paid, ls="--", lw=1.2, color=GREEN, label="Стенка первого входа")
        ax.axvline((stop-cut)/NS, ls=":", color="#343235", label="Первый стоп исполнен")
        ax.scatter((stop-cut)/NS, row.initial_exit_px, marker="x", s=45, color="#343235", zorder=6)
        ax.axvline(0, lw=.8, ls=":", color=GOLD, label="Решение")
        if prefix:
            ax.scatter((grid-cut)/NS, (book.bid[at]+book.ask[at])/2, s=30, color=GOLD,
                       label="Три секундных отсчёта", zorder=5)
        else:
            for arm, branch, color, marker in [("Повтор", row, BLUE, "^"), ("Разворот", other, RED, "v")]:
                if branch.qty > 0 and branch.entry_ns <= right:
                    ax.scatter((branch.entry_ns-cut)/NS, branch.entry_px, color=color, marker=marker,
                               s=54, label=arm, zorder=5)
                if branch.action_exit_ns > 0 and branch.action_exit_ns <= right:
                    ax.scatter((branch.action_exit_ns-cut)/NS, branch.exit_px, color=color,
                               marker="X", s=64, zorder=5)
        ax.legend(loc="best", ncol=3, fontsize=7)
    axes[0].set_title(f"Исходный {side} от {row.paid:.2f} закрыт по {row.initial_exit_px:.2f}    ·    "
                      f"R = {row.risk:.2f} USD/oz    ·    на решении {book.bid[last]:.2f} / {book.ask[last]:.2f}",
                      loc="left", fontsize=10)
    if prefix:
        axes[1].set_title(f"От исполнения стопа прошло {(cut-stop)/NS:.3f} с    ·    {last-before} новых публикаций    ·    "
                          f"{changes} изменений пары bid/ask", loc="left", fontsize=10)
    else:
        def result(branch):
            if not np.isfinite(branch.incremental_pnl):
                return "UNKNOWN"
            return f"{branch.incremental_pnl:+.2f}"
        axes[1].set_title(f"Повтор {result(row)}    ·    разворот {result(other)}    ·    ожидание 0,00 USD/oz"
                          "    ·    X — закрытие", loc="left", fontsize=10)
        rec.update(criterion=row.criterion, episode_id=row.episode_id,
                   repeat=audit_arm(row, book, row.seg, segment, row.support_end_ns),
                   flip=audit_arm(other, book, row.seg, segment, row.support_end_ns))
    axes[1].set_xlabel("Секунды относительно решения")
    fig.savefig(DEST / phase / f"{case}.png", dpi=108)
    plt.close(fig)
    return rec


def main(phase):
    if phase == "report":
        publish()
        return
    if (phase == "outcome") != (DEST / "blind_review.json").exists():
        raise ValueError("Outcome requires a sealed review; preserve existing prefixes")
    (DEST / phase).mkdir(parents=True, exist_ok=True)
    sources = {r["date"]:r for r in json.loads((CACHE.parent / "sources.json").read_text())}
    set_style()
    records = [render(case, row, other, sources[row.date], phase) for case, row, other in select()]
    (DEST / f"{phase}_cases.json").write_text(json.dumps({"cases": records}, indent=2), encoding="utf8")


def publish():
    blind = json.loads((DEST / "blind_review.json").read_text(encoding="utf8"))["cases"]
    revealed = json.loads((DEST / "outcome_review.json").read_text(encoding="utf8"))
    assert hashlib.sha256((DEST / "blind_review.json").read_bytes()).hexdigest() == revealed["blind_sha256"]
    evidence = json.loads((DEST / "outcome_cases.json").read_text(encoding="utf8"))["cases"]
    decisions = pd.read_parquet(DEST.parent / "choices.parquet",
                                filters=[("policy", "in", ["archive", "post", "combined"])])
    decisions = decisions.set_index(["episode_id", "policy"], verify_integrity=True)
    page = """<!DOCTYPE html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>После исполнения стопа</title><style>*{box-sizing:border-box}body{margin:0;color:#1b3233;background:#faf9f4;
font:16px/1.55 'Segoe UI',sans-serif}main{max-width:960px;padding:20px clamp(14px,4vw,48px) 55px;margin:auto}
h1,h2{font-family:Georgia,serif;line-height:1.17}article{border-top:1px solid #b7c6bf;margin:28px 0 0;padding-top:8px}
img{max-width:100%;height:auto;display:block}a,summary{color:#105c55}summary{cursor:pointer;padding:8px 0;font-weight:600}
details{margin:10px 0;border-top:1px solid #c9d4cd}p{margin:7px 0 13px}figcaption{color:#425758}figure{margin:8px 0}
</style><main><h1>Первые секунды после стопа</h1><p>Шесть моментов у стенки исходного входа. Верхний график показывает недавний контекст, нижний увеличивает только время после исполнения стопа. Цветные ступени соответствуют реально опубликованным bid и ask. Исходы каждой попытки и дальнейшая траектория открываются по желанию.</p>
<p>В момент каждого решения исходная позиция уже закрыта. Обе альтернативы используют один контракт, стоп в одну единицу R, цель 2R и задержку 100 мс. Цена берётся с исполнимой стороны книги. Общий бюджет серии 3R; при отсутствии подходящей котировки для обязательного исполнения результат неизвестен. Дополнительная комиссия равна нулю.</p>"""
    for b, o, e in zip(blind, revealed["cases"], evidence, strict=True):
        case = b["case_id"]
        assert case == o["case_id"] == e["case_id"]
        choice = {"ENTER":"Вход", "WAIT":"Ожидание", "UNKNOWN":"Недостаточно данных"}[b["action"]]
        side = {"LONG":"лонг", "SHORT":"шорт"}[b["side"]]
        page += f'<article id="{case}"><h2>{case.upper()} · {e["date"]} · {pd.Timestamp(e["decision_ns"],tz="UTC"):%H:%M:%S} UTC</h2>'
        page += f'<a href="prefix/{case}.png"><img loading="lazy" src="prefix/{case}.png" alt="Нативная пара до решения {case}"></a>'
        page += f'<details><summary>Чтение до раскрытия</summary><p><b>{choice} · {side}.</b> {escape(b["observations"][0])} {escape(b["expectation"])}</p><p>{escape(b["invalidation"])}</p></details>'
        page += f'<details><summary>Раскрыть дальнейший путь и исполнение</summary><a href="outcome/{case}.png"><img loading="lazy" src="outcome/{case}.png" alt="Дальнейший путь после решения {case}"></a><p>{escape(o["observed_outcome"])}</p><p>{escape(o["execution_check"])}</p><p>{escape(o["blind_judgment_audit"])}</p>'
        for key, title in [("post","Модель по данным после стопа"), ("combined","Совместная модель")]:
            decision = decisions.loc[(e["episode_id"], key), :]
            action = {-1:"разворот", 0:"ожидание", 1:"повтор"}[decision.choice]
            page += f'<p><b>{title}</b> оценила повтор в {decision.score_same_r:+.2f}R, разворот в {decision.score_flip_r:+.2f}R. Выбор — {action}.</p>'
        page += '</details></article>'
    page += '<p><a href="blind_review.json">Запечатанные решения</a> · <a href="outcome_review.json">Разбор после раскрытия</a> · <a href="outcome_cases.json">Исполнения и критерии отбора</a></p></main></html>'
    (DEST / "index.html").write_text(page, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prefix", "outcome", "report"])
    main(parser.parse_args().phase)
