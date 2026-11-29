"""Backdate the original training boundary, including its four fitted external features."""
import argparse
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd

from .legacy import RESULT, SCRATCH
from .legacy_gc import upstream
from .weekly import scores


def recalibrate(data, cutoff, family=None):
    suffix=("_"+family) if family else ""
    origin = pd.Timestamp(cutoff, unit="ms", tz="UTC")
    tag = "" if origin == pd.Timestamp("2022-01-03", tz="UTC") else "_"+origin.strftime("%Y%m%d")
    path = SCRATCH / ("early_reaction_"+str(origin.year)+tag+suffix+".npy")
    receipt = RESULT / ("early_market_receipt"+tag+suffix+".json")
    if path.is_file() and receipt.is_file():
        assert json.loads(receipt.read_text())["cutoff"] == cutoff
        data.X = np.load(path, mmap_mode="r")
        return
    x = data.X
    names = data.manifest["feature_names"]
    y_col = names.index("price_return6_atr")
    f_cols = [names.index(f"external_{fam}_return6") for fam in ("fx", "metals", "equity", "energy")]
    beta_cols = [[names.index(f"external_{prefix}_{fam}_return6_atr")
                  for prefix in ("expected", "residual")] for fam in ("all", "nonmetal")]
    raw_phase = np.load(SCRATCH / "shared/cache/phase.npy", mmap_mode="r")
    ix = np.flatnonzero((data.time < cutoff) & (raw_phase > 0))
    factors = np.asarray(x[np.ix_(ix, f_cols)], float)
    y = np.asarray(x[ix, y_col], float)
    good = np.isfinite(y) & np.isfinite(factors).all(axis=1)
    assert good.sum() > 100
    xs, ys = factors[good], y[good]
    cal = []
    for cols in ([0, 1, 2, 3], [0, 2, 3]):
        design = np.column_stack([np.ones(len(xs)), xs[:, cols]])
        beta = np.linalg.solve(design.T @ design + np.diag([0.] + [10.]*len(cols)), design.T @ ys)
        cal.append((cols, beta))
    fresh = np.lib.format.open_memmap(path, "w+", dtype=x.dtype, shape=x.shape)
    changed = [0, 0]
    for i in range(0, len(x), 16384):
        s = slice(i, i + 16384)
        raw = np.array(x[s], copy=True)
        for k, (cols, beta) in enumerate(cal):
            f = np.asarray(raw[:, np.array(f_cols)[cols]], float)
            z = beta[0] + f @ beta[1:]
            changed[k] += int(np.sum(np.isfinite(z) & (np.abs(raw[:, beta_cols[k][0]] - z) > 1e-6)))
            raw[:, beta_cols[k][0]] = z
            raw[:, beta_cols[k][1]] = raw[:, y_col] - z
        fresh[s] = raw
    fresh.flush()
    del fresh
    data.X = np.load(path, mmap_mode="r")
    receipt.write_text(json.dumps(dict(cutoff=cutoff, latest=int(data.time[ix[good]].max()),
                                       fit_rows=int(good.sum()), beta=[b.tolist() for _, b in cal],
                                       changed_predictions=changed, tuple_columns=beta_cols), indent=2))


def study(data, cost, seed, stop, prefix="early2022", origin="2022-01-03", last="2024-12-30"):
    import torch
    from poi_strategy.config import Config
    from poi_strategy.learner import ActionValue, embeddings, fit, fit_normalizer, head_arrays
    from poi_strategy.replay import run_replay
    from poi_strategy.pipeline import week_windows
    from .legacy_turnover import replay as replay_margin

    tag = f"{prefix}_seed{seed}_oneway{cost:g}"
    save = RESULT / tag
    save.mkdir(exist_ok=True)
    if (save / "scores.csv").exists():
        return
    cfg = Config(train_end=origin+"T00:00:00Z", seed=seed, cost_per_fill_oz=cost)
    cutoff = pd.Timestamp(cfg.train_end).value // 1000000
    end = pd.Timestamp(last, tz="UTC").value // 1000000
    initial = data.train_indices(cutoff)
    norm = fit_normalizer(data, initial, save)
    names = data.manifest["feature_names"]
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    adaptive = ActionValue(names, range(len(names)), data.manifest["ordered_visit_features"], *norm).to(device)
    frozen = ActionValue(names, range(len(names)), data.manifest["ordered_visit_features"], *norm).to(device)
    # Target-network clones and supervised samples are deterministic for a fixed origin.
    def progress(stage, **rec):
        if stage == "training" and rec["model"] == "initial":
            print(tag, "initial", rec["iteration"], flush=True)
    initial_path = save / "initial.pt"
    if initial_path.exists():
        adaptive.load_state_dict(torch.load(initial_path, weights_only=True, map_location=device))
    else:
        initial_receipt = fit(adaptive, data, initial, cfg, cfg.initial_iterations,
                              cutoff, progress, "initial")
        torch.save(adaptive.state_dict(), initial_path)
        (save / "initial_receipt.json").write_text(json.dumps(initial_receipt, indent=2))
    frozen.load_state_dict(adaptive.state_dict())
    states = {policy: (cfg.initial_equity, 0) for policy in
              ("weekly", "frozen", "always_long", "always_short", "rt045_parent", "rt045_margin1")}
    records = []
    completed = 0
    checkpoint = save / "checkpoint_v2.pt"
    if checkpoint.exists():
        old = torch.load(checkpoint, weights_only=False, map_location="cpu")
        adaptive.load_state_dict(old["adaptive"])
        states, records, completed = old["states"], old["rows"], old["completed"]
    windows = list(week_windows(cfg.train_end, end - 1))
    for week, (start, finish) in enumerate(windows):
        if week < completed:
            continue
        if datetime.now(timezone.utc) >= stop:
            break
        ids = np.flatnonzero((data.time >= start) & (data.time < finish) & data.valid & data.train_candidate)
        if not len(ids):
            continue
        latest = int(data.label_known[initial].max())
        if week:
            prior = data.train_indices(start)
            cut = start - cfg.replay_history_weeks * 7 * 86400000
            short = prior[data.time[prior] >= cut]
            older = prior[data.time[prior] < cut]
            rng = np.random.default_rng(cfg.seed + week)
            recent = np.unique(np.r_[short, rng.choice(older, min(len(older), cfg.rehearsal_rows), replace=False)])
            latest = int(data.label_known[recent].max())
            fit(adaptive, data, recent, cfg, cfg.weekly_iterations, start, progress, "update")
        assert latest < start
        tensors = {key: (embeddings(m, data, ids), head_arrays(m))
                   for key, m in (("weekly", adaptive), ("frozen", frozen))}
        args = tuple(np.asarray(arr[ids]) for arr in (data.close, data.fill, data.next_close,
            data.fill_contiguous, data.eligible, data.phase, data.mechanical_side))
        day = pd.to_datetime(data.time[ids], unit="ms").normalize()
        for policy in states:
            mode = {"always_long": 1, "always_short": 2}.get(policy, 0)
            enc, head = tensors["weekly" if policy == "weekly" or policy.startswith("rt045") else "frozen"]
            eq, pos = states[policy]
            if policy.startswith("rt045"):
                eq, pos, pnl, opened, _, _ = replay_margin(enc,*args[:-1],*head,eq,pos,
                    cfg.initial_equity,.225,cfg.minimum_equity,cfg.max_leverage,cfg.reward_scale,
                    float(policy=="rt045_margin1"),False)
            else:
                trace, eq, pos = run_replay(enc, *args, *head, eq, pos, cfg.initial_equity,
                                            1., cost, cfg.max_leverage, cfg.minimum_equity, mode)
                pnl,opened=trace[:,7],(trace[:,1]!=0) & (trace[:,1]!=trace[:,2])
            states[policy] = eq, pos
            table = pd.DataFrame(dict(day=day, net=pnl,entries=opened))
            for date, group in table.groupby("day", sort=False):
                records.append(dict(day=str(date.date()), policy=policy, net=group.net.sum(),
                                    entries=group.entries.sum(), clock=int(start), latest=latest))
        completed = week + 1
        if completed % 4 == 0 or completed == len(windows):
            print(tag, completed, "/", len(windows), flush=True)
            tmp = save / "next.partial"
            torch.save(dict(adaptive=adaptive.state_dict(), states=states, rows=records,
                            completed=completed), tmp)
            tmp.replace(checkpoint)
            pd.DataFrame(records).to_csv(save / "daily.csv", index=False)
    end_ok = completed == len(windows)
    name = "scores.csv" if end_ok else "partial_scores.csv"
    table = pd.DataFrame(records)
    if len(table):
        summary = []
        for policy, group in table.groupby("policy"):
            group = group.set_index("day")
            group.index = pd.to_datetime(group.index)
            for period, subset in [("all", group)] + list(group.groupby(group.index.year)):
                summary.append(dict(policy=policy, period=period, first=group.index.min().date(),
                                    last=group.index.max().date(), **scores(subset.net, subset.entries)))
        pd.DataFrame(summary).to_csv(save / name, index=False)
    (save / "status.json").write_text(json.dumps(dict(completed=completed, planned=len(windows),
                                                      all_done=end_ok), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--until", required=True)
    args = parser.parse_args()
    deadline = datetime.fromisoformat(args.until)
    dataset = upstream()
    recalibrate(dataset, pd.Timestamp("2022-01-03", tz="UTC").value // 1000000)
    for fee in (.225, .1):
        if datetime.now(timezone.utc) < deadline:
            study(dataset, fee, 31, deadline)
