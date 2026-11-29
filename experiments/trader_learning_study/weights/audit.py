"""Inspect restored GRU weights, functional dependence and downstream frozen probes."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiments.poi_range_ssl.data import CHANNELS, CONTEXT, EVENTS, HORIZONS, OUT
from experiments.poi_range_ssl.evaluate import score
from experiments.poi_range_ssl.learn import Predictor, SEEDS, monotone_excursion, predict, transform

RESULT = Path("research_results/trader_learning_study/weights")
BASE = ["side", "risk", "spread", "dist", "minute", "move", "slow_move", "vwap", "eff", "range300"]
GROUPS = {
    "price_path": (CHANNELS[:5], ["x_move60", "x_move300", "x_eff60", "x_eff300", "x_near60"]),
    "range": (["log_scale"], ["x_range60", "x_range300"]),
    "vwap": (CHANNELS[6:11], [c for c in CONTEXT if "vwap" in c]),
    "volume_spread": (["spread", "log_volume300"], ["x_spread", "x_volume300"]),
    "clock": (CHANNELS[-2:], ["x_minutes_from_london"]),
    "parent": ([], ["x_risk", "side"]),
    "historical_levels": ([], [c for c in CONTEXT if c.startswith(("x_b_", "x_r5", "x_r1", "x_r2", "x_prior"))]),
}


def interval(delta, days):
    totals = pd.DataFrame({"v": delta, "d": days}).groupby("d").v.agg(["sum", "count"])
    sampler = np.random.default_rng(714)
    draws = sampler.integers(0, len(totals), (3000, len(totals)))
    boot = totals["sum"].to_numpy()[draws].sum(1) / totals["count"].to_numpy()[draws].sum(1)
    return tuple(np.quantile(boot, [.025, .975]))


def distributions(models, seq, ctx):
    predictions = [predict(net, seq, ctx) for net in models]
    levels, events = [[np.mean(arr, axis=0) for arr in zip(*(p[k] for p in predictions))] for k in (0, 1)]
    levels[1:] = [monotone_excursion(table, levels[0], j == 1) for j, table in enumerate(levels[1:], 1)]
    arrays = {"L" + str(j): p for j, p in enumerate(levels)}
    arrays.update({"E" + str(j): p for j, p in enumerate(events)})
    return arrays


def audit_ablation(models, seq, ctx, meta, future, answers):
    full = distributions(models, seq, ctx)
    with np.load(OUT / "probabilities.npz") as archived:
        error = max(float(np.abs(p - archived["ssl_" + key]).max()) for key, p in full.items())
    if error > 1e-5:
        raise ValueError(f"Archived probability mismatch {error}")
    mask = meta.split.eq("test").to_numpy()
    dates = meta.date.to_numpy()
    tasks = [(name, f"E{j}", None, answers["events"][:, j]) for j, name in enumerate(EVENTS)]
    for name, key, j, h in (("visit_up_5m", "L1", 1, 5), ("visit_down_5m", "L2", 2, 5),
                            ("endpoint_90m", "L0", 0, 90)):
        i = HORIZONS.index(h)
        tasks.append((name, key, i, answers["levels"][:, i, j]))
    rows = []
    for group, (channels, fields) in GROUPS.items():
        x, c = seq.clone(), ctx.clone()
        x[:, :, [CHANNELS.index(s) for s in channels]] = 0.
        c[:, [CONTEXT.index(s) for s in fields]] = 0.
        ablated = distributions(models, x, c)
        for name, key, h, target in tasks:
            truth = target[future]
            valid = mask & (truth >= 0)
            p, q = full[key], ablated[key]
            if h is not None:
                p, q = p[:, h], q[:, h]
            kind = "event" if h is None else "level"
            orig = score(truth[valid], p[valid], kind)
            changed = score(truth[valid], q[valid], kind)
            lo, hi = interval(changed - orig, dates[valid])
            rows.append(dict(group=group, task=name, n=valid.sum(), loss=orig.mean(),
                             delta=(changed-orig).mean(), lo=lo, hi=hi))
    pd.DataFrame(rows).to_csv(RESULT / "ablations.csv", index=False)
    return error


def matrix_changes(weights, dims):
    rows = []
    for seed in SEEDS:
        torch.manual_seed(seed + 1)
        scratch_init = Predictor(*dims).state_dict()
        torch.manual_seed(seed)
        pre_init = Predictor(*dims).state_dict()
        for arm in ("pre", "frozen", "ssl", "scratch"):
            for name, w in weights[f"{arm}_{seed}"].items():
                base = pre_init[name] if arm == "pre" else scratch_init[name]
                if arm in ("frozen", "ssl") and name.startswith("encoder."):
                    base = weights[f"pre_{seed}"][name]
                delta = (w - base).norm().item()
                if arm == "frozen" and name.startswith("encoder.") and delta != 0:
                    raise ValueError("Frozen encoder has changed")
                rows.append(dict(seed=seed, arm=arm, parameter=name, count=w.numel(),
                                 norm=w.norm().item(), difference=delta,
                                 relative=delta / max(base.norm().item(), 1e-12)))
    pd.DataFrame(rows).to_csv(RESULT / "weights.csv", index=False)


@torch.no_grad()
def read_hidden(net, seq):
    return np.concatenate([net.encoder(chunk)[1][0].numpy() for chunk in seq.split(256)])


def probe(states, paths, meta):
    # The payout and fill fields come exclusively from native 100-ms replay and are labels.
    data = paths.loc[paths.eligible].reset_index(drop=True)
    rows = pd.Index(meta.episode_id).get_indexer(data.episode_id)
    if min(rows) < 0 or not np.array_equal(meta.visit_ns.to_numpy()[rows], data.visit_ns):
        raise ValueError("Source and path keys disagree")
    if data.loc[data.split.eq("cal"), "date"].max() >= data.loc[data.split.eq("test"), "date"].min():
        raise ValueError("Calibration period overlaps evaluation")
    results, predictions = [], []
    for task in ("fill", "win_after_fill"):
        valid = data.filled.ge(0) if task == "fill" else data.filled.eq(1) & data.pnl.notna()
        y = (data.filled.eq(1) if task == "fill" else data.pnl.gt(0)).to_numpy()
        early = (data.split.eq("cal") & valid).to_numpy()
        late = (data.split.eq("test") & valid).to_numpy()
        controls = {}
        geometry = data[BASE].to_numpy()
        for arm in ("geometry", "random", "pre", "scratch", "ssl"):
            probs = []
            for seed in SEEDS:
                x = geometry
                if arm != "geometry":
                    h = states[(arm, seed)][rows]
                    x = np.column_stack([x, h, h * data.side.to_numpy()[:, None]])
                pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                         LogisticRegression(C=.01, max_iter=500))
                pipeline.fit(x[early], y[early])
                probs.append(pipeline.predict_proba(x[late])[:, 1])
            p = np.mean(probs, axis=0)
            pred = data.loc[late, ["episode_id", "date", "visit_ns", "side"]].copy()
            pred = pred.assign(task=task, arm=arm, actual=y[late], probability=p)
            predictions.append(pred)
            loss = (p - y[late]) ** 2
            controls[arm] = loss
            delta = loss - controls["geometry"]
            lo, hi = interval(delta, data.loc[late, "date"])
            results.append(dict(task=task, arm=arm, train=early.sum(), test=late.sum(), n_days=data.loc[late,"date"].nunique(),
                                frequency=y[late].mean(), mean_prediction=p.mean(), auc=roc_auc_score(y[late], p),
                                brier=loss.mean(), delta_brier=delta.mean(), lo=lo, hi=hi))
    pd.DataFrame(results).to_csv(RESULT / "probes.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_parquet(RESULT / "probe_predictions.parquet", index=False)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    RESULT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    weights = torch.load(OUT / "weights.pt", map_location="cpu", weights_only=True)
    historical = json.loads((OUT / "learning.json").read_text(encoding="utf8"))
    if any(sha(OUT / f) != expected for f, expected in historical["input_sha256"].items()):
        raise ValueError("Training source fingerprints differ from the weight manifest")
    assert historical["channels"] == CHANNELS and historical["ctx"] == CONTEXT
    assert historical["event_order"] == list(EVENTS)
    meta = pd.read_parquet(OUT / "origins.parquet")
    future = np.flatnonzero(meta.split.ne("train"))
    late = meta.iloc[future].reset_index(drop=True)
    index = pd.read_parquet(OUT / "forecast_index.parquet")
    np.testing.assert_array_equal(late[["episode_id","visit_ns"]], index[["episode_id","visit_ns"]])
    if meta.loc[meta.split.eq("train"),"date"].max() >= late.date.min():
        raise ValueError("Training dates overlap later dates")
    with np.load(OUT / "visits.npz") as source, np.load(OUT / "scaling.npz") as scale:
        np.testing.assert_array_equal(source["day"], meta.date)
        seq = torch.from_numpy(transform(source["X"][future], (scale["sequence_center"], scale["sequence_scale"])))
        ctx = torch.from_numpy(transform(late[CONTEXT].to_numpy(np.float32), (scale["ctx_center"], scale["ctx_scale"])))
        answers = {s:source[s] for s in ("levels", "events")}
    dims = (seq.shape[-1], ctx.shape[-1])
    matrix_changes(weights, dims)
    nets, states = [], {}
    for seed in SEEDS:
        for arm in ("random", "pre", "scratch", "ssl"):
            torch.manual_seed(seed)
            net = Predictor(*dims).eval()
            if arm != "random":
                net.load_state_dict(weights[f"{arm}_{seed}"])
            states[(arm, seed)] = read_hidden(net, seq)
            if arm == "ssl":
                nets.append(net)
    err = audit_ablation(nets, seq, ctx, late, future, answers)
    paths = pd.read_parquet(OUT / "single_paths.parquet")
    probe(states, paths, late)
    files = ("weights.pt","learning.json","scaling.npz","origins.parquet","visits.npz","probabilities.npz",
             "forecast_index.parquet","single_paths.parquet")
    receipt = dict(inputs={name:sha(OUT / name) for name in files}, max_abs_error=err, seeds=SEEDS,
                   splits=meta.groupby("split").date.agg(["size","min","max","nunique"]).to_dict("index"),
                   ablation_groups=GROUPS, torch_version=str(torch.__version__))
    (RESULT / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf8")
    print(f"Restored {len(late)} forecasts, max absolute deviation {err:.3g}")


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
