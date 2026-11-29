"""Replay two archived controllers and intervene on inputs at each weekly checkpoint."""
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "research_results/gc_weekly_sequence_20261124"
SOURCE = RUN / "action_gradient"
OUT = ROOT / "research_results/trader_learning_study/controller"
sys.path.insert(0, str(SOURCE))
import train as original


def groups(names):
    result = {}
    for group, prefix in [("mechanic", "m_"), ("local_state", "x_"),
                          ("landmarks", "o_"), ("clock", "c_")]:
        indices = [i for i, value in enumerate(names) if value.startswith(prefix)]
        result[group] = indices + [len(names) + i for i in indices]
    result["break_forecast"] = [2 * len(names), 2 * len(names) + 1]
    result["brick_history"] = []
    assert sorted(i for cols in result.values() for i in cols) == list(range(2 * len(names) + 2))
    return result


def historical_donors(meta):
    # Use a completed *prior* day's snapshots. Select only within the same Renko scale.
    # Re-use the same draws in both controller seeds.
    rng = np.random.default_rng(32101)
    donor = np.full(len(meta), -1)
    previous = {}
    for (_, scale), block in meta.groupby(["date", "scale"], sort=True):
        indices = block.index.to_numpy()
        if scale in previous:
            donor[indices] = rng.choice(previous[scale], size=len(indices))
        previous[scale] = indices
    valid = donor >= 0
    assert (meta.signal_ns.to_numpy()[donor[valid]] < meta.signal_ns.to_numpy()[valid]).all()
    return donor


def intervention(net, market, indices, donors, columns):
    history = market.seq[indices]
    state = market.context[indices]
    if columns:
        state[:, columns] = market.context[donors][:, columns]
    else:
        history = market.seq[donors]
    return net(history, state).detach().numpy()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    market = original.Market()
    names = json.loads((RUN / "data/schema.json").read_text())["static_names"]
    families = groups(names)
    donor = historical_donors(market.meta)
    ledger = pd.read_parquet(RUN / "evaluation/ledger.parquet").set_index("origin_id", verify_integrity=True)
    weekly, weight_rows, receipts = [], [], []
    baseline_forecast = original.forecast
    for variant in ["direct50", "direct50_seed2"]:
        archived = SOURCE / "models" / variant
        forecasts = pd.read_parquet(archived / "predictions.parquet").set_index("origin_id", verify_integrity=True)
        state_file = archived / "final.pt"
        final = torch.load(state_file, map_location="cpu", weights_only=True)
        for group, columns in families.items():
            block = (final["context.0.weight"][:, columns] if columns
                     else final["sequence.weight_ih_l0"])
            weight_rows.append(dict(variant=variant, group=group, parameters=block.numel(),
                                    input_weight_rms=float(block.square().mean().sqrt())))
        max_error = 0.

        @torch.inference_mode()
        def inspect(net, market, current, mode):
            nonlocal max_error
            predictions = baseline_forecast(net, market, current, mode)
            if market.ids[current[0]] not in forecasts.index:  # initial historical warm-up
                return predictions
            ids = market.ids[current]
            p = forecasts.loc[ids]
            error = np.abs(predictions[:, 0] - p.score.to_numpy()).max()
            max_error = max(max_error, float(error))
            np.testing.assert_allclose(predictions[:, 0], p.score, rtol=1e-5, atol=2e-6)
            np.testing.assert_array_equal(predictions[:, 1], p.direction)
            assert (donor[current] >= 0).all() and p.fold.nunique() == 1
            book = ledger.loc[ids]
            common = book.common.to_numpy() & book.follow.notna().to_numpy() & book.opp.notna().to_numpy()
            for group, columns in families.items():
                raw = intervention(net, market, current, donor[current], columns)
                take = raw[:, 0] >= p.threshold50.to_numpy()
                side = np.where(raw[:, 1] >= 0, 1, -1)
                base_take = p.action50.to_numpy() != 0
                new_money = np.where(take, np.where(side == 1, book.follow, book.opp), 0.)
                old_money = np.select([p.action50 == 1, p.action50 == -1], [book.follow, book.opp])
                weekly.append(dict(variant=variant, week=p.fold.iloc[0], group=group,
                                   rows=len(p), paired_slots=int(common.sum()),
                                   take_flips=int((take != base_take).sum()),
                                   side_flips=int((side != p.direction.to_numpy()).sum()),
                                   shift_abs_logit=float(np.abs(raw[:, 0] - predictions[:, 0]).sum()),
                                   base_cash=old_money[common].sum(), changed_cash=new_money[common].sum()))
            return predictions

        with TemporaryDirectory(dir=OUT) as tmp, patch.object(original, "forecast", inspect):
            original.run(variant, market, folder=Path(tmp))
            rebuilt = torch.load(Path(tmp) / variant / "final.pt", weights_only=True)
            assert final.keys() == rebuilt.keys()
            for key in final:
                torch.testing.assert_close(final[key], rebuilt[key], rtol=0, atol=0)
        receipts.append(dict(variant=variant, max_forecast_abs_error=max_error,
                             checkpoint_sha256=hashlib.sha256(state_file.read_bytes()).hexdigest(),
                             exact_final_weights=True, weeks=forecasts.fold.nunique(), origins=len(forecasts)))
    detail = pd.DataFrame(weekly)
    totals = detail.groupby(["variant", "group"], as_index=False).sum(numeric_only=True)
    assert (totals.rows == 44200).all() and (totals.paired_slots == 20974).all()
    totals["take_flip_pct"] = 100 * totals.take_flips / totals.rows
    totals["side_flip_pct"] = 100 * totals.side_flips / totals.rows
    totals["cash_difference"] = totals.changed_cash - totals.base_cash
    detail.to_csv(OUT / "weekly.csv", index=False)
    totals.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(weight_rows).to_csv(OUT / "input_weights.csv", index=False)
    (OUT / "verification.json").write_text(json.dumps(receipts, indent=2))
    print(totals[["variant", "group", "take_flip_pct", "side_flip_pct", "cash_difference"]].to_string(index=False))


if __name__ == "__main__":
    main()
