"""Frequency-matched validation placebo for the frozen plan/scale/WAIT selector."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def matched_control(root):
    root = Path(root)
    output = root / "selector" / "matched_control.csv"
    if output.exists():
        raise FileExistsError(output)
    origins = pd.read_parquet(root / "origins.parquet", columns=[
        "date","decision_ns","origin_id","scale_s","eligible","split"])
    origins = origins.loc[origins.split.eq("validation")]
    slots = pd.read_parquet(root / "selector" / "decisions.parquet").query(
        "role == 'adaptive_or_wait'").sort_values("decision_ns").reset_index(drop=True)
    if slots.empty or slots.decision_ns.duplicated().any():
        raise ValueError("Invalid decision grid")
    if (np.diff(slots.decision_ns.to_numpy()) < 720_000_000_000).any():
        raise ValueError("Placebo assumes mutually non-overlapping 12-minute slots")
    eligible = origins[origins.eligible & origins.decision_ns.isin(slots.decision_ns)].copy()
    scales = sorted(origins.scale_s.unique())
    bits = {scale:1 << i for i,scale in enumerate(scales)}
    if eligible.duplicated(["decision_ns","scale_s"]).any():
        raise ValueError("Ambiguous available arm")
    masks = eligible.scale_s.map(bits).groupby(eligible.decision_ns).sum()
    slots["mask"] = slots.decision_ns.map(masks).fillna(0).astype(int)
    slots["block_utc"] = pd.to_datetime(slots.decision_ns,unit="ns",utc=True).dt.hour // 3
    groups = list(slots.groupby(["date","block_utc","mask"],sort=True).indices.values())
    plan = slots.plan_id.fillna(-1).to_numpy(dtype=int)
    scale = slots.origin_id.map(eligible.set_index("origin_id").scale_s).fillna(-1).to_numpy(dtype=int)
    if ((plan < 0) != (scale < 0)).any():
        raise ValueError("Frozen choice does not match available scale")
    identity = np.arange(len(slots))
    # Seal all permutations of joint (plan, scale) actions before reading any outcomes.
    permutations = {0:identity}
    for seed in range(1,201):
        order = identity.copy()
        rng = np.random.default_rng(18000 + seed)
        for ids in groups:
            order[ids] = rng.permutation(ids)
        permutations[seed] = order

    keys = ["origin_id","plan_id"]
    ledger = pd.read_parquet(root / "outcomes.parquet",columns=keys+["status","net"],
        filters=[("origin_id","in",eligible.origin_id.tolist())]).set_index(keys)
    lookup = eligible.set_index(["decision_ns","scale_s"]).origin_id
    rows = []
    for seed, order in permutations.items():
        armed = plan[order] >= 0
        ids = lookup.reindex(pd.MultiIndex.from_arrays([slots.decision_ns[armed],scale[order][armed]]))
        if ids.isna().any():
            raise ValueError("Permutation assigned a scale with no eligible tactic")
        chosen = ledger.reindex(pd.MultiIndex.from_arrays([ids.to_numpy(dtype=int), plan[order][armed]]))
        if chosen.status.isna().any():
            raise ValueError("Missing outcome for available arm")
        payoff = np.zeros(len(slots))
        payoff[armed] = chosen.net.where(chosen.status.eq(1),0.).mask(chosen.status.eq(2)).to_numpy()
        if seed == 0:
            observed = payoff.copy()
        common = np.isfinite(payoff) & np.isfinite(observed)
        rows.append(dict(role="matched_shuffle" if seed else "adaptive_or_wait",seed=seed,
            slots=len(slots),armed=int(armed.sum()),fills=int(chosen.status.eq(1).sum()),
            unknown=int(np.isnan(payoff).sum()),complete=bool(np.isfinite(payoff).all()),
            known_net=float(np.nansum(payoff)),changed_slots=int(((plan[order]!=plan)|(scale[order]!=scale)).sum()),
            matched_known_slots=int(common.sum()),paired_net_model_minus_shuffle=float((observed[common]-payoff[common]).sum())))
    frame = pd.DataFrame(rows)
    others = frame.iloc[1:]
    raw_percentile = float((others.known_net <= frame.known_net.iloc[0]).mean())
    matched_percentile = float((others.paired_net_model_minus_shuffle >= 0).mean())
    frame["model_known_net_percentile_inclusive"] = raw_percentile
    frame["model_common_known_win_or_tie_fraction"] = matched_percentile
    frame.to_csv(output,index=False)
    return {"observed":rows[0],"placebo_mean":float(others.known_net.mean()),
        "placebo_q05_q50_q95":others.known_net.quantile([.05,.5,.95]).tolist(),
        "unknown_min_max":[int(others.unknown.min()),int(others.unknown.max())],
        "mean_changed_slots":float(others.changed_slots.mean()),"model_percentile":raw_percentile,
        "common_known_win_or_tie_fraction":matched_percentile}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    print(matched_control(parser.parse_args().directory))
