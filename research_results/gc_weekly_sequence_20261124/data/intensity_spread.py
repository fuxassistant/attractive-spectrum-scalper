"""Does projected reversal intensity describe future friction at the same visible quote spread?"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KEY = ["date", "session_bucket", "scale", "family", "side", "spread_ticks"]


def matched_pairs(population):
    pairs = []
    for _, group in population.groupby(KEY, sort=False):
        if len(group) < 8:
            continue
        order = group.sort_values(["p", "origin_id"], kind="stable")
        half = len(order) // 2
        low = order.iloc[:half].reset_index(drop=True)
        high = order.iloc[-half:].iloc[::-1].reset_index(drop=True)
        for col in KEY:
            assert np.array_equal(low[col], high[col])
        delta = high.p.to_numpy() - low.p.to_numpy()
        frame = pd.DataFrame({"low":low.origin_id, "high":high.origin_id, "week":low.week})
        pairs.append(frame[delta > 1e-10])
    output = pd.concat(pairs, ignore_index=True)
    assert len(set(output.low).intersection(output.high)) == 0
    assert output["low"].is_unique and output["high"].is_unique
    return output


def main():
    scores = pd.read_parquet(HERE / "intensity_oof.parquet", columns=["origin_id","y_intensity_run_p"])
    ledger = pd.read_parquet(HERE.parent / "evaluation/ledger.parquet")
    g = ledger.merge(scores, on="origin_id", validate="one_to_one").rename(columns={"y_intensity_run_p":"p"})
    g["spread_ticks"] = np.rint(g.x_spread * 10).astype(int)
    np.testing.assert_allclose(g.x_spread * 10, g.spread_ticks, atol=1e-7)
    g["mid_move"] = (g.follow - g.opp) / 2
    g["abs_mid_move"] = g.mid_move.abs()
    g["round_spread"] = -(g.follow + g.opp) / 2
    g["entry_spread"] = 2 * (g.entry_price-g.entry_mid).abs()
    g["exit_spread"] = 2*g.round_spread - g.entry_spread
    # Under the observed executable two-sided book, every supported price is on the GC tick grid.
    for col in ["entry_spread","exit_spread"]:
        valid = g[col].dropna().to_numpy() * 10
        assert np.all(valid >= 1 - 1e-6)
        np.testing.assert_allclose(valid, np.rint(valid), atol=1e-6)
    g["duration"] = (g.exit_ns - g.entry_ns) / 1e9
    g.loc[g.follow.isna(),"duration"] = np.nan
    g["break_15"] = np.where(g.follow.notna(), g.exit_reason.eq("reverse"), np.nan)
    assert len(g) == 44_200
    idx = g.set_index("origin_id")
    weeks = np.array(sorted(g.week.unique()))
    rng = np.random.default_rng(21421)
    starts = rng.integers(len(weeks), size=(4000,11))
    blocks = ((starts[:,:,None] + np.arange(4)) % len(weeks)).reshape(len(starts),44)
    rows, all_pairs = [], []
    for cohort, population in [("all_fixed",g), ("common",g[g.common])]:
        pairs = matched_pairs(population)
        pairs["cohort"] = cohort
        all_pairs.append(pairs)
        low = idx.loc[pairs.low].reset_index(drop=True)
        high = idx.loc[pairs.high].reset_index(drop=True)
        common_known = low.follow.notna() & high.follow.notna()
        for column in ["p","x_spread","entry_spread","exit_spread","round_spread","duration","break_15",
                       "abs_mid_move","mid_move","follow","opp"]:
            both = common_known & low[column].notna() & high[column].notna()
            difference = high.loc[both,column].to_numpy() - low.loc[both,column].to_numpy()
            v = pd.DataFrame({"week":pairs.loc[both,"week"].to_numpy(),"delta":difference})
            grouped = v.groupby("week").delta.agg(["sum","count"]).reindex(weeks,fill_value=0)
            bt = grouped["sum"].to_numpy()[blocks].sum(1) / grouped["count"].to_numpy()[blocks].sum(1)
            lo, hi = np.quantile(bt,[.025,.975])
            rows.append(dict(cohort=cohort,field=column,offers=len(population),pairs=len(pairs),known_pairs=int(both.sum()),
                             low=low.loc[both,column].mean(),high=high.loc[both,column].mean(),difference=difference.mean(),
                             ci_low=lo,ci_high=hi,represented_weeks=int((grouped["count"]>0).sum())))
    results = pd.DataFrame(rows)
    results.to_csv(HERE / "intensity_matched_spread.csv",index=False)
    pd.concat(all_pairs,ignore_index=True).to_parquet(HERE / "intensity_matched_pairs.parquet",index=False)
    print(results[results.cohort.eq("common")].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
