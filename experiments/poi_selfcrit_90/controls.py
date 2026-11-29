"""Matched interventions at first friction and proper-score comparisons at fixed clocks."""
import numpy as np
import pandas as pd

from .build import OUT
from .economics import MARGIN, interval


def random_interventions():
    prices = pd.read_parquet(OUT/"econ_visit_paths.parquet")
    probabilities = pd.read_parquet(OUT/"visit_forecasts.parquet").query("model=='geometry' and selected")
    eligible = pd.read_parquet(OUT/"episodes.parquet", columns=["episode_id","selected"]).query("selected")
    rows = prices.merge(eligible,validate="one_to_one",on="episode_id")
    rows = rows[rows.protected_live].merge(probabilities[["episode_id","p_BACK","p_FORWARD"]],
                                          on="episode_id",validate="one_to_one")
    rows["trigger"] = rows.p_BACK-rows.p_FORWARD>=MARGIN
    rows["early_visit"] = rows.lag_min<=5
    rng = np.random.default_rng(90)
    results = []
    for split, group in rows.groupby("split"):
        matched = group.dropna(subset=["hold_inc","close_inc","reverse_inc"])
        for act in ("close","reverse"):
            draws = np.zeros(5000)
            for _, pool in matched.groupby(["side","early_visit"]):
                count = int(pool.trigger.sum())
                if count:
                    keys = rng.random((len(draws),len(pool)))
                    ids = keys.argsort(axis=1)[:,:count]
                    advantage = (pool[act+"_inc"]-pool.hold_inc).to_numpy()
                    draws += advantage[ids].sum(axis=1)
            actual = (matched.loc[matched.trigger,act+"_inc"]-matched.loc[matched.trigger,"hold_inc"]).sum()
            results.append(dict(split=split, action=act, live=len(group), known=len(matched), acted=int(matched.trigger.sum()),
                                observed=actual,median=np.median(draws),p025=np.quantile(draws,.025),
                                p975=np.quantile(draws,.975),fraction_at_least_observed=(draws>=actual-1.e-8).mean()))
    pd.DataFrame(results).to_csv(OUT/"matched_friction_control.csv", index=False)


def late_pairs():
    f = pd.read_parquet(OUT/"late_comparison.parquet")
    pairs = f.pivot(index=["episode_id","date","split","selected","lag_min"],columns="arm",values="loss").dropna().reset_index()
    results = []
    for pop, rows in (("all",pairs),("selected",pairs[pairs.selected])):
        for (split,lag), g in rows.groupby(["split","lag_min"]):
            for base in ("current_location","first_reaction"):
                delta = g.late_evidence - g[base]
                ci = interval(delta,g.date)
                results.append(dict(population=pop,split=split,lag_min=lag,control=base,n=len(g),mean=delta.mean(),
                                    ci_lo=ci[0],ci_hi=ci[1]))
    pd.DataFrame(results).to_csv(OUT/"late_paired.csv",index=False)


if __name__=="__main__":
    random_interventions()
    late_pairs()
