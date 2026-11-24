"""After scoring, compare episode opportunities, cash calibration and the actions actually chosen."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from experiments.amplitude_trailing_v1.build import sha256, write_json
from .account import cohort_dates
from .learner import location_targets


def run(source, scored, cohort_name):
    if not (scored/"scored.json").is_file():
        raise ValueError("Score the sealed account before reading diagnostic targets")
    events = pd.read_parquet(source/"events.parquet")
    episodes = pd.read_parquet(source/"episodes.parquet")
    obs = pd.read_parquet(source/"observation.parquet")
    raw = pd.read_parquet(source/"bars.parquet")
    v = pd.read_parquet(scored/"entry_values.parquet").set_index("event_id").loc[events.event_id].reset_index()
    actions = pd.read_parquet(scored/"stop_values.parquet").set_index("event_id").loc[events.event_id].reset_index()
    ledger = pd.read_parquet(scored/"score"/"event_outcomes.parquet")
    y = ledger.pivot(index="event_id", columns="arm", values="net").reindex(events.event_id)
    if not len(events) or list(y.columns) != [0,1,2]:
        raise ValueError("Expected recorded candidates with all three stop counterfactuals")
    selected = y.to_numpy()[np.arange(len(events)), actions.stop_action.to_numpy(dtype=int)]
    targets = location_targets(events, obs, raw)
    rows = events[["event_id","episode_id","side","kind_code","age_min","own_visits","own_roundtrips","width","room_after_cost"]].copy()
    rows["survived"], rows["returned"] = targets.T
    rows["gate"] = actions.gate_status.map({0:0.,1:1.,2:np.nan}).to_numpy()
    rows["hard"], rows["managed"], rows["best_observed"] = y[0].to_numpy(), selected, y.max(axis=1).to_numpy()
    rows["all_prices"] = y.notna().all(axis=1).to_numpy()
    rows["protection_effect"] = rows.managed-rows.hard
    rows["paid"] = rows.managed.gt(0).astype(float).where(rows.managed.notna())
    for c in ["p_survive","p_return","p_gate","v_managed_cash"]:
        rows[c] = v[c].to_numpy()
    rows["date"] = pd.to_datetime(rows.episode_id, unit="m",utc=True).dt.strftime("%Y-%m-%d")
    ep = episodes[["episode_id","birth_status"]].merge(obs[["episode_id","end_reason"]],validate="one_to_one")
    summary = rows.groupby("episode_id").agg(events=("event_id","size"),all_prices=("all_prices","all"),
        managed_positive=("managed",lambda x:x.gt(0).any()), some_positive=("best_observed",lambda x:x.gt(0).any()),
        best_known=("best_observed","max"))
    ep = ep.merge(summary,on="episode_id",how="left",validate="one_to_one")
    ep["date"] = pd.to_datetime(ep.episode_id, unit="m",utc=True).dt.strftime("%Y-%m-%d")
    eligible = ep.birth_status.eq(0)
    ep["eligible"] = eligible
    ep["complete_menu"] = eligible & ep.end_reason.ne(3) & (ep.events.isna() | ep.all_prices.eq(True))
    ep["positive_seen"] = ep.some_positive.eq(True)
    ep["positive_managed"] = ep.managed_positive.eq(True)
    ep["upper_if_complete"] = ep.best_known.fillna(0).clip(lower=0).where(ep.complete_menu)
    plans = pd.read_parquet(scored/"entry_orders.parquet").set_index("episode_id")
    for name in ["primary","active","positive","mechanical"]:
        ids = set(plans.loc[plans[name].ge(0),name])
        rows[name] = rows.event_id.isin(ids)
    groups = cohort_dates() if cohort_name == "test" else {cohort_name:set(ep.date)}
    perf, bands, opportunity, stages, attribution = [], [], [], [], []
    accounts = pd.read_parquet(scored/"score"/"ledger.parquet")
    for label, dates in groups.items():
        z = rows[rows.date.isin(dates)].copy()
        slots = ep[ep.date.isin(dates)]
        if len(slots) == 0:
            continue
        opportunity.append(dict(cohort=label, slots=len(slots), eligible=int(slots.eligible.sum()),
            slots_with_candidate=int(slots.events.gt(0).sum()), complete_menus=int(slots.complete_menu.sum()),
            proven_positive=int(slots.positive_seen.sum()), positive_using_frozen_stop=int(slots.positive_managed.sum()),
            proven_no_positive=int((slots.complete_menu & ~slots.positive_seen).sum()),
            undecided=int((slots.eligible & ~slots.positive_seen & ~slots.complete_menu).sum()),
            hindsight_complete_known_cash=slots.upper_if_complete.sum()))
        for answer, forecast in [("survived","p_survive"),("returned","p_return"),("gate","p_gate"),("paid","v_managed_cash")]:
            sample = z[[answer,forecast]].dropna()
            auc = roc_auc_score(sample[answer], sample[forecast]) if sample[answer].nunique()==2 else np.nan
            brier = ((sample[answer]-sample[forecast])**2).mean() if forecast.startswith("p_") else np.nan
            perf.append(dict(cohort=label, target=answer, rows=len(sample), outcome_frequency=sample[answer].mean(),
                             auc=auc, brier=brier, prediction_mean=sample[forecast].mean()))
        if len(z):
            # Ranks within this test cohort summarize the shape of the predictions and are never an admission rule.
            percentile = z.v_managed_cash.rank(pct=True,method="average")
            z["band"] = np.minimum(4,np.ceil(percentile*5).astype(int)-1)+1
            for band,b in z.groupby("band"):
                bands.append(dict(cohort=label,score_quintile=int(band),candidates=len(b),episodes=b.episode_id.nunique(),
                                  mean_prediction=b.v_managed_cash.mean(),mean_hard=b.hard.mean(),mean_managed=b.managed.mean(),
                                  fraction_profitable=b.paid.mean(),known=int(b.managed.notna().sum())))
        for key in ["primary","active","positive","mechanical"]:
            chosen=z[z[key]];gate=chosen[chosen.gate.eq(1)]
            stages.append(dict(cohort=label,selection=key,entries=len(chosen),long=int(chosen.side.eq(1).sum()),
                median_episode_age_min=chosen.age_min.median(),prior_own_visit_2plus=int(chosen.own_visits.ge(2).sum()),
                prior_completed_own_turn=int(chosen.own_roundtrips.gt(0).sum()),median_room_net_of_cost=chosen.room_after_cost.median(),
                gates=len(gate), paired_gains=int(gate.protection_effect.gt(1e-8).sum()),
                paired_losses=int(gate.protection_effect.lt(-1e-8).sum()), paired_cash_lost=-(gate.protection_effect.clip(upper=0)).sum(),
                paired_cash_saved=gate.protection_effect.clip(lower=0).sum()))
        for actor, initial in [("player","same_entry_hard"),("positive_value","positive_same_entry_hard"),
                               ("active_player","active_same_entry_hard")]:
            d = accounts[accounts.date.isin(dates)]
            actual = d[d.role.eq(actor)].set_index("episode_id")
            hard = d[d.role.eq(initial)].set_index("episode_id").loc[actual.index]
            first = d[d.role.eq("mechanical_hard")].set_index("episode_id").loc[actual.index]
            supported = actual.net.notna() & hard.net.notna() & first.net.notna()
            kept = supported & actual.sent
            skip_gain = -first.loc[supported & ~actual.sent,"net"].sum()
            timing_gain = (hard.net-first.net)[kept].sum()
            stop_gain = (actual.net-hard.net)[kept].sum()
            total = (actual.net-first.net)[supported].sum()
            if not np.isclose(total,skip_gain+timing_gain+stop_gain):
                raise ValueError("Paired attribution failed")
            attribution.append(dict(cohort=label,role=actor,slots=len(actual),common_known=int(supported.sum()),
                kept=int(kept.sum()),delayed_on_kept=int((kept & actual.decision_minute.gt(first.decision_minute)).sum()),
                other_wall_on_kept=int((kept & actual.side.ne(first.side)).sum()),
                skip_episodes=skip_gain,change_time_and_wall=timing_gain,manage_stop=stop_gain,
                total_delta_to_mechanical=total,
                first_hard_cash_on_kept=first.net[kept].sum(),chosen_hard_cash_on_kept=hard.net[kept].sum()))
    out=scored/"diagnostics";out.mkdir(exist_ok=False)
    tables={"targets.csv":perf,"candidate_quintiles.csv":bands,"oracle_by_cohort.csv":opportunity,
            "decision_stages.csv":stages,"paired_attribution.csv":attribution}
    for name, data in tables.items():
        pd.DataFrame(data).to_csv(out/name,index=False)
    ep.to_parquet(out/"oracle_episodes.parquet",index=False)
    write_json(out/"receipt.json",dict(code=sha256(Path(__file__)),scored=sha256(scored/"scored.json"),
        artifacts={n:sha256(out/n) for n in [*tables,"oracle_episodes.parquet"]},
        scope="Candidate metrics contain overlapping hypothetical actions. Cash on a funded schedule is reported only in score/accounts.csv. "
              "The complete-menu hindsight bound chooses one entry and one stop inside a supported episode. Censored opportunities are explicit."))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path);p.add_argument("scored",type=Path);p.add_argument("--cohort",default="test")
    a=p.parse_args();run(a.source,a.scored,a.cohort)
