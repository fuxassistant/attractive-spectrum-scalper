"""Descriptive drift and within-stratum sign ranking of existing retest forecasts."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "research_results"
DATA = SOURCE / "entry_retest_study"
OUT = DATA / "policy"
MODELS = ["prior", "linear_early", "linear_retest", "tree_early", "tree_retest"]
STRATA = {"pooled": [], "week": ["fold_id"], "week_mechanic": ["fold_id", "base"],
          "week_mechanic_session": ["fold_id", "base", "session_bucket"]}


def composition(d):
    d = d.assign(block=d.fold_id//11 + 1)
    table = []
    for block, group in d.groupby("block"):
        subsets = [("all", "all", group)]
        for column in ["base","session_bucket"]:
            subsets.extend((column,key,part) for key,part in group.groupby(column))
        for level,name,part in subsets:
            event = part.retest_ns.ge(0)
            pullback = part.decision_ns.ge(0)
            delta = (part.cash_close - part.cash_base)[event].round(8).dropna()
            table.append(dict(block=block, grouping=level, group=name, first_date=str(part.date.min()),
                last_date=str(part.date.max()), days=part.date.nunique(), origins=len(part), pullbacks=pullback.sum(),
                observed_retests=event.sum(),share_origins=event.mean(),share_pullbacks=event.sum()/max(pullback.sum(),1),
                incomplete_before_retest=part.status.isin(["support_before_retest_or_exit","support_before_pullback_or_exit"]).sum(),
                retest_group_share=event.sum()/group.retest_ns.ge(0).sum(),paired=len(delta),gain=(delta>0).sum(),
                loss=(delta<0).sum(),tie=(delta==0).sum(),p_gain_if_nontie=(delta>0).sum()/max(delta.ne(0).sum(),1),
                avg_delta=delta.mean(),median_retest_seconds=part.loc[event,"retest_seconds"].median()))
    pd.DataFrame(table).to_csv(OUT/"regime_composition.csv",index=False)


def sign_ranking(rows, score, keys):
    """Pair-weighted within-group AUC; distinct origins with identical scores count half."""
    y = rows["gain"].to_numpy()
    values = rows[score].to_numpy()
    all_pairs = int(y.sum()*(~y).sum())
    groups = rows.groupby(keys,sort=False).indices.values() if keys else [np.arange(len(rows))]
    used = np.zeros(len(rows),bool)
    pairs, wins, mixed = 0, 0., 0
    for idx in groups:
        positive = y[idx]
        count = int(positive.sum())
        comparisons = count*(len(idx)-count)
        if not comparisons:
            continue
        rank = rankdata(values[idx],method="average")
        wins += float(rank[positive].sum() - count*(count+1)/2)
        pairs += comparisons
        mixed += 1
        used[idx] = True
    auc = wins/pairs if pairs else np.nan
    pooled_used = roc_auc_score(y[used],values[used]) if used.any() else np.nan
    if not keys:
        np.testing.assert_allclose(auc,pooled_used)
    return dict(origins=len(rows),eligible_pairs=all_pairs,mixed_strata=mixed,win_pairs_with_half_ties=wins,
                origins_in_mixed_strata=int(used.sum()),origin_coverage=used.mean(),
                compared_pairs=pairs,pair_coverage=pairs/all_pairs if all_pairs else np.nan,auc=auc,
                pooled_auc_same_origins=pooled_used)


def main():
    d = pd.read_parquet(DATA/"paths.parquet")
    metadata = pd.read_parquet(SOURCE/"gc_weekly_sequence_20261124/evaluation/ledger.parquet",
                               columns=["origin_id","base","scale","session_bucket"])
    d = d.merge(metadata, on=["origin_id","scale","session_bucket"], validate="one_to_one")
    assert len(d)==2500
    composition(d)
    pred = pd.read_parquet(OUT/"predictions.parquet")
    pred = pred.loc[pred.policy.isin(MODELS) & pred.score.notna() & pred.delta.notna() & pred.delta.ne(0)].copy()
    pred["p_gain_given_effect"] = pred.p_gain/(pred.p_gain+pred.p_loss)
    assert pred.p_gain_given_effect.notna().all()
    scores = pred.pivot(index="origin_id",columns="policy",values="p_gain_given_effect")
    assert len(scores)==len(scores.dropna(how="any"))
    rows = d.merge(scores.reset_index(),on="origin_id",validate="one_to_one")
    delta = (rows.cash_close-rows.cash_base).round(8)
    assert (delta.notna() & delta.ne(0)).all()
    rows["gain"] = delta.gt(0)
    rows["block"] = rows.fold_id//11+1
    table = []
    for block, sample in [("all",rows), *list(rows.groupby("block"))]:
        for policy in MODELS:
            for grouping,keys in STRATA.items():
                stats = sign_ranking(sample,policy,keys)
                if policy=="prior" and keys:
                    np.testing.assert_allclose(stats["auc"],.5)
                table.append(dict(block=block,policy=policy,grouping=grouping,**stats))
    result = pd.DataFrame(table)
    result.to_csv(OUT/"regime_ranking.csv",index=False)
    weekly = []
    for label in MODELS:
        for week, sample in rows.groupby("fold_id"):
            stats = sign_ranking(sample,label,STRATA["week_mechanic_session"])
            weekly.append(dict(fold_id=week,policy=label,**stats))
    weekly = pd.DataFrame(weekly)
    weekly.to_csv(OUT/"regime_strict_weekly.csv",index=False)
    rng=np.random.default_rng(5112)
    starts = rng.integers(0,44,size=(3000,11))
    blocks = ((starts[:,:,None]+np.arange(4))%44).reshape(3000,44)
    stability=[]
    for label,sample in weekly.groupby("policy"):
        w=sample.set_index("fold_id").reindex(range(44))
        wins=w.win_pairs_with_half_ties.fillna(0).to_numpy()
        pairs=w.compared_pairs.fillna(0).to_numpy()
        lb,hb=np.quantile(wins[blocks].sum(axis=1)/pairs[blocks].sum(axis=1),[.025,.975])
        stability.append(dict(policy=label,usable_weeks=w.auc.notna().sum(),
                              pair_weighted=wins.sum()/pairs.sum(),block_lo=lb,block_hi=hb,
                              equal_week_auc=w.auc.mean(),origins_in_mixed_strata=w.origins_in_mixed_strata.sum(),
                              pairs=pairs.sum()))
    pd.DataFrame(stability).to_csv(OUT/"regime_stability.csv",index=False)
    print(result.loc[result.block.eq("all"),["policy","grouping","auc","origins_in_mixed_strata","compared_pairs"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
