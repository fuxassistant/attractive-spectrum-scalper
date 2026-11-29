"""Decompose pooled ROC AUC into within- and between-context positive/negative pairs."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from analysis import add_truth


HERE = Path(__file__).resolve().parent


def concordant(frame, target, score):
    known = frame[[target, score]].dropna()
    positive = int(known[target].sum())
    pairs = positive * (len(known) - positive)
    correct = float(roc_auc_score(known[target], known[score])) * pairs if pairs else 0.0
    return len(known), pairs, correct


def main():
    target = add_truth(pd.read_parquet(HERE.parent / "data/meta.parquet"))
    pred = pd.read_parquet(HERE / "runs/core/predictions.parquet")
    frame = pred.merge(target[["origin_id", "scale", "family", "session_bucket", "true_dir15",
                               "true_reach15", "true_break", "external_break"]], on="origin_id", validate="one_to_one")
    summaries = []
    cells = []
    for target, score in [("true_dir15", "p_follow"), ("true_reach15", "p_reach"),
                          ("true_break", "p_break"), ("true_break", "external_break")]:
        n, total_pairs, total_correct = concordant(frame, target, score)
        for keys in [["fold_id"], ["scale", "family"], ["fold_id", "scale", "family"],
                     ["fold_id", "scale", "family", "session_bucket"]]:
            within = 0
            within_correct = 0.0
            supported_rows = 0
            supported_groups = 0
            for key, group in frame.groupby(keys, observed=True):
                count, pairs, correct = concordant(group, target, score)
                if not pairs:
                    continue
                within += pairs
                within_correct += correct
                supported_rows += count
                supported_groups += 1
                cells.append(dict(score=score, grouping="/".join(keys), label=str(key), n=count,
                                  distinct_pairs=pairs, within_auc=correct / pairs))
            between = total_pairs - within
            summaries.append(dict(score=score, grouping="/".join(keys), known_rows=n, supported_rows=supported_rows,
                                  supported_groups=supported_groups, total_pairs=total_pairs,
                                  within_pair_share=within / total_pairs, all_auc=total_correct / total_pairs,
                                  within_auc=within_correct / within,
                                  between_auc=(total_correct - within_correct) / between))
    pd.DataFrame(cells).to_csv(HERE / "auc_group_cells.csv", index=False)
    out = pd.DataFrame(summaries)
    out.to_csv(HERE / "auc_within_groups.csv", index=False)
    print(out[["score", "grouping", "within_pair_share", "all_auc", "within_auc", "between_auc"]].to_string(index=False))


if __name__ == "__main__":
    main()
