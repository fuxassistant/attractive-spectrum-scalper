"""Development-only comparison: pick one scale and one entire plan, or stay flat."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def choose(root):
    root = Path(root)
    out = root / "selector"
    out.mkdir(exist_ok=True)
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    menu = pd.read_parquet(root / "plans.parquet")
    origins = pd.read_parquet(root / "origins.parquet")
    # The maximum 120s pending order + 540s hold fits before the next 720s slot.
    if cfg["entry_ttl_s"] + menu.horizon_s.max() >= 720:
        raise ValueError("Overlapping evaluation slots")
    start = pd.to_datetime(origins.date + " " + cfg["start_utc"], utc=True).astype("int64")
    origins = origins.loc[origins.decision_ns.sub(start).mod(720_000_000_000).eq(0)].copy()
    slots = origins[origins.split.eq("validation")][["date","decision_ns"]].drop_duplicates()
    eligible = origins.loc[origins.eligible].copy()
    # Three interpretable decisions available before a trade: room relative to fees,
    # where price is relative to the proposed side, whether it has traversed the centre.
    eligible["room"] = pd.cut(eligible.width / cfg["fee"], [-np.inf,5,12,np.inf],labels=False)
    eligible["crossed"] = eligible.center_crossings.ge(1)
    features = eligible.merge(menu[["plan_id","side"]],how="cross")
    pos = np.where(features.side.eq(1), features.position_frac, 1-features.position_frac)
    features["location"] = np.digitize(pos,[0,.35,1])
    keys = ["origin_id","plan_id"]
    data = pd.read_parquet(root/"outcomes.parquet",columns=keys+["status","net","mae","strict_ok","favorable_ok"])
    train = features[features.split.eq("train")].merge(data,on=keys,validate="one_to_one")
    learn = train.loc[train.status.ne(2)].copy()
    learn["value"] = learn.net.where(learn.status.eq(1),0.)
    basekeys = ["scale_s","plan_id"]
    ctxkeys = basekeys + ["room","location","crossed"]
    base = learn.groupby(basekeys,as_index=False).value.agg(["sum","count"])
    base["base_net"] = base["sum"] / (base["count"] + 40)
    local = learn.groupby(ctxkeys,as_index=False).value.agg(["sum","count"])
    candidates = features.loc[features.split.eq("validation")].merge(
        base[basekeys+["base_net"]],on=basekeys,how="left").merge(local,on=ctxkeys,how="left")
    candidates["estimate"] = (candidates["sum"].fillna(0)+80*candidates.base_net)/(candidates["count"].fillna(0)+80)
    # Seal all choices before looking up the realized outcome of a validation action.
    selected = []
    for role, score, threshold in [("fixed_from_train","base_net",-np.inf),
                                   ("adaptive_forced","estimate",-np.inf),
                                   ("adaptive_or_wait","estimate",0)]:
        available = candidates.loc[candidates[score]>threshold].sort_values(
            ["decision_ns",score,"scale_s","plan_id"],ascending=[True,False,True,True],kind="stable")
        picked = available.drop_duplicates("decision_ns")
        one = slots.merge(picked[["decision_ns"]+keys+[score]],on="decision_ns",how="left")
        one = one.rename(columns={score:"predicted_net"}).assign(role=role)
        selected.append(one)
    selected.append(slots.assign(origin_id=np.nan,plan_id=np.nan,predicted_net=0.,role="WAIT"))
    decisions = pd.concat(selected,ignore_index=True)
    decisions.to_parquet(out/"decisions.parquet",index=False)
    ledger = decisions.merge(data,on=keys,how="left",validate="many_to_one")
    waiting = ledger.plan_id.isna()
    if ledger.loc[~waiting,"status"].isna().any():
        raise ValueError("Missing selected plan")
    ledger["pnl"] = ledger.net.where(ledger.status.eq(1),0.).mask(ledger.status.eq(2))
    ledger.to_parquet(out/"evaluated.parquet",index=False)
    results = ledger.groupby("role").agg(
        days=("date","nunique"),slots=("role","size"),armed=("plan_id","count"),
        fills=("status",lambda s:int(s.eq(1).sum())),unknown=("status",lambda s:int(s.eq(2).sum())),
        known_pnl=("pnl","sum"),strict_hits=("strict_ok","sum"),favorable_hits=("favorable_ok","sum"))
    results.to_csv(out/"summary.csv")
    ledger.groupby(["role","date"]).pnl.agg(["sum","count","size"]).to_csv(out/"daily.csv")
    print(results.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    choose(parser.parse_args().directory)
