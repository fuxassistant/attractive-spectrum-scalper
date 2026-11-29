"""Recreate the parent portfolios and freeze features at each observed parent exit."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.poi_route_risk.economics import reserve
from experiments.poi_route_risk.prepare import CACHE, NS


SOURCE = Path("research_results/poi_route_risk")
OUT = Path("research_results/poi_exit_reentry")
KEY = ["decision_ns","side","width"]


def calibration_entries():
    scores = pd.read_parquet(SOURCE/"action_predictions.parquet")
    scores = scores[(scores.date<"2026-06-01") & (scores.tier=="full")]
    best = scores.sort_values(["decision_ns","score","width","side"],ascending=[True,False,True,True])
    best = best.drop_duplicates("decision_ns")
    return reserve(best,best.score.quantile(.75))[KEY]


def at_exit(rows):
    s = pd.read_parquet(CACHE/rows.date.iat[0]/"seconds.parquet")
    times = s.t.to_numpy()
    at = times.searchsorted(rows.exit_ns.to_numpy(),side="right")-1
    if (at<0).any():
        raise ValueError("Exit before map start")
    seg = s.seg.to_numpy()
    ok = (rows.exit_ns.to_numpy()-times[at]<NS)&(seg[at]==rows.seg.to_numpy())
    side = rows.side.to_numpy()
    mid = (s.bid.to_numpy()+s.ask.to_numpy())/2
    rows = rows.copy()
    rows["x_duration"] = (rows.exit_ns-rows.entry_ns)/NS
    rows["x_parent_R"] = rows.parent_cash/rows.planned_risk
    rows["x_zone_offset"] = (rows.exit_px-rows.zone)*rows.side
    rows["x_target_remaining"] = (rows["take"]-rows.exit_px)*rows.side
    rows["x_spread"] = np.where(ok,(s.ask-s.bid).to_numpy()[at],np.nan)
    for win in (60,300,1800,"lon"):
        rows[f"x_vwap_gap{win}"] = np.where(ok,(mid[at]-s[f"vw{win}"].to_numpy()[at])*side,np.nan)
        rows[f"x_vol{win}"] = np.where(ok,s[f"sd{win}"].to_numpy()[at],np.nan)
    for seconds in (15,60,300):
        prior = (at-seconds).clip(min=0)
        rows[f"x_move{seconds}"] = np.where(ok & (at>=seconds)&(seg[prior]==seg[at]),
                                             (mid[at]-mid[prior])*side,np.nan)
    bricks = pd.read_parquet(CACHE/rows.date.iat[0]/"bricks.parquet")
    for scale in (50,100,200,500):
        b = bricks[bricks.sc==scale]
        if b.empty:
            rows[f"x_dir{scale}"] = rows[f"x_idle{scale}"] = np.nan
            continue
        bt = b.t.to_numpy()
        j = bt.searchsorted(rows.exit_ns.to_numpy(),side="right")-1
        k = j.clip(min=0)
        supported = (j>=0) & (b.seg.to_numpy()[k]==rows.seg.to_numpy())
        rows[f"x_dir{scale}"] = np.where(supported,b.di.to_numpy()[k]*side,np.nan)
        rows[f"x_idle{scale}"] = np.where(supported,(rows.exit_ns.to_numpy()-bt[k])/NS,np.nan)
    return rows


def main():
    x = pd.read_parquet(SOURCE/"routes.parquet")
    paths = pd.read_parquet(SOURCE/"paths.parquet").query("h==60")
    f = x.merge(paths,on=KEY[:2],validate="one_to_one")
    if not f[KEY[:2]].reset_index(drop=True).equals(x[KEY[:2]].reset_index(drop=True)):
        raise ValueError("Parent routes and exits do not share the same ordered key")
    portfolios = pd.read_parquet(SOURCE/"decisions.parquet")
    samples = {k:v[KEY] for k,v in portfolios.groupby("policy")}
    samples["cal_joint_favorable"] = calibration_entries()
    pieces = []
    for width,name in ((1,"base"),(2,"wide")):
        rows = x.copy()
        for dest,src in (("exit_px","exit_px"),("exit_ns","exit_ns"),("exit_kind","kind"),("parent_cash","cash")):
            rows[dest] = f[name+"_"+src].to_numpy()
        rows["entry_px"],rows["entry_ns"] = f.entry_px.to_numpy(),f.entry_ns.to_numpy()
        rows["width"] = width
        pieces.append(rows)
    rows = pd.concat(pieces,ignore_index=True)
    rows["planned_risk"] = rows.g_risk*rows.width
    rows["split"] = np.select([rows.date<"2026-04-01",rows.date<"2026-06-01"],["train","cal"],default="test")
    keys = pd.MultiIndex.from_frame(rows[KEY])
    for name,selected in samples.items():
        rows[name] = keys.isin(pd.MultiIndex.from_frame(selected))
    rows["origin_id"] = rows.decision_ns.astype(str)+"/"+rows.side.astype(str)+"/"+rows.width.astype(str)
    assert rows.origin_id.is_unique and len(rows)==2*len(x)
    OUT.mkdir(parents=True,exist_ok=True)
    rows.groupby(["split","width","exit_kind"]).size().rename("n").to_csv(OUT/"parent_coverage.csv")
    subset = rows[rows.joint_favorable]
    receipt = dict(routes=len(rows),known=int(rows.exit_ns.gt(0).sum()),selected=len(subset),
                   known_selected=int(subset.exit_ns.gt(0).sum()),
                   primary_parent_cash=float(subset.parent_cash.sum()),cal_selected=int(rows.cal_joint_favorable.sum()))
    rows = rows[rows.exit_ns>0]
    np.testing.assert_allclose(rows.parent_cash,(rows.exit_px-rows.entry_px)*rows.side)
    frame = pd.concat([at_exit(g) for _,g in rows.groupby("date",sort=True)],ignore_index=True)
    frame.to_parquet(OUT/"origins.parquet",index=False,compression="zstd")
    (OUT/"origins.json").write_text(json.dumps(receipt,indent=2))
    print(receipt)


if __name__=="__main__":
    main()
