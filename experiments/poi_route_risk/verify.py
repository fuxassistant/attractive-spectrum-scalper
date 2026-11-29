"""Replay decision prefixes, check physical ordering and reproduce saved forecasts."""
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .build import observations
from .learn import KEY
from .prepare import CACHE,OUT,TAPE,catalog,quotes,build_clocks,NS


def main():
    rows = pd.read_parquet(OUT/"routes.parquet")
    paths = pd.read_parquet(OUT/"paths.parquet")
    assert not rows.duplicated(KEY).any() and not paths.duplicated(KEY+["h"]).any()
    assert len(paths)==4*len(rows)
    agg = paths.groupby(KEY)
    assert (agg.h.size()==4).all() and (agg.entry_ns.nunique()==1).all()
    assert (paths.entry_ns[paths.entry_ns>=0]>paths.decision_ns[paths.entry_ns>=0]).all()
    assert (paths.hit_ns[paths.touch==1]>=paths.entry_ns[paths.touch==1]).all()
    assert (paths.pre_mae[paths.touch.notna()]>=0).all()
    assert (paths.mae.notna()==paths.complete).all() and (paths.mfe.notna()==paths.complete).all()
    complete = paths.complete
    assert (paths.pre_mae[complete]<=paths.mae[complete]+1e-8).all()
    assert (paths.pre_dd[complete]<=paths.dd[complete]+1e-8).all()
    for kind in ("base","wide"):
        known = paths[kind+"_cash"].notna()
        assert (paths[kind+"_kind"][known]!="unknown").all()
        close = paths[kind+"_exit_ns"][known]
        assert (close>paths.entry_ns[known]).all()
        np.testing.assert_allclose(paths[kind+"_cash"][known],
            (paths[kind+"_exit_px"][known]-paths.entry_px[known])*paths.side[known])
    recs = {r["date"]:r for r in catalog()}
    verified = []
    for day in ("2025-10-02","2026-01-15","2026-04-14","2026-06-17","2026-08-20"):
        rec = recs[day]
        day_rows = rows[rows.date==day].sort_values(KEY)
        at = day_rows.decision_ns.iloc[len(day_rows)//2]
        raw = quotes(rec)
        end = raw[0].searchsorted(at,side="right")
        br,marks = build_clocks(*(v[:end] for v in raw[:4]))
        for name,data in (("bricks",br),("zones",marks)):
            full = pd.read_parquet(CACHE/day/(name+".parquet"))
            pd.testing.assert_frame_equal(data.reset_index(drop=True),full[full.t<=at].reset_index(drop=True))
        compact,_,_ = observations(rec,until_ns=at)
        expected = day_rows[day_rows.decision_ns<=at].reset_index(drop=True)
        rebuilt = pd.DataFrame(compact).sort_values(KEY).reset_index(drop=True).reindex(columns=expected.columns)
        pd.testing.assert_frame_equal(rebuilt,expected,check_dtype=False,atol=1e-8,rtol=1e-10)
        tr = pd.read_parquet(TAPE/(day+".parquet"),filters=[("ts_recv","<=",int(at))])
        sec = pd.read_parquet(CACHE/day/"seconds.parquet")
        tick = sec[sec.t==at].iloc[0]
        for w in (60,300,1800):
            v = tr[tr.ts_recv>at-w*NS]
            if len(v):
                np.testing.assert_allclose(tick[f"vw{w}"],np.average(v.price,weights=v["size"]),atol=1e-8)
        verified.append(dict(day=day,at=int(at),routes=len(rebuilt),native_bricks=len(br),published_poi=len(marks)))
    preds = pd.read_parquet(OUT/"risk_predictions.parquet")
    f = preds.merge(rows,on=KEY+["date"],validate="one_to_one")
    for tag,store in joblib.load(OUT/"risk_models.joblib").items():
        expected = np.maximum(0,store["model"].predict(f[store["features"]])+store["shift"])
        np.testing.assert_allclose(f[tag],expected)
    cash = pd.read_parquet(OUT/"decisions.parquet")
    for _,g in cash.groupby("policy"):
        assert (np.diff(g.decision_ns.to_numpy())>=3602*NS).all()
    with (OUT/"review"/"blind_review.json").open("rb") as fh:
        sha = hashlib.file_digest(fh,"sha256").hexdigest()
    assert sha==json.loads((OUT/"review"/"outcome_review.json").read_text(encoding="utf-8"))["blind_sha256"]
    inputs = [Path("data/derived/full_mbo_v1/training_catalog.json"),TAPE/"trades_manifest.json",
              OUT/"sources.json",*sorted(Path(__file__).parent.glob("*.py"))]
    hashes = {}
    for file in inputs:
        with file.open("rb") as fh:
            hashes[file.name] = hashlib.file_digest(fh,"sha256").hexdigest()
    receipt = dict(prefixes=verified,forecasts_reproduced=len(f),routes=len(rows),paths=len(paths),
                   blind_sha256=sha,scope="local historical research",input_hashes=hashes,
                   python=platform.python_version(),packages={n:version(n) for n in
                   ("numpy","pandas","pyarrow","numba","scikit-learn")})
    (OUT/"verification.json").write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt))


if __name__=="__main__":
    with threadpool_limits(limits=3):
        main()
