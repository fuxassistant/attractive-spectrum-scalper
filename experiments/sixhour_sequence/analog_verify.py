"""Audit local support, publication clocks, matched controls and reconstruct four retrievals."""
import json
import numpy as np
import pandas as pd

from .analogs import N,YCOL,baseline
from .dataset import OUT


def run():
    pred=pd.read_parquet(OUT/"analog_predictions.parquet")
    f=pd.read_parquet(OUT/"mirror_paths.parquet").merge(pd.read_parquet(OUT/"mirror_first.parquet"),on="id",validate="one_to_one")
    cut=pred.merge(f[["id","signal"]],on="id",validate="many_to_one")
    assert (cut.latest_available<cut.cutoff_ns).all() and (cut.cutoff_ns<=cut.signal).all()
    assert cut.neighbors.eq(16).all() and cut.distinct_days.ge(8).all()
    mask=cut.pivot(index=["id","freq"],columns="source",values="supported")
    for col in mask.columns:
        if col=="coarse_cell" or col.startswith("random_"): np.testing.assert_array_equal(mask[col],mask.geometry)
    table=pd.read_csv(OUT/"analog_four_examples.csv")
    y,base=baseline(f,np.flatnonzero(f.split.eq("train")));errors=y-base
    ids=pd.Index(f.id)
    restored=0
    for (eid,metric),rows in table.groupby(["query","source"]):
        i=ids.get_loc(eid)
        nb=ids.get_indexer(rows.neighbor)
        assert len(nb)==N and rows.published.max()<f.signal.iat[i] and rows.groupby("neighbor_date").size().max()<=2
        score=base[i]+np.nansum(errors[nb],axis=0)/(N+np.isfinite(errors[nb]).sum(0))
        score[-2:]=np.clip(score[-2:],0,1)
        actual=pred[pred.id.eq(eid)&pred.source.eq(metric)&pred.freq.eq("online35")][["q_"+z for z in YCOL]].to_numpy()[0]
        np.testing.assert_allclose(actual,score,rtol=1e-5,atol=1e-5);restored+=1
    info=dict(predictions=len(pred),week_case_representations=restored,minimum_distinct_dates=int(cut.distinct_days.min()),
              all_strict_label_availability=True,random_and_geometry_support_identical=True,
              time_groups=cut.freq.unique().tolist(),random_controls=len([x for x in mask if x.startswith("random_")]))
    (OUT/"analog_verification.json").write_text(json.dumps(info,indent=2),encoding="utf8")
    print(info)


if __name__=="__main__":run()
