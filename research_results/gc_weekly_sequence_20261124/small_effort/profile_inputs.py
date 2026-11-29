"""Describe the physical values in the added columns before fitting an economic policy."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
BANK=HERE.parent/"small_bricks"


def main():
    meta=pd.read_parquet(BANK/"meta.parquet",columns=["scale","family","fold_id","origin_id"])
    schema=json.loads((BANK/"schema.json").read_text())
    with np.load(BANK/"arrays.npz") as z:
        last=z["seq"][:,-1]
        static=z["static"]
    assert np.all(last[:,-1]==1)
    names=schema["channels"]
    meta["qty"]=np.expm1(last[:,names.index("log_volume")])
    meta["last_effort"]=np.expm1(last[:,names.index("log_contracts_per_dollar")])
    meta["series_effort"]=np.expm1(static[:,schema["static_names"].index("run_log_contracts_per_dollar")])
    meta["aggressor"]=last[:,names.index("side_aggressor")]
    test=meta[meta.fold_id>=0]
    rows=[]
    for (scale,family),g in test.groupby(["scale","family"]):
        rows.append(dict(scale=scale,family=family,n=len(g),p_zero_native_volume=g.qty.eq(0).mean(),
                   q50_contracts=g.qty.median(),q10_last_effort=g.last_effort.quantile(.1),
                   q50_last_effort=g.last_effort.median(),q90_last_effort=g.last_effort.quantile(.9),
                   q50_series_effort=g.series_effort.median(),n_missing_last_effort=g.last_effort.isna().sum(),
                   unavailable_aggressor=g.aggressor.isna().mean()))
    summary=pd.DataFrame(rows)
    summary.to_csv(HERE/"input_profile.csv",index=False)
    print(summary.round(3).to_string(index=False))


if __name__=="__main__":main()
