"""Validate path teacher arms against both independent first-visit archives."""
import json
import numpy as np
import pandas as pd
from .dataset import OUT,RES
from .paths_dataset import CAPS


def run():
    f=pd.read_parquet(OUT/"paths.parquet");first=f[f.n.eq(1)].set_index("origin")
    a=pd.read_parquet(RES/"poi_reversal_cost/contact_orders.parquet").query("radius==4 and mode=='turn2'")
    b=pd.read_parquet(RES/"sixhour_forward/outcomes/orders.parquet").query("gap==0 and bank=='clock'")
    archive=pd.concat([a,b],ignore_index=True)
    for cap in CAPS:
        ref=archive[archive.cap.eq(cap)].set_index("id")
        assert set(ref.index)==set(first.index)
        r=ref.loc[first.index]
        np.testing.assert_array_equal(r.end.to_numpy().astype("int64"),first["end"+str(cap)].to_numpy())
        np.testing.assert_array_equal(r.status,first["kind"+str(cap)])
        np.testing.assert_allclose(r.pnl,first["pnl"+str(cap)],equal_nan=True)
    known=f[f.path_class>=0]
    for cap in CAPS:
        stop=known["kind"+str(cap)].eq(2)
        expected=known.path_class.mod(4)>CAPS.index(cap)
        assert stop.equals(expected.rename(stop.name))
    models=[]
    for mode in ["gru","geometry","balanced_geometry","balanced_gru"]:
        pred=pd.read_parquet(OUT/(mode+"_path_predictions.parquet"))
        assert pred["asof"].lt(pred.day).all() and not pred.duplicated(["id","strategy"]).any()
        p=pred[[f"p{i}" for i in range(8)]].to_numpy()
        assert (p>=0).all() and (p<=1).all()
        np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
        models.append(dict(mode=mode,predictions=len(pred),strict_cutoffs=True))
    receipt=dict(rows=len(f),known_path_classes=len(known),unknown=len(f)-len(known),
                 compared_orders=len(first)*3,matching_fields=["pnl","exit_ns","status"],models=models)
    (OUT/"path_verification.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")
    print(receipt)


if __name__=="__main__":run()
