"""Check identical baseline weights, equal training masses, past-only gates and activity."""
import json

import numpy as np
import pandas as pd
from .dataset import OUT
from .robust_train import VARIANTS,calendar_weights


def run():
    f=pd.read_parquet(OUT/"paths.parquet")
    tr=np.flatnonzero(f.split.eq("train"))
    w=calendar_weights(f,tr)
    g=f.iloc[tr].copy();g["w"]=w[tr];g["week"]=pd.to_datetime(g.day).dt.to_period("W-SUN")
    weeks=g.groupby("week").w.sum()
    np.testing.assert_allclose(weeks,weeks.mean(),rtol=2e-6)
    daily=g.groupby(["week","day"]).w.sum().reset_index()
    for _,p in daily.groupby("week"):np.testing.assert_allclose(p.w,p.w.mean(),rtol=2e-6)
    prior=json.loads((OUT/"gru_hash.json").read_text())["initial"]
    receipt=json.loads((OUT/"robust_original_receipt.json").read_text())
    assert prior==receipt["states_sha"]
    repeated=pd.read_parquet(OUT/"robust_original_pred.parquet").query("seed=='ensemble'")
    archive=pd.read_parquet(OUT/"gru_predictions.parquet").query("strategy=='frozen'")
    same=archive.merge(repeated,on=["id","day","signal","n","split"],validate="one_to_one",suffixes=("_a","_b"))
    assert len(same)==len(archive)
    for head in ["returned","profit4","loss8","cap4","uncapped","decomposed"]:
        np.testing.assert_allclose(same[head+"_a"],same[head+"_b"],rtol=1e-6,atol=1e-5)
    counts={}
    for name in VARIANTS:
        a=pd.read_csv(OUT/("robust_"+name+"_decisions.csv"),dtype={"seed":str})
        c=pd.read_csv(OUT/("robust_"+name+"_candidates.csv"),dtype={"seed":str})
        used=a[a.chosen.ne("wait")]
        ref=used.merge(c,left_on=["seed","week","chosen"],right_on=["seed","week","rule"],validate="many_to_one",suffixes=("_d","_c"))
        assert len(ref)==len(used) and ref.active.all() and ref.mean_orders.ge(2).all() and ref.multi_days.ge(.5).all()
        assert ref.history_weeks.eq(6).all()
        assert (pd.to_datetime(ref.history_last.str[-10:])<pd.to_datetime(ref.week.str[:10])).all()
        assert (np.where(ref.method.eq("median"),ref["median"],ref["lower"])>0).all()
        counts[name]={"decision_rows":len(a),"trading_week_choices":len(used),"zero_weeks":int(a.chosen.eq("wait").sum())}
    result=dict(original_state_sha256=prior,historical_ensemble_forecasts_reproduced=len(same),
                weeks_equal_mass=len(weeks),weights_range=[float(w[tr].min()),float(w[tr].max())],audits=counts)
    (OUT/"robust_verification.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result,flush=True)


if __name__=="__main__":run()
