"""Check the direct gradient analytically, rederive every historical cutoff and counterfactual."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from train import CONFIGS, HERE, RUN
from assess import order_book


def gradient_identity():
    z = torch.tensor([[.1,.3,-.7],[.7,-.5,.2]],dtype=torch.float64,requires_grad=True)
    outcomes = torch.tensor([[.5,-.8,0.],[-.45,.25,0.]],dtype=torch.float64)
    p = z.softmax(1)
    v = (p*outcomes).sum(1)
    change = (p*(outcomes-outcomes[:,:1])).sum(1)
    grad1 = torch.autograd.grad(-v.sum(),z,retain_graph=True)[0]
    grad2 = torch.autograd.grad(-change.sum(),z,retain_graph=True)[0]
    protected = torch.tensor([1.5,1.],dtype=torch.float64)
    grad3 = torch.autograd.grad(-(change*protected).sum(),z)[0]
    torch.testing.assert_close(grad1,grad2)
    torch.testing.assert_close(grad2*protected[:,None],grad3)
    torch.testing.assert_close(grad1,-p*(outcomes-v[:,None]))


def run():
    gradient_identity()
    d = order_book().set_index("origin_id")
    checks = []
    for name in CONFIGS:
        place = HERE/"models"/name
        if not (place/"complete.json").exists():continue
        p = pd.read_parquet(place/"predictions.parquet")
        hist = [pd.read_parquet(place/"warmup.parquet")[["origin_id","fold","score"]]]
        assert len(p)==44200 and set(d.index)==set(p.origin_id)
        used = 0
        for j,g in p.groupby("fold_id",sort=True):
            previous = pd.concat(hist[-4:],ignore_index=True)
            available_ns = int(d.loc[g.origin_id,"signal_ns"].min())
            for value in [.25,.5,.75]:
                n = str(round(value*100))
                threshold = np.quantile(previous.score,1-value)
                np.testing.assert_allclose(g["threshold"+n],threshold,atol=1e-12)
                np.testing.assert_array_equal(g["action"+n],np.where(g.score>=threshold,g.direction,0))
            assert previous.fold.max()<g.fold.iat[0]
            if j>=4:
                assert d.loc[previous.origin_id,"signal_ns"].max()<available_ns
            hist.append(g[["origin_id","fold","score"]])
            used += 1
        assert used==44
        checks.append(dict(variant=name,rows=len(p),weeks=used,verified_cutoffs=used*3))
    result = dict(models=checks,action_gradient_identity=True,matched_meaningful_weight_gradient=True)
    if (HERE/"fixed_economics.csv").exists():
        fixed = pd.read_csv(HERE/"fixed_economics.csv")
        parts = pd.read_csv(HERE/"cash_decomposition.csv")
        joined = fixed.merge(parts[parts.account.eq("common")],on=["variant","rule"],suffixes=("_fixed","_parts"),
                             validate="one_to_one")
        np.testing.assert_allclose(joined.net_fixed,joined.net_parts,atol=1e-7)
        np.testing.assert_allclose(joined.delta_mechanical,joined.delta,atol=1e-7)
        np.testing.assert_allclose(joined.delta,joined.on_original_losers+joined.on_original_winners+joined.on_original_flats,atol=1e-7)
        np.testing.assert_allclose(joined.net_parts,joined.cash_when_abs_at_most4+joined.cash_when_abs_above4,atol=1e-7)
        result["economic_policies_reconciled"]=len(joined)
    (HERE/"verification.json").write_text(json.dumps(result,indent=2))
    print("verified",len(checks),"models and",result.get("economic_policies_reconciled",0),"policies")


if __name__=="__main__":run()
