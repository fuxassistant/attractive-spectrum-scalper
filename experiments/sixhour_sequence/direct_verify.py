"""Rebuild direct policies from frozen input transformations and check temporal admission."""
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from .analogs import frozen_hidden
from .dataset import OUT
from .direct_eval import PROBS
from .direct_week import Market, fit, inference, source
from .train import Normalizer, SEEDS, geometry


def restore_inputs(frame, archive, rep):
    tr=archive["transforms"]
    def matrix(raw, center_key, scale_key):
        n=Normalizer.__new__(Normalizer)
        n.center=np.array(tr[center_key],dtype=np.float32)
        n.scale=np.array(tr[scale_key],dtype=np.float32)
        return n.transform(raw)
    raw=geometry(frame) if rep=="geometry" else frozen_hidden(frame)
    coords=matrix(raw,"center","scale")
    pca=(coords-np.array(tr["pca_mean"],dtype=np.float32))@np.array(tr["components"],dtype=np.float32).T
    pca=np.clip(pca/np.sqrt(np.array(tr["variance"],dtype=np.float32)),-5,5)
    direct=np.column_stack([np.log1p(frame.minutes),frame.remain,frame.spread,
                            np.log1p(frame.elapsed),frame.side]).astype("float32")
    return torch.from_numpy(np.column_stack([pca,matrix(direct,"direct_center","direct_scale")]))


def run():
    torch.set_num_threads(1)
    f, cal=source()
    market=Market(f,cal)
    evaluated=f[f.split.ne("train")]
    out=dict(opportunities=len(f),checks={})
    for rep in ["geometry","latent"]:
        archive=torch.load(OUT/f"direct_{rep}.pt",weights_only=True,map_location="cpu")
        tr=json.loads((OUT/f"direct_{rep}_training.json").read_text(encoding="utf8"))
        folds=pd.read_csv(OUT/f"direct_{rep}_folds.csv")
        assert (folds.last_maturity<folds.first_signal).all() and len(tr["training_dates"])==5*len(tr["training_weeks"])
        assert all(pd.to_datetime(tr["training_dates"])<pd.to_datetime(evaluated.day.min()))
        trained=set(tr["training_dates"])
        assert market.cal.loc[market.cal.day.isin(trained),"fully_known"].all()
        pred=pd.read_parquet(OUT/f"direct_{rep}_predictions.parquet")
        assert all(pred.groupby(["goal","schedule","seed"]).size()==len(evaluated))
        assert set(pred.seed)=={"ensemble",*(str(x) for x in SEEDS)}
        prob=pred[PROBS].to_numpy()
        assert np.isfinite(prob).all() and (prob>=0).all() and (prob<=1).all()
        np.testing.assert_allclose(prob.sum(1),1.,atol=3e-7)
        x=restore_inputs(f,archive,rep)
        poison=f.copy()
        for c in ["pnl4","away_pnl4","pnl_inf","away_pnl_inf","ret"]:
            poison[c]=np.where(f.split.ne("train"),100000.,f[c])
        xp=restore_inputs(poison,archive,rep)
        torch.testing.assert_close(x,xp,rtol=0.,atol=0.)
        index=pd.Index(f.id)
        groups=sorted(folds[folds.schedule.eq("weekly")].group.unique())
        adapted=0; frozen=0
        for name,weight in archive["states"].items():
            goal,seed=name.rsplit("_",1)
            model=nn.Linear(x.shape[1],3);model.load_state_dict(weight)
            g=pred[pred.goal.eq(goal)&pred.seed.eq(seed)&pred.schedule.eq("frozen")]
            guess=inference(model,x,index.get_indexer(g.id))
            np.testing.assert_allclose(guess,g[PROBS].to_numpy(),rtol=5e-5,atol=5e-6)
            frozen+=len(g)
            if seed!=str(SEEDS[0]):continue
            for group in (groups[0],groups[-1]):
                target=pd.Period(group,freq="W-SUN")
                chosen=[w for w,ok in market.complete.items() if ok and target-16<=w<target][-8:]
                model.load_state_dict(weight)
                objective="lower_half" if goal.startswith("lower_half") else "mean_week"
                fit(model,x,market.batch(chosen),objective,goal.endswith("at_least_two"),12,.003)
                s=pred[pred.goal.eq(goal)&pred.seed.eq(seed)&pred.schedule.eq("weekly")]
                s=s[pd.to_datetime(s.day).dt.to_period("W-SUN").eq(target)]
                np.testing.assert_allclose(inference(model,x,index.get_indexer(s.id)),s[PROBS].to_numpy(),
                                           rtol=2e-4,atol=2e-5)
                adapted+=len(s)
        out["checks"][rep]=dict(training_weeks=len(tr["training_weeks"]),training_dates=len(trained),
                                 input_dimensions=x.shape[1], embargoed_folds=len(folds),
                                 frozen_probabilities_reproduced=frozen,weekly_probabilities_retrained=adapted,
                                 all_outcome_poisoned_feature_equal=True,
                                 stored_model_sha=hashlib.sha256((OUT/f"direct_{rep}.pt").read_bytes()).hexdigest())
    (OUT/"direct_model_verification.json").write_text(json.dumps(out,indent=2),encoding="utf8")


if __name__=="__main__":
    with threadpool_limits(limits=1):run()
