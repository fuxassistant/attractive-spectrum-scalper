"""Matched weekly LSTMs for the simultaneous five-clock Renko packet map."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
sys.path.insert(0,str(RUN/"evaluation"))
sys.path.insert(0,str(RUN/"path"))
import evaluate
import online

CONFIGS = {"own":[], "trend":list(range(5)), "effort":list(range(8)),
           "zones":list(range(8,14)), "all":list(range(14)), "all_nobreak":list(range(14)),
           "own_seed2":[], "all_seed2":list(range(14)), "all_nobreak_seed2":list(range(14)),
           "mask_only":list(range(14))}


def fit(chosen):
    t,ids,folds = online.get_data()
    original = t["b"][:,-8:]
    del t["bset"]
    a = np.load(HERE/"sequence.npz")
    np.testing.assert_array_equal(a["origin_id"],ids)
    raw = a["seq"]
    stop = folds[0]["train_stop"]
    # Normalize the clocks separately; limit temporary memory to one clock.
    width = 2*raw.shape[-1]
    extras = torch.empty((len(ids),8,width*raw.shape[2]))
    for s in range(raw.shape[2]):
        extras[:,:,width*s:width*(s+1)] = torch.from_numpy(online.normalize(raw[:,:,s,:],stop,2))
    for name in chosen:
        if (HERE/"trained"/name/"predictions.parquet").exists():
            continue
        visible = np.zeros(extras.shape[-1],bool)
        for s in range(raw.shape[2]):
            for ch in CONFIGS[name]:
                visible[width*s+ch] = name!="mask_only"
                visible[width*s+ch+raw.shape[-1]] = True
        t["b"] = torch.cat([original,extras*torch.from_numpy(visible)],dim=2).contiguous()
        online.VARIANTS[name] = dict(bricks=True,penalty=1.5,no_break="nobreak" in name,
                                     seed=919 if name.endswith("seed2") else 173)
        online.run(name,t,ids,folds,folder=HERE/"trained")


def summarize():
    econ,metrics,controls = [],[],[]
    ledger = pd.read_parquet(RUN/"evaluation/ledger.parquet")
    for source in ["own","own_seed2"]:
        ref = pd.read_parquet(HERE/"trained"/source/"predictions.parquet",
                              columns=["origin_id","p_follow"]).rename(columns={"p_follow":"reference_"+source})
        ledger = ledger.merge(ref,on="origin_id",validate="one_to_one")
    for name in CONFIGS:
        p = pd.read_parquet(HERE/"trained"/name/"predictions.parquet").rename(columns={
            "p_move":"p_reach","score_follow":"ev_follow","score_invert":"ev_invert"})
        source = evaluate.check_prediction(p,ledger,name,False)
        evaluate.evaluate(source,name,econ,metrics,by_family=False)
        g = source[source.common & source.y_follow.notna()]
        for subset,d in [("all",g),*g.groupby("base")]:
            truth = d.y_follow.eq(1)
            def ll(p):
                return -np.log(np.where(truth,p,1-p).clip(1e-7,1))
            reference=d.reference_own_seed2 if name.endswith("seed2") else d.reference_own
            change = pd.Series(ll(reference)-ll(d.p_follow),index=d.index).groupby(d.week).mean()
            lo,hi = evaluate.ci(change)
            controls.append(dict(model=name,subset=subset,known=len(d),auc=roc_auc_score(truth,d.p_follow),
                weekly_ll_gain=change.mean(),lo=lo/len(change),hi=hi/len(change)))
    pd.DataFrame(controls).to_csv(HERE/"comparison.csv",index=False)
    pd.DataFrame(econ).to_parquet(HERE/"economics.parquet",index=False)
    pd.DataFrame(metrics).to_parquet(HERE/"metrics.parquet",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("variants",nargs="*")
    parser.add_argument("--report",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.report:
        summarize()
    else:
        fit(args.variants or list(CONFIGS))
        if all((HERE/"trained"/v/"predictions.parquet").exists() for v in CONFIGS):
            summarize()
