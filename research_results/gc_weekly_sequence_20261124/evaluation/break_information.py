"""With the same historical frequency table, replace a latent branch by a forecast or its realized value."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from ledger import HERE, RUN, experimental_risks


def prior(rows, outcome):
    """Three possible observed outcomes, equal Jeffreys pseudocount and an explicit missing mask."""
    valid=np.isfinite(outcome[rows])
    counts=np.bincount(outcome[rows][valid].astype(int), minlength=3)
    return (counts+.5)/(counts.sum()+1.5)


def main():
    root=RUN/"data"
    with np.load(root/"arrays.npz") as arrays:
        origin=arrays["origin_id"]
        y=arrays["y_break"].astype(float)
        f=arrays["y_dir"][:,1].astype(float)
        r=arrays["y_reach"][:,1].astype(float)
        prob=arrays["p_break"].astype(float)
        pay=np.column_stack([arrays["cash_follow"],arrays["cash_invert"]]).astype(float)
    outcome=np.where(r==0,2.,np.where(f==1,0.,np.where(f==0,1.,np.nan)))
    meta=pd.read_parquet(root/"meta.parquet")
    np.testing.assert_array_equal(meta.origin_id,origin)
    neural=experimental_risks(meta)
    rec_file=root/"break_calibrated.parquet"
    recent=None
    if rec_file.exists():
        score=pd.read_parquet(rec_file,columns=["origin_id","p","p_recent"]).set_index("origin_id",verify_integrity=True)
        future_ids=meta.loc[meta.fold_id.ge(0),"origin_id"]
        np.testing.assert_allclose(score.loc[future_ids,"p"],prob[meta.fold_id.ge(0)],equal_nan=True)
        recent=meta.origin_id.map(score.p_recent).to_numpy()
        assert np.isfinite(recent[meta.fold_id.ge(0)]).all()
    ledger=pd.read_parquet(HERE/"ledger.parquet").set_index("origin_id")
    test=meta.fold_id.ge(0)
    samples=ledger.loc[meta.loc[test,"origin_id"]]
    for target,values in [(y,"y_break"),(f,"y_follow"),(r,"y_reach")]:
        np.testing.assert_allclose(target[test],samples[values],equal_nan=True)
    folds=json.loads((root/"folds.json").read_text())
    indices=np.arange(len(y))
    groups=meta.groupby(["side","scale","family"],observed=True).ngroup().to_numpy()
    outputs=[]; supports=[]
    for fold in folds:
        last=fold["train_stop"]; left=fold["test_start_idx"]; right=fold["test_stop"]
        before=indices<last;future=(indices>=left)&(indices<right)
        assert float(meta.loc[before,"label_available_ns"].max())<meta.signal_ns.iat[left]
        for group in sorted(set(groups[future])):
            break_known=before & (groups==group) & np.isfinite(y)
            valid=break_known & np.isfinite(outcome)
            subset=future & (groups==group)
            masks=[valid & (y==0),valid & (y==1)]
            branch=np.array([prior(m,outcome) for m in masks])
            cash_masks=[break_known & (y==label) & np.isfinite(pay).all(axis=1) for label in [0,1]]
            avg=np.array([pay[m].mean(axis=0) if m.any() else pay[break_known].mean(axis=0) for m in cash_masks])
            prior_p=(y[break_known].sum()+.5)/(break_known.sum()+1)
            realized=y[subset]
            pp=prob[subset]
            missing=np.isnan(pp)
            geodata=dict(fold=fold["test_start"],group=int(group),scale=meta.loc[subset,"scale"].iat[0],
                         family=meta.loc[subset,"family"].iat[0],side=int(meta.loc[subset,"side"].iat[0]),
                         train=len(y[valid]),train_break=int(y[valid].sum()),future=int(subset.sum()),
                         train_p_break=float(prior_p),prior_source_end_ns=int(meta.signal_ns.iat[last-1]))
            supports.append(dict(**geodata,follow_given_break=branch[1,0]/branch[1,:2].sum(),
                                  follow_given_timer=branch[0,0]/branch[0,:2].sum(),
                                  timer_follow_cash=avg[0,0],break_follow_cash=avg[1,0],
                                  timer_invert_cash=avg[0,1],break_invert_cash=avg[1,1],
                                  future_p_missing=int(missing.sum()),future_break_unknown=int(np.isnan(realized).sum())))
            sources=[
                ("prior_only",np.full(subset.sum(),prior_p)),
                ("archived_break",np.where(missing,prior_p,pp)),
                ("oracle_break",np.where(np.isnan(realized),prior_p,realized)),
            ]
            if recent is not None:sources.append(("past_calibrated_break",recent[subset]))
            sources.extend((family+"_break",values[subset]) for family,values in neural.items())
            for variant,p in sources:
                mixture=(1-p[:,None])*branch[0]+p[:,None]*branch[1]
                expected_cash=(1-p[:,None])*avg[0]+p[:,None]*avg[1]
                outputs.append(pd.DataFrame(dict(variant=variant,origin_id=origin[subset],fold=fold["test_start"],
                       p_follow=mixture[:,0]/mixture[:,:2].sum(axis=1),p_reach=mixture[:,:2].sum(axis=1),
                       p_break=p,ev_follow=expected_cash[:,0],ev_invert=expected_cash[:,1],
                       oracle_unavailable=np.isnan(realized))))
    pd.concat(outputs,ignore_index=True).to_parquet(HERE/"break_mixture_predictions.parquet",index=False)
    pd.DataFrame(supports).to_csv(HERE/"break_mixture_train_counts.csv",index=False)
    print(len(sources),"sources of branch probability. Each has",len(origin)-folds[0]["test_start_idx"],"test forecasts.")


if __name__=="__main__":main()
