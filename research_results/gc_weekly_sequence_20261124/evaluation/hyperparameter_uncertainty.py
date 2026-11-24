"""Paired circular four-week max-t intervals across predeclared fixed hyperparameter recipes."""
import argparse
import numpy as np
import pandas as pd
from ledger import HERE


GRIDS={
    "lstm":("base",["no_break_feature","two_layers","dropout0","dropout35","small_batch","low_lr",
                     "step_lr","wide","money_gradient","orderless"]),
    "mamba":("mamba_core",["mamba_no_break","mamba_two_layers","mamba_dropout0","mamba_dropout25",
                           "mamba_batch256","mamba_lr_low","mamba_lr_high","mamba_decay_cycle",
                           "mamba_decay_calendar","mamba_lighter_aux","mamba_direction_only",
                           "mamba_cash_heavier","mamba_recent_only","mamba_fresh"])
}


def intervals(measures):
    # Preserve paired calendar correlation among every tested candidate in a draw.
    mat=measures.to_numpy()
    size=len(mat)
    rng=np.random.default_rng(728)
    starts=rng.integers(size,size=(5000,(size+3)//4))
    drawn=((starts[:,:,None]+np.arange(4)[None,None,:])%size).reshape(5000,-1)[:,:size]
    means=mat[drawn].mean(axis=1)
    observed=mat.mean(axis=0)
    s=means.std(axis=0,ddof=1)
    stable=s>1e-14
    critical=np.quantile(np.abs((means[:,stable]-observed[None,stable])/s[None,stable]).max(axis=1),.95) if stable.any() else np.nan
    return pd.DataFrame(dict(variant=measures.columns,mean=observed,
       marginal_lo=np.quantile(means,.025,axis=0),marginal_hi=np.quantile(means,.975,axis=0),
       simultaneous_lo=observed-critical*s,simultaneous_hi=observed+critical*s,
       t_star=critical,n_family=len(observed),weeks=size,
       favourable_weeks=(mat>0).sum(axis=0),last12=mat[-12:].mean(axis=0),
       earlier=mat[:-12].mean(axis=0)))


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--family",choices=list(GRIDS),required=True)
    args=ap.parse_args()
    root,grid=GRIDS[args.family]
    economics=pd.read_parquet(HERE/f"{args.family}_economics.parquet")
    teachers=pd.read_parquet(HERE/f"{args.family}_teachers.parquet")
    blocks=[]
    for raw,value,metric,better in [
            (economics[economics.rule=="side50"],"net","side50_cash",1),
            (teachers[teachers["head"]=="direction15"],"brier","direction_brier",-1),
            (teachers[teachers["head"]=="direction15"],"auc","direction_auc",1)]:
        h=raw[raw.week.str.fullmatch(r"\d{4}-\d{2}-\d{2}")&raw.account.eq("common")]
        h=h.pivot(index="week",columns="variant",values=value).sort_index()
        assert len(h)==44 and h[root].notna().all()
        present=[c for c in grid if c in h and h[c].notna().all()]
        if not present:continue
        diff=h[present].sub(h[root],axis=0)*better
        frame=intervals(diff)
        frame.insert(0,"reference",root)
        frame.insert(0,"metric",metric)
        if metric=="side50_cash":
            for col in ["mean","marginal_lo","marginal_hi","simultaneous_lo","simultaneous_hi"]:frame[col]*=44
        frame["unit"]="sum_USD/oz_for_44_weeks" if metric=="side50_cash" else "equal_week_metric"
        blocks.append(frame)
    out=pd.concat(blocks,ignore_index=True)
    out.to_csv(HERE/f"{args.family}_hyperparameter_uncertainty.csv",index=False)
    print(args.family,len(out),"paired intervals; positive is better")


if __name__=="__main__":main()
