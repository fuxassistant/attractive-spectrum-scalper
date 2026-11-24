"""Week-level stability of choosing the maximum-cost-adjusted controller from a development panel."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from .profit_sequence_data import save_json


def audit_rank(folder,draws=5000):
    q=pd.read_parquet(folder/"candidate_days.parquet")
    eligible=pd.read_csv(folder/"family_scores.csv").query("eligible").candidate.tolist()
    priority={"HARD":0,"TIGHT":1,"FIXED_TRAIN":2}
    names=sorted(eligible,key=lambda k:(priority.get(k,3),k))
    panel=q[q.candidate.isin(names)].pivot(index="date",columns="candidate",values="delta_per_gate")[names]
    z=panel.to_numpy(dtype=float)
    if not np.isfinite(z).all():raise ValueError("Different development supports")
    groups,inv=np.unique(pd.to_datetime(panel.index).to_period("W").astype(str),return_inverse=True)
    n=len(groups)
    sums=np.vstack([z[inv==i].sum(0) for i in range(n)])
    sizes=np.bincount(inv,minlength=n)
    rng=np.random.default_rng(11183)
    sampled=rng.integers(0,n,size=(draws,n))
    counts=np.stack([(sampled==i).sum(1) for i in range(n)],axis=1)
    outbag=counts==0
    ok=outbag.any(1)
    counts,outbag=counts[ok],outbag[ok]
    inside=(counts@sums)/(counts@sizes)[:,None]
    outside=(outbag@sums)/(outbag@sizes)[:,None]
    selected=np.round(inside,8).argmax(1)
    ix=np.arange(len(selected))
    win_in=inside[ix,selected]
    win_out=outside[ix,selected]
    opt=int(np.round(z.mean(0),8).argmax())
    trials=pd.DataFrame(dict(draw=ix,selected=np.asarray(names)[selected],retained_weeks=(counts>0).sum(1),
        test_sessions=outbag@sizes,inbag_gain=win_in,oob_gain=win_out,optimism=win_in-win_out))
    trials.to_parquet(folder/"week_selection_bootstrap.parquet",index=False)
    trials.groupby("selected").agg(draws=("draw","size"),inbag_mean=("inbag_gain","mean"),
        oob_mean=("oob_gain","mean"),oob_positive_fraction=("oob_gain",lambda s:(s>0).mean())).sort_values("draws",ascending=False).to_csv(folder/"winner_stability.csv")
    leave=[]
    for j,w in enumerate(groups):
        score=(sums.sum(0)-sums[j])/(len(z)-sizes[j])
        k=int(np.round(score,8).argmax())
        leave.append(dict(omitted_week=w,model=names[k],same_as_full=(k==opt),train_mean=score[k],omitted_mean=sums[j,k]/sizes[j],
            full_winner_omitted=sums[j,opt]/sizes[j],omitted_sessions=sizes[j]))
    pd.DataFrame(leave).to_csv(folder/"leave_one_week_out.csv",index=False)
    summary=dict(eligible=len(names),sessions=len(z),weeks=n,bootstrap_draws=len(trials),full_winner=names[opt],
        full_mean=z.mean(0)[opt],winner_fraction=float((selected==opt).mean()),leave_week_winner_unchanged=int(sum(v["same_as_full"] for v in leave)),
        oob_mean=float(win_out.mean()),oob_median=float(np.median(win_out)),oob_positive_fraction=float((win_out>0).mean()),
        oob_q025=float(np.quantile(win_out,.025)),oob_q975=float(np.quantile(win_out,.975)),
        mean_inbag_optimism=float((win_in-win_out).mean()),note="Resampling already out-of-fold development weeks measures model-rank dependence. It is separate from chronological monthly transfer and from March/April prospective scoring.")
    save_json(folder/"selection_stability.json",summary)
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selection",type=Path,required=True)
    a=p.parse_args()
    print(audit_rank(a.selection))
