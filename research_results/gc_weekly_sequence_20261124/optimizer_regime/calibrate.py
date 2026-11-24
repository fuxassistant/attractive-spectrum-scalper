"""Does an LR benefit survive a calibration-only control that cannot learn a new ordering?"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
sys.path.insert(0,str(RUN / "evaluation"))
import evaluate

SLOPES = np.array([0., .125, .25, .5, 1., 2.])
CANDIDATES = {"mamba": ["mamba_core","mamba_lr_low","mamba_mean_cycle_lr","mamba_decay_cycle",
                         "mamba_batch256","mamba_batch256_double","mamba_two_layers","mamba_dropout25"],
              "lstm": ["base","step_lr","low_lr","small_batch","two_layers","dropout0","dropout35"]}


def controls(old, now):
    if old.empty:
        return 0., 0., 0.
    assert old.signal_ns.max() + 1801_000_000_000 < now.signal_ns.min()
    old = old.dropna(subset=["y_follow"])
    y = old.y_follow.to_numpy()
    x = old.x.to_numpy()
    # Give every historical week equal weight and shrink its combined intercept
    # with 50 neutral virtual rows, scaled to the mean weekly row count.
    counts = old.groupby("idx").size()
    w = counts.mean()/old.idx.map(counts).to_numpy()
    prev = (w@y + 25)/(w.sum()+50)
    constant = logit(prev)
    best = None
    for slope in SLOPES:
        lo, hi = -4., 4.
        for _ in range(22):
            b = (lo+hi)/2
            if np.average(expit(b+slope*x),weights=w) > prev:
                hi = b
            else:
                lo = b
        b = (lo+hi)/2
        score = np.average(np.logaddexp(0.,b+slope*x) - y*(b+slope*x),weights=w)
        if best is None or score < best[0]:
            best = (score, slope, b)
    return constant, best[1], best[2]


def assess():
    ledger = pd.read_parquet(RUN/"evaluation/ledger.parquet",columns=["origin_id","signal_ns","week","y_follow","common","follow","opp"])
    ledger = ledger[ledger.common].copy()
    labels = sorted(ledger.week.unique());ledger["idx"] = ledger.week.map(dict(zip(labels,range(len(labels)))))
    summary=[];weekly=[];pairs=[]
    for family,names in CANDIDATES.items():
        scores=pd.read_parquet(RUN/family/"predictions.parquet",columns=["origin_id","variant","p_follow"],
                               filters=[("variant","in",names)])
        for variant,g in scores.groupby("variant"):
            if len(g)!=44200:continue
            d=ledger.merge(g,on="origin_id",validate="one_to_one")
            d["x"]=logit(d.p_follow.to_numpy(dtype=float).clip(1e-7,1-1e-7))
            for week,now in d.groupby("idx"):
                old=d[d.idx.between(max(0,week-8),week-1)]
                prior,slope,intercept=controls(old,now)
                methods={"raw":now.x, "half":now.x*.5, "neutral":np.zeros(len(now)),
                         "past_frequency":np.full(len(now),prior), "calibrated":intercept+slope*now.x}
                for method,log_odds in methods.items():
                    x=np.asarray(log_odds);known=now.y_follow.notna().to_numpy()
                    cash=np.where(x>=0,now.follow,now.opp)
                    lab=now.y_follow.to_numpy()[known];score=x[known]
                    weekly.append(dict(family=family,variant=variant,method=method,week=week,n=len(lab),
                        side_ll=(np.logaddexp(0,score)-lab*score).mean(),
                        auc=roc_auc_score(lab,score) if len(np.unique(lab))>1 else np.nan,
                        net=np.nansum(cash),sum_confidence=np.abs(expit(x)-.5).sum(),slots=len(now),
                        ref_logit=prior,slope=slope,intercept=intercept))
    w=pd.DataFrame(weekly)
    assert len(w)>0 and (w.groupby(["family","variant","method"]).size()==44).all()
    for (family,variant,method),g in w.groupby(["family","variant","method"]):
        z=g[g.week>=4]
        summary.append(dict(family=family,variant=variant,method=method,mean_week_ll_44=g.side_ll.mean(),
                    after_warmup_ll=z.side_ll.mean(),mean_within_week_auc_44=g.auc.mean(),
                    mean_confidence=g.sum_confidence.sum()/g.slots.sum(),net=g.net.sum(),
                    warm_weeks_neutral=(z.slope==0).sum(),warm_median_slope=z.slope.median()))
    for (family,method),g in w.groupby(["family","method"]):
        ref="base" if family=="lstm" else "mamba_core"
        mat=g.pivot(index="week",columns="variant",values="side_ll")
        for variant in mat:
            diff=(mat[variant]-mat[ref]);lo,hi=evaluate.ci(diff)
            pairs.append(dict(family=family,method=method,variant=variant,reference=ref,
                 delta=diff.mean(),lo=lo/len(diff),hi=hi/len(diff)))
    w.to_csv(HERE/"calibration_weeks.csv",index=False)
    result=pd.DataFrame(summary);result.to_csv(HERE/"calibration_summary.csv",index=False)
    pd.DataFrame(pairs).to_csv(HERE/"calibration_pairs.csv",index=False)
    print(result.query("variant in ['base','step_lr','mamba_core','mamba_lr_low'] and method in ['raw','calibrated','past_frequency']"
        )[["variant","method","mean_week_ll_44","warm_weeks_neutral","warm_median_slope"]].round(6).to_string(index=False))


if __name__=="__main__":
    assess()
