"""Summarize all completed forward folds for a fixed organizer and compare learning targets."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .zone_models import trials
from .build import write_json
from experiments.amplitude_oracle_v1.run import sha256


def run(study,out):
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    specs=trials();qa=[];eco=[];files={}
    for f in sorted(study.glob("trial_*.parquet")):
        idx=int(f.stem[-3:]); (depth,it),target,rep=specs[idx]
        q=pd.read_csv(f.with_suffix(".csv"))
        d=pd.read_parquet(f)
        for sc in (180,360,540):
            for tilted in (False,True):
                a=q[q.scale.eq(sc)&q.tilted.eq(tilted)].copy()
                w=d[d.scale.eq(sc)&d.tilted.eq(tilted)]
                common=dict(trial=idx,depth=depth,iters=it,target=target,features=rep,scale=sc,tilted=tilted)
                qa.append(dict(**common,n=int(a.n.sum()),known=int(a.known.sum()),positive=int(a.positives.sum()),
                               auc_equal_fold=a.auc.mean(),auc_min=a.auc.min(),auc_max=a.auc.max(),
                               mean_ap=a.ap.mean(),prevalence=a.positives.sum()/max(1,a.known.sum()),brier=a.brier.mean()))
                for level,g in w.groupby("q"):
                    day=g.groupby("date").net.sum()/4
                    rng=np.random.default_rng(329)
                    ci=np.quantile(day.to_numpy()[rng.integers(0,len(day),(2000,len(day)))].sum(1),[.025,.975])
                    eco.append(dict(**common,q=level,attempts=int(g.attempt.sum()),fills=int(g.fill.sum()),
                                    unknown=int(g.unk.sum()),net_per_account=day.sum(),low=ci[0],high=ci[1]))
        files[f.name]=sha256(f)
    quality=pd.DataFrame(qa);quality.to_csv(out/"target_quality.csv",index=False)
    money=pd.DataFrame(eco);money.to_csv(out/"economic_filter.csv",index=False)
    # This organizer/architecture is a fixed reporting lens, not the best date/shape chosen after evaluation.
    primary=quality[quality.depth.eq(4)&quality.scale.eq(360)&~quality.tilted]
    primary.to_csv(out/"canonical_quality.csv",index=False)
    money[money.trial.isin(primary.trial)&money.scale.eq(360)&~money.tilted].to_csv(out/"canonical_economics.csv",index=False)
    write_json(out/"receipt.json",dict(trials=len(files),hashes=files,source=sha256(Path(__file__)),
        result=sha256(out/"canonical_quality.csv"),scope="61 pre-March validation dates; 4 separate 12-minute accounts; equal-fold discrimination, separate known cash."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("study",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.study,a.out)
