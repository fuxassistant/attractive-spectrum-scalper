"""Primary timing, reach and conditional side discrimination under all three horizons."""
import argparse
import numpy as np
import pandas as pd
from evaluate import auc
from ledger import HERE,RUN


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--name",choices=["lstm","mamba"],required=True)
    args=ap.parse_args()
    lstm=args.name=="lstm"
    first="base" if lstm else "mamba_core"
    prediction_file=RUN/args.name/"predictions.parquet"
    p=pd.read_parquet(prediction_file)
    p=p[p.variant.eq(first)].set_index("origin_id",verify_integrity=True)
    ledger=pd.read_parquet(HERE/"ledger.parquet")
    np.testing.assert_array_equal(np.sort(ledger.origin_id),np.sort(p.index))
    with np.load(RUN/"data/arrays.npz") as a:
        all_ids=a["origin_id"]
        indexes=pd.Index(all_ids).get_indexer(ledger.origin_id)
        assert (indexes>=0).all()
        reach=a["y_reach"][indexes]
        direction=a["y_dir"][indexes]
    p=p.loc[ledger.origin_id]
    weeks=ledger.week.to_numpy()
    specs=[("reach",reach,["reach5","p_reach","reach30"] if lstm else ["p_reach5","p_reach","p_reach30"]),
           ("direction",direction,["dir5","p_follow","dir30"] if lstm else ["p_follow5","p_follow","p_follow30"])]
    out=[]
    for account,allowed in [("all_fixed",np.ones(len(p),bool)),("common",ledger.common.to_numpy())]:
        for target,ys,fields in specs:
            for idx,horizon in enumerate([5,15,30]):
                field=fields[idx]
                y=ys[:,idx]
                scores=p[field].to_numpy()
                mask=allowed & np.isfinite(y)&np.isfinite(scores)
                weekly=[]
                for week in np.unique(weeks):
                    s=mask & (weeks==week)
                    if s.any():weekly.append(auc(y[s],scores[s]))
                vals=y[mask];prob=scores[mask]
                qq=np.clip(prob.astype(float),1e-8,1-1e-8)
                ll=(-vals*np.log(qq)-(1-vals)*np.log1p(-qq)).mean()
                geo=reach[:,idx]
                hit=allowed & (geo==1)
                assert target!="direction" or np.all(geo[mask]==1)
                out.append(dict(architecture=args.name,variant=first,account=account,horizon=horizon,target=target,
                          slots=int(allowed.sum()),known=int(mask.sum()),hits=int(hit.sum()),
                          no_touch=int((allowed & (geo==0)).sum()),missing_reach=int((allowed&~np.isfinite(geo)).sum()),
                          physical_prevalence=vals.mean(),mean_forecast=prob.mean(),auc=auc(vals,prob),
                          brier=np.square(vals-prob).mean(),logloss=ll,mean_week_auc=np.nanmean(weekly),
                          valid_weeks=int(np.isfinite(weekly).sum())))
    pd.DataFrame(out).to_csv(HERE/(args.name+"_horizons.csv"),index=False)
    print(args.name,len(out),"cross-horizon contrasts checked.")


if __name__=="__main__":main()
