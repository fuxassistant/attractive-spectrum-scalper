"""Break calibration and target prevalence under training versus portfolio counting measures."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE=Path(__file__).resolve().parent


def weighting(d,mode):
    if mode=="each_slot":
        return np.ones(len(d))
    if mode=="each_date":
        return (1/d.groupby("date").origin_id.transform("size")).to_numpy()
    w=1/d.groupby(["date","scale","family"]).origin_id.transform("size")
    return (w/w.groupby(d.date).transform("sum")).to_numpy()


def main():
    m=pd.read_parquet(HERE/"meta.parquet")
    z=np.load(HERE/"arrays.npz");m["y"]=z["y_break"];m["y_dir"]=z["y_dir"][:,1]
    scores=pd.read_parquet(HERE/"break_calibrated.parquet")
    ledger=pd.read_parquet(HERE.parent/"evaluation/ledger.parquet",columns=["origin_id","common"])
    d=m.merge(scores[["origin_id","p","p_recent","prior","session_prior"]],on="origin_id",validate="one_to_one").merge(ledger,on="origin_id",validate="one_to_one")
    rows=[]
    for scope,pop in [("all_fixed",d),("common",d[d.common])]:
        g=pop.dropna(subset=["y"])
        for mode in ["each_slot","each_date","each_date_then_mechanic"]:
            w=weighting(g,mode)
            for p in ["p","p_recent","prior","session_prior"]:
                rows.append(dict(scope=scope,weight=mode,score=p,n=len(g),
                    share_re500=np.average(g.scale.eq(5),weights=w),observed=np.average(g.y,weights=w),
                    forecast=np.average(g[p],weights=w),brier=np.average((g[p]-g.y)**2,weights=w),
                    auc=roc_auc_score(g.y,g[p],sample_weight=w),mean_cash=np.average(g.follow,weights=w)))
    out=pd.DataFrame(rows);out.to_csv(HERE/"break_weight_profile.csv",index=False)
    grouped=d.dropna(subset=["y"]).groupby("date").y.agg(["size","mean"])
    (HERE/"break_activity_relation.json").write_text(json.dumps(
        dict(days=len(grouped),spearman_btw_daily_count_and_reverse_prevalence=grouped["size"].corr(grouped["mean"],method="spearman")),indent=2),encoding="utf-8")
    print(out[out.score.isin(["p","p_recent"])].round(4).to_string(index=False))


if __name__=="__main__": main()
