"""Where the strictly prior reversal feature changes the primary encoder's financial choices."""
import argparse
import json
import numpy as np
import pandas as pd
from evaluate import auc
from ledger import HERE,RUN


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--pred",required=True)
    ap.add_argument("--name",required=True)
    ap.add_argument("--on",required=True)
    ap.add_argument("--off",required=True)
    args=ap.parse_args()
    data=RUN/"data"
    with np.load(data/"arrays.npz") as a:
        p_ext=a["p_break"]
    meta=pd.read_parquet(data/"meta.parquet")
    risk=np.full(len(meta),"unavailable",dtype=object)
    folds=json.loads((data/"folds.json").read_text())
    groups=meta.groupby(["scale","family"]).ngroup().to_numpy()
    indices=np.arange(len(groups))
    for fold in folds:
        for group in np.unique(groups):
            prev=(indices<fold["train_stop"]) & (groups==group) & np.isfinite(p_ext)
            future=(indices>=fold["test_start_idx"]) & (indices<fold["test_stop"]) & (groups==group)
            if prev.sum()<30:continue
            lo,hi=np.quantile(p_ext[prev],[1/3,2/3])
            p=p_ext[future]
            risk[future]=np.select([p<lo,p<=hi,p>hi],["low","middle","high"],default="unavailable")
    labels=pd.DataFrame(dict(origin_id=meta.origin_id,p_break_causal=p_ext,risk_bucket=risk))
    ledger=pd.read_parquet(HERE/"ledger.parquet")
    g=ledger[ledger.common].merge(labels,on="origin_id",validate="1:1")
    pred=pd.read_parquet(args.pred,columns=["origin_id","variant","p_follow"])
    for variant,col in [(args.on,"p_on"),(args.off,"p_off")]:
        q=pred[pred.variant.eq(variant)].rename(columns={"p_follow":col})
        if len(g[~g.origin_id.isin(q.origin_id)]):raise ValueError(f"missing {variant}")
        g=g.merge(q[["origin_id",col]],on="origin_id",validate="1:1")
    g["a_on"]=g.p_on>=.5;g["a_off"]=g.p_off>=.5
    g["cash_on"]=np.where(g.a_on,g.follow,g.opp)
    g["cash_off"]=np.where(g.a_off,g.follow,g.opp)
    out=[]
    for view,groups in [("all",[("all",g)]),("prior_risk",g.groupby("risk_bucket",observed=True)),
                        ("observed_later_exit",g.groupby("exit_reason",observed=True)),("base",g.groupby("base",observed=True))]:
        for value,h in groups:
            labels=h.y_follow.notna()
            t=h[labels]
            flipped=h.a_on.ne(h.a_off)
            out.append(dict(kind=view,value=value,origins=len(h),known=h.cash_on.count(),known_labels=len(t),
                 flipped=int(flipped.sum()),mean_p_break=h.p_break_causal.mean(),mean_p_shift=(h.p_on-h.p_off).mean(),
                 mean_abs_shift=(h.p_on-h.p_off).abs().mean(),
                 auc_on=auc(t.y_follow.to_numpy(),t.p_on.to_numpy()) if len(t) else np.nan,
                 auc_off=auc(t.y_follow.to_numpy(),t.p_off.to_numpy()) if len(t) else np.nan,
                 brier_on=np.mean((t.y_follow-t.p_on)**2),brier_off=np.mean((t.y_follow-t.p_off)**2),
                 net_on=h.cash_on.sum(),net_off=h.cash_off.sum(),known_delta=(h.cash_on-h.cash_off).sum()))
    pd.DataFrame(out).to_csv(HERE/(args.name+"_risk_interaction.csv"),index=False)
    print(args.name,len(out),"risk contrasts")


if __name__=="__main__":main()
