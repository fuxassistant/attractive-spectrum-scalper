"""How much of the treatment target is nonzero, and on which actionable historical gates?"""
from pathlib import Path

from . import profit_sequence_model as M
import numpy as np
import pandas as pd

from .profit_sequence_data import DEST,ORDERS


def robust_stats(meta,raw):
    valid=np.isfinite(raw).all(axis=(1,2))
    x=meta[valid].copy()
    pay=raw[valid,:,0].astype(float)
    delta=pay-pay[:,[0]]
    risk=x.risk.to_numpy()
    eps=1e-5
    x["hard_net"]=pay[:,0]
    x["n_improve"]=(delta>eps).sum(axis=1)
    x["n_hurt"]=(delta<-eps).sum(axis=1)
    x["oracle_gain"]=delta.max(axis=1)
    x["worst_loss"]=delta.min(axis=1)
    x["gross_span_mid"]=delta.max(axis=1)-delta.min(axis=1)
    x["uplift_quarter_r"]=(delta.max(axis=1)>=.25*risk)
    x["distinct_payoffs"] = [len(np.unique(np.round(r,4))) for r in delta]
    x["gate_type"]=np.select([x.n_improve.eq(0)&x.n_hurt.eq(0),x.n_improve.eq(0),
        x.n_hurt.eq(0)],["same_money","only_harm","only_benefit"],default="mixed")
    arms=[]
    for j,name in enumerate(ORDERS[1:],1):
        y=delta[:,j]
        change=np.abs(y)>eps
        arms.append(dict(policy=name,n=len(x),changed_fraction=change.mean(),improved_fraction=(y>eps).mean(),
            harmed_fraction=(y<-eps).mean(),mean_delta=y.mean(),mean_conditional=y[change].mean() if change.any() else np.nan,
            median_abs_if_changed=np.median(abs(y[change])) if change.any() else np.nan,
            loss_quarter_r=(y<-.25*risk).mean(),gain_quarter_r=(y>.25*risk).mean(),
            mean_changed_usd_loss=y[y<-eps].mean(),mean_changed_usd_gain=y[y>eps].mean()))
    return x,pd.DataFrame(arms)


def main(root=DEST):
    root=Path(root)
    dates=sorted(d.name for d in (root/"tapes").iterdir() if d.name[:2]=="20" and d.name<"2026-03-01")
    # Only metadata is needed. March/April outcome data remain unopened.
    meta=pd.concat([pd.read_parquet(root/"tapes"/d/"meta.parquet") for d in dates],ignore_index=True)
    raw=M.read_raw(meta)
    x,arms=robust_stats(meta,raw)
    out=root/"development_target_audit"
    out.mkdir(exist_ok=True)
    x["month"]=x.date.str.slice(0,7)
    train=x[x.date<"2026-02-01"]
    to_bin=["live_age","target_left_r","width","live_adverse_r","entry_delay"]
    for col in to_bin:
        cuts=np.unique(train[col].quantile([.25,.5,.75]))
        x[col+"_train_bin"]=np.searchsorted(cuts,x[col].to_numpy(),side="right")
    x["seen_period"]=np.where(x.date<"2026-02-01","oct_jan","feb")
    groups=["month","gate_type","scale_s","target_frac","side"]+[c+"_train_bin" for c in to_bin]
    stats=[]
    for col in groups:
        for (period,cell),g in x.groupby(["seen_period",col]):
            stats.append(dict(period=period,field=col,value=cell,days=g.date.nunique(),n=len(g),
                gate_clocks=g.gate_ns.nunique(),origin_clocks=g.origin_ns.nunique(),
                same_money=g.gate_type.eq("same_money").mean(),
                any_improve=g.n_improve.gt(0).mean(),any_hurt=g.n_hurt.gt(0).mean(),
                mean_oracle_increment=g.oracle_gain.mean(),mean_worst_increment=g.worst_loss.mean(),
                delta_quarter_r_possible=g.uplift_quarter_r.mean()))
    pd.DataFrame(stats).to_csv(out/"opportunity_strata.csv",index=False)
    arms.to_csv(out/"arm_opportunity.csv",index=False)
    x.groupby(["month","gate_type"]).agg(rows=("side","size"),origin_clocks=("origin_ns","nunique"),
        native_gate_times=("gate_ns","nunique"),mean_oracle_gain=("oracle_gain","mean")).reset_index().to_csv(out/"class_counts.csv",index=False)
    print("Development only",len(meta),len(x),x.gate_type.value_counts().to_dict(),
          "potential mean",x.oracle_gain.mean(),"unique gate times",x.gate_ns.nunique(),flush=True)
    print(arms[["policy","changed_fraction","mean_delta","mean_conditional"]].to_string(index=False))


if __name__=="__main__":
    main()
