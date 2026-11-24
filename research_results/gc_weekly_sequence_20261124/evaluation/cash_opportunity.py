"""How each geometric head ranks an executable move of sufficient size by the real close."""
import argparse
import numpy as np
import pandas as pd
from evaluate import auc
from ledger import HERE


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--pred",required=True);ap.add_argument("--variant",required=True);ap.add_argument("--name",required=True)
    args=ap.parse_args()
    l=pd.read_parquet(HERE/"ledger.parquet")
    p=pd.read_parquet(args.pred)
    p=p[p.variant.eq(args.variant)]
    assert len(p)==len(l) and p.origin_id.is_unique
    d=l.merge(p[["origin_id","p_break","p_follow","p_reach","ev_follow","ev_invert"]],on="origin_id",validate="1:1")
    d["potential"]=d[["follow","opp"]].max(axis=1)
    d["estimated_cash"]=d[["ev_follow","ev_invert"]].max(axis=1)
    d["hit_kind"]=np.select([d.y_reach.eq(1),d.y_reach.eq(0)],["hit","none"],default="unknown")
    output=[];matrix=[]
    for name,g in [("common",d[d.common]),("all_fixed",d),*d.groupby("base")]:
        valid=g[g.follow.notna()&g.opp.notna()]
        for floor in [0,1,2,4]:
            opportunity=valid.potential.gt(0) if floor==0 else valid.potential.ge(floor)
            y=opportunity.astype(int).to_numpy()
            material=valid[opportunity]
            direction=(material.follow>material.opp).astype(int).to_numpy()
            for col in ["p_break","p_reach","estimated_cash"]:
                score=valid[col].to_numpy()
                finite=np.isfinite(score)
                value=auc(y[finite],score[finite])
                output.append(dict(account=name,cash_floor=floor,task="cash_opportunity",model_input=col,
                                   known=int(finite.sum()),positives=int(y[finite].sum()),auc=value))
            for col,x in [("p_follow",material.p_follow),("cash_margin",material.ev_follow-material.ev_invert)]:
                score=x.to_numpy()
                finite=np.isfinite(score)
                output.append(dict(account=name,cash_floor=floor,task="conditional_direction",model_input=col,
                           known=int(finite.sum()),positives=int(direction[finite].sum()),auc=auc(direction[finite],score[finite])))
            for kind,h in valid.assign(has_cash=opportunity).groupby("hit_kind"):
                matrix.append(dict(account=name,cash_floor=floor,hit_by_15=kind,observed=len(h),
                        has_profitable_side=h.has_cash.sum(),frequency=h.has_cash.mean(),
                        both_fail_floor=(~h.has_cash).sum(),avg_oracle_cash=h.potential.mean()))
    pd.DataFrame(output).to_csv(HERE/(args.name+"_cash_opportunity.csv"),index=False)
    pd.DataFrame(matrix).to_csv(HERE/"cash_opportunity_truth.csv",index=False)
    print(args.name,len(output),"reach vs executable opportunity tests")


if __name__=="__main__":main()
