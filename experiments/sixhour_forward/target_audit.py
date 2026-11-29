"""Separate band jumps, quote gaps, recorded trades and same-entry execution differences."""
import numpy as np
import pandas as pd
from numba import njit

from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at
from experiments.poi_reversal_cost.report import account
from .gc_scale import DEST


@njit
def unclear(book,stamp,deadline,side,center,band):
    raw,t,b,a,seg=book;i=index_at(raw,t,seg,stamp)
    for j in range(i,np.searchsorted(t,deadline)):
        if seg[j]!=seg[i]:return 1,t[max(i,j-1)],t[j],np.nan,np.nan
        z=(b[j]+a[j])/20.-center
        if abs(z)<=band+1e-8:return 2,t[max(i,j-1)],t[j],np.nan,np.nan
        if side*z>band+1e-8:
            prior=max(i,j-1)
            return 3,t[prior],t[j],(b[prior]+a[prior])/20.,(b[j]+a[j])/20.
    return 4,-1,-1,np.nan,np.nan


def run():
    root=DEST/"target_meaning"
    f=pd.read_parquet(DEST/"scores.parquet").query("bank=='clock' and available_vol>0").copy()
    x=pd.read_parquet(root/"print_existence.parquet")[["id","scale","printed"]]
    f=f.merge(x,on=["id","scale"],validate="one_to_one")
    unresolved=[]
    for day,p in f[f.returns.isna()].groupby("day"):
        book=tape(day)
        for r in p.itertuples():
            code,prev,when,before,after=unclear(book,r.signal,r.deadline,r.side,r.center,.5*r.unit)
            assert code in (1,3,4)
            unresolved.append(dict(id=r.id,day=day,scale=r.scale,code=code,prior_ns=prev,event_ns=when,
                                   prior_mid=before,after_mid=after,first_print_to_deadline=r.printed,
                                   first_print_in_jump_interval=code==3 and prev<=r.printed<=when))
    bad=pd.DataFrame(unresolved);bad.to_csv(root/"unknown_reasons.csv",index=False)
    f=f.merge(bad[["id","scale","code"]],on=["id","scale"],how="left",validate="one_to_one")
    f["physical"]=np.select([f.returns.eq(1),f.returns.eq(0),f.code.eq(3)],["mid_inside","expired","mid_jump"],default="gap")
    f["all"]=True
    rows=[]
    for (era,scale),g in f.groupby(["period","scale"]):
        for plan in ("all","wide","strict"):
            for physical,p in g[g[plan]].groupby("physical"):
                rows.append(dict(period=era,scale=scale,plan=plan,physical=physical,n=len(p),print_inside=p.printed.ge(0).sum(),
                                 no_print_recorded=p.printed.lt(0).sum()))
    pd.DataFrame(rows).to_csv(root/"physical_and_print.csv",index=False)
    orders=f.merge(pd.read_parquet(root/"orders.parquet"),on=["id","scale"],validate="one_to_many")
    comparisons=[]
    for (era,scale,risk),g in orders.groupby(["period","scale","policy_stop"]):
        for plan in ("all","wide","strict"):
            p=g[g[plan]]
            base=account(p[p.trigger=="literal"]).set_index("id")
            for name in ("mid_through","executable_through","observed_print"):
                policy=p[p.trigger==name].set_index("id").loc[base.index]
                valid=base.pnl.notna()&policy.pnl.notna()
                delta=(policy.pnl-base.pnl)[valid]
                comparisons.append(dict(period=era,scale=scale,policy_stop=risk,plan=plan,trigger=name,original_entries=len(base),
                                        pair_known=len(delta),timing_changed=(policy.end[valid]!=base.end[valid]).sum(),
                                        delta_gt_one=delta.abs().gt(1+1e-8).sum(),base=base.pnl[valid].sum(),
                                        alternative=policy.pnl[valid].sum(),paired_delta=delta.sum(),
                                        worst_difference=delta.min(),best_difference=delta.max()))
    pd.DataFrame(comparisons).to_csv(root/"same_entries.csv",index=False)


if __name__=="__main__":run()
