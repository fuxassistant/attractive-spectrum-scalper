"""Compare activity nominations, first-cross choices and paid outcomes on one origin clock."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from .features import OUT,NS
from .active_break import ACTIVE
from .models import encode,forecasts,TRAIN_END,partition
from .event_models import read as origin
from .event_eval import hash_coin
from .evaluate import ledger,weeks


def read():
    f=pd.concat([pd.read_parquet(p) for p in sorted(ACTIVE.glob("*.parquet"))],ignore_index=True)
    s=pd.concat([pd.read_parquet(p) for p in sorted((ACTIVE/"states").glob("*.parquet"))],ignore_index=True)
    assert len(f)==4*60628 and not f.duplicated(["uid","basis","mark"]).any()
    o=origin()[["uid","side","tempo","w60_signed","w60_efficiency","spread_now","dwell_dist","volume_dist"]]
    f=f.merge(o,on="uid",validate="many_to_one").merge(s,on=["uid","basis","mark"],how="left",validate="one_to_one")
    assert f["align"].notna().eq(f.state==1).all()
    f["split"]=f.date.map(partition)
    return f


def train(f):
    res=[]
    for (basis,mark),g in f[f.state==1].groupby(["basis","mark"]):
        z=g.sort_values(["date","trigger"]).copy();z["decision_ns"]=z.trigger
        z["maturity"]=z.trigger+120*NS+200_000_000
        cols=["unit","step","age","activate_side","align","jump","spread","dwell_gap","volume_gap"]
        rest=[k for k in z if k.startswith(("s5_","s30_","s60_"))]
        for tier,xcols in (("geometry",cols),("flow",cols+rest+["tempo","w60_signed","w60_efficiency","spread_now"])):
            x=encode(z,xcols)
            for arm in ("30s","sym","runner"):
                for sign in ("follow","fade"):
                    y=z[sign+"_"+arm].to_numpy()
                    pr=forecasts(x,z,np.clip(y,-20,20))
                    f.loc[z.index,f"{tier}_{sign}_{arm}"]=pr[:,1]
                    for split in ("test","sep"):
                        m=z.split.eq(split).to_numpy()&np.isfinite(y)
                        p=pr[m,1];v=y[m]
                        res.append(dict(basis=basis,mark=mark,tier=tier,arm=arm,side=sign,split=split,n=len(v),
                                     rank=spearmanr(p,v).statistic,mae=np.mean(np.abs(p-v)),mean=v.mean()))
    pd.DataFrame(res).to_csv(OUT/"active_forecasts.csv",index=False)
    return f


def metrics(z,order,pay,days):
    logs=pd.DataFrame(dict(date=z.date,order=order.astype(int),pay=pay)).sort_index()
    # Future signals for a day with an unresolved prior action cannot be spent.
    miss=logs.pay.isna();before=miss.groupby(logs.date).cumsum()-miss.astype(int)
    logs=logs[before==0]
    alloc=logs.groupby("date").agg(slots=("pay","size"),orders=("order","sum"),net=("pay","sum"),
                                    unknown=("pay",lambda v:v.isna().any())).reindex(days)
    alloc["slots"]=alloc.slots.fillna(0);alloc["orders"]=alloc.orders.fillna(0)
    alloc["unknown"]=alloc.unknown.eq(True);alloc["net"]=alloc.net.fillna(0).where(~alloc.unknown)
    alloc["attempts"]=alloc.orders;alloc["split"]=[partition(d) for d in alloc.index]
    return alloc.reset_index()


def evaluate(f):
    pr=pd.read_parquet(OUT/"micro_predictions.parquet",columns=["uid","full_swing30_day"])
    f=f.merge(pr,on="uid",validate="many_to_one");cal=f[f.split=="cal"]
    lo,hi=np.quantile(cal.full_swing30_day,[.25,.75]);f["band"]=np.where(f.full_swing30_day>=hi,"high",np.where(f.full_swing30_day<lo,"low","mid"))
    desc=[];accounts=[];wk=[];mat=[]
    ks=["basis","mark","split","band"]
    for key,g in f.groupby(ks):
        active=g[g.state==1]
        for arm in ("30s","sym","runner"):
            a=active["follow_"+arm];b=active["fade_"+arm]
            desc.append(dict(zip(ks,key),arm=arm,proposals=len(g),fired=len(active),p_fired=len(active)/len(g),both_packet=(g.state==-2).sum(),
                             missing=(g.state==-1).sum(),wide_spread=(g.wide_quotes>0).sum(),fill_known=a.count(),
                             median_delay=active.age.median(),median_entry_spread=active.spread.median(),
                             mean_follow=a.mean(),mean_fade=b.mean(),sum_avg_friction=-(a+b).mean()/2 if arm=="30s" else np.nan))
    for (basis,mark),zg in f[f.split.isin(["test","sep"])].groupby(["basis","mark"]):
        gg=zg.sort_values("decision_ns").copy();days=sorted(gg.date.unique());gg["support"]=0.
        gg["release"]=gg.decision_ns+150*NS+200_000_000
        _,slots=ledger(gg,np.ones(len(gg)),"support","release",days)
        g=gg.set_index("uid").loc[slots.uid].reset_index();t=g.decision_ns.to_numpy()
        coin=hash_coin(t);quarter=coin&hash_coin(t,873)
        gates={"all":np.ones(len(g),bool),"high":g.band.eq("high").to_numpy(),"low":g.band.eq("low").to_numpy(),"quarter":quarter}
        for gate,mask in gates.items():
            for arm in ("30s","sym","runner"):
                a=g["follow_"+arm].to_numpy();b=g["fade_"+arm].to_numpy();hit=g.state.eq(1).to_numpy()
                unknown=g.state.eq(-1).to_numpy();alltrue=np.ones(len(a),bool)
                modes={"follow":(alltrue,alltrue),"fade":(~alltrue,alltrue),"coin":(coin,alltrue)}
                for tier in ("geometry","flow"):
                    up=g[f"{tier}_follow_{arm}"].to_numpy();down=g[f"{tier}_fade_{arm}"].to_numpy()
                    side=up>=down;eligible=(np.maximum(up,down)>0)
                    modes[tier]=(side,eligible)
                    if tier=="flow":modes["flow_mirror"]=(~side,eligible);modes["flow_coin"]=(coin,eligible)
                for name,(side,ok) in modes.items():
                    order=mask&hit&ok;paid=np.where(order,np.where(side,a,b),0.)
                    paid[mask&unknown]=np.nan
                    # Unordered packets are observed; the local policy sent no market order.
                    d=metrics(g,order,paid,days)
                    if gate=="high" and name in ("follow","fade","flow","flow_mirror"):
                        mat.append(d.assign(basis=basis,mark=mark,arm=arm,gate=gate,action=name))
                    for split,p in d.groupby("split"):
                        w=weeks(p);v=w.net.dropna();meta=dict(basis=basis,mark=mark,arm=arm,gate=gate,action=name,split=split)
                        wk.append(w.reset_index().assign(**meta))
                        accounts.append(dict(**meta,days=len(p),slots=p.slots.sum(),orders=p.orders.sum(),orders_per_day=p.orders.mean(),
                            day_q50=p.orders.median(),unknown=p.unknown.sum(),positive_days=(p.net>1e-8).sum(),net=p.net.sum(),
                            weeks=len(w),known_weeks=len(v),plus=(v>1e-8).sum(),median=v.median(),worst=v.min(),
                            median_five=w.loc[w.n_days==5,"net"].median(),wait=0.))
    pd.DataFrame(desc).to_csv(OUT/"active_events.csv",index=False)
    pd.DataFrame(accounts).to_csv(OUT/"active_accounts.csv",index=False)
    pd.concat(wk).to_csv(OUT/"active_weeks.csv",index=False)
    pd.concat(mat).to_parquet(OUT/"active_days.parquet",index=False)


def run():
    f=train(read());evaluate(f)


if __name__=="__main__":
    with threadpool_limits(1):run()
