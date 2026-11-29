"""Value of holding an existing position versus paying for a fresh entry at the same recheck."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.brick_risk_player.build import tape
from .features import OUT,NS
from .rescue import RESCUE,LAG
from .rescue_eval import read
from .models import encode,forecasts,partition,TRAIN_END
from .evaluate import ledger,weeks
from .attribution import interval

VALUE=OUT/"rescue_close"


def day(path):
    dst=VALUE/path.name
    if dst.exists():return
    f=pd.read_parquet(path);raw,t,b,a,seg=tape(path.stem);pieces=[]
    for stage in ("dip","bounce"):
        stamp=f[stage+"_signal"];x=f[(stamp>=0)&(stamp<f.horizon)].copy();signal=x[stage+"_signal"].to_numpy()
        close=signal+LAG;hit=np.searchsorted(t,close,"right")-1;s=np.searchsorted(t,signal,"right")-1
        ri=np.searchsorted(raw,close,"right")-1
        known=(ri>=0)&(hit>=0)&(s>=0)&(close<=raw[-1])&(close-raw[ri]<=15*NS)&(seg[hit]>=0)&(seg[s]==seg[hit])
        direction=x.side.to_numpy();mark=np.where(direction>0,b[hit],a[hit])/10.
        if_closed=np.where(known,direction*(mark-x.paid.to_numpy()),np.nan)
        frame=x[["uid","tag"]].copy();frame["stage"]=stage;frame["close_now"]=if_closed
        frame["hold_gain"]=x.base.to_numpy()-if_closed;frame["arrival_spread"]=np.where(known,(a[hit]-b[hit])/10.,np.nan)
        expected_gross=x[stage+"_same"].to_numpy()+frame.arrival_spread.to_numpy()
        # If the old terminal had already occurred while the new market order travelled,
        # that extra leg requires another independent close arrival and can differ.
        ordinary=x.terminal.to_numpy()>=close
        assert np.allclose(frame.hold_gain.to_numpy()[ordinary],expected_gross[ordinary],equal_nan=True)
        pieces.append(frame)
    pd.concat(pieces,ignore_index=True).to_parquet(dst,index=False,compression="zstd")


def learn(cases,states):
    closes=pd.concat([pd.read_parquet(p) for p in sorted(VALUE.glob("*.parquet"))],ignore_index=True)
    s=states.merge(closes,on=["uid","tag","stage"],validate="one_to_one");evidence=[];fore=[];outputs=[]
    for stage,z in s.groupby("stage"):
        g=z.sort_values(["date","signal"]).copy().reset_index(drop=True);g["decision_ns"]=g.signal;g["maturity"]=g.horizon+350_000_000
        g["distance_usd"]=g.adverse*g.unit;g["stop_room_usd"]=(3.-g.adverse)*g.unit;g["log_age"]=np.log1p(g.age)
        g["success"]=g.reason.eq(1).astype(float).where(g.reason>=0)
        g["added"]=g[stage+"_same"];g["race_success"]=g.reason.eq(1).astype(float).where(g.reason.isin([1,2]))
        g["driftless"]=np.clip(1.-g.adverse/3.,0.,1.)
        dims={"distance":["adverse","unit","log_age"],
              "geometry":["side","unit","with_dir","log_age","adverse","low","from_low","dwell_gap","volume_gap","spread"]}
        dims["flow"]=dims["geometry"]+["spread_now","tempo","w60_signed","w60_efficiency","w60_activity","dwell_dist"]+[k for k in g.columns if k.startswith(("s5_","s30_","s60_"))]
        for tier,cols in dims.items():
            x=encode(g,cols)
            for target in ("success","hold_gain","added"):
                y=g[target].to_numpy();tr=y if target=="success" else np.clip(y,-18.,18.)
                est=forecasts(x,g,tr)[:,1];g[tier+"_"+target]=np.clip(est,0,1) if target=="success" else est
        for split in ("test","sep"):
            q=g[g.split==split].copy();wk=pd.to_datetime(q.date).dt.to_period("W").astype(str)
            for target in ("success","hold_gain","added"):
                y=q[target];geometry=q["distance_"+target]
                for tier in dims:
                    estimate=q[tier+"_"+target];fx=lambda a:(y-a)**2 if target=="success" else (y-a).abs()
                    error=fx(estimate);reference=fx(geometry);paired=(reference-error).groupby(wk).mean().dropna()
                    lo,hi,_,_=interval(paired)
                    fore.append(dict(stage=stage,split=split,target=target,tier=tier,n=error.count(),loss=error.mean(),
                                      weekly_gain_vs_distance=paired.mean(),lo=lo,hi=hi))
            for head in ("distance_success","flow_success","flow_hold_gain","flow_added"):
                cuts=np.quantile(g.loc[g.split=="cal",head],[.25,.75]);q["bin"]=np.searchsorted(cuts,q[head]);
                for k,name in ((0,"low"),(1,"middle"),(2,"high")):
                    m=q[q.bin==k];y=m.added.dropna();
                    evidence.append(dict(stage=stage,split=split,head=head,band=name,n=len(m),known=m.success.count(),
                        success=m.success.mean(),race_success=m.race_success.mean(),predicted=m[head].mean(),
                        distance=m.distance_usd.median(),stop_room=m.stop_room_usd.median(),distance_units=m.adverse.median(),
                        driftless=m.driftless.mean(),p_positive=(y>1e-8).mean(),mean_win=y[y>1e-8].mean(),
                        mean_loss=y[y<-1e-8].mean(),add=y.mean(),hold_gain=m.hold_gain.mean(),spread=m.arrival_spread.mean()))
        outputs.append(g[g.date>=TRAIN_END][["uid","tag","stage","close_now","hold_gain","flow_success","distance_success","flow_hold_gain","flow_added","distance_hold_gain"]])
    pd.DataFrame(evidence).to_csv(OUT/"recovery_probability_value.csv",index=False)
    pd.DataFrame(fore).to_csv(OUT/"recovery_probability_skill.csv",index=False)
    pred=pd.concat(outputs);pred.to_parquet(OUT/"recovery_probability_heads.parquet",index=False,compression="zstd")
    return pred


def accounts(f,pred):
    ridge=pd.read_parquet(OUT/"event_ridge.parquet",columns=["uid","full_with_fixed_day","full_against_fixed_day"])
    g=f.merge(ridge,on="uid",validate="many_to_one");days=sorted(g.date.unique())
    side=np.where(g.full_with_fixed_day>=g.full_against_fixed_day,"with","against")
    g=g[(g.tag==side)&(np.maximum(g.full_with_fixed_day,g.full_against_fixed_day)>0)].copy()
    g["support"]=np.where(g[["base","dip_same","dip_flip","bounce_same","bounce_flip"]].notna().all(axis=1),0.,np.nan)
    g["release"]=np.maximum(g.horizon,g.decision_ns+350_000_000)+350_000_000
    _,rows=ledger(g,np.ones(len(g)),"support","release",days);g=g.set_index("uid").loc[rows.uid].reset_index()
    summary=[];details=[]
    for stage,z in pred.groupby("stage"):
        x=g.merge(z,on=["uid","tag"],how="left",validate="one_to_one");hit=x[stage+"_signal"].ge(0).to_numpy()
        schemes={"hold_all":np.ones(len(x),bool),"close_all":np.zeros(len(x),bool),"p75":x.flow_success>=.75,
                 "value":x.flow_hold_gain>0,"distance_value":x.distance_hold_gain>0,"fresh_entry_value":x.flow_added>0}
        for name,hold in schemes.items():
            pay=np.where(~hit|hold,x.base,x.close_now);common=x.support.notna()&((~hit)|x.close_now.notna())
            dd=pd.DataFrame(dict(date=x.date,pay=np.where(common,pay,np.nan),hold=hit&hold,close=hit&~np.asarray(hold)))
            day=dd.groupby("date").agg(attempts=("pay","size"),net=("pay","sum"),unknown=("pay",lambda z:z.isna().any()),
                                      held=("hold","sum"),closed=("close","sum")).reindex(days)
            day["unknown"]=day.unknown.eq(True);day["net"]=day.net.fillna(0).where(~day.unknown);day["attempts"]=day.attempts.fillna(0)
            day["split"]=[partition(d) for d in days];day=day.reset_index();details.append(day.assign(stage=stage,model=name))
            for split,part in day.groupby("split"):
                w=weeks(part);v=w.net.dropna();summary.append(dict(stage=stage,model=name,split=split,n=part.attempts.sum(),
                      rechecked=(part.held+part.closed).sum(),held=part.held.sum(),closed=part.closed.sum(),
                      known_days=part.net.count(),net=part.net.sum(),known_weeks=len(v),pos_weeks=(v>1e-8).sum(),median=v.median(),worst=v.min()))
    pd.concat(details).to_parquet(OUT/"hold_recheck_days.parquet",index=False)
    pd.DataFrame(summary).to_csv(OUT/"hold_recheck_accounts.csv",index=False)


def probability_entries(f,pred):
    r=pd.read_parquet(OUT/"event_ridge.parquet",columns=["uid","full_with_fixed_day","full_against_fixed_day"])
    g=f.merge(r,on="uid",validate="many_to_one");days=sorted(g.date.unique());rows=[]
    selected=(g.tag==np.where(g.full_with_fixed_day>=g.full_against_fixed_day,"with","against"))&(np.maximum(g.full_with_fixed_day,g.full_against_fixed_day)>0)
    for org,mask in (("all_with",g.tag.eq("with")),("paid_origin",selected)):
        parent=g[mask].sort_values("decision_ns").copy()
        common=parent[["base","dip_same","dip_flip","bounce_same","bounce_flip"]].notna().all(axis=1)
        parent["support"]=np.where(common,0.,np.nan)
        parent["release"]=np.maximum(parent.horizon,parent.decision_ns+350_000_000)+350_000_000
        _,slots=ledger(parent,np.ones(len(parent)),"support","release",days)
        parent=parent.set_index("uid").loc[slots.uid].reset_index()
        for stage,z in pred.groupby("stage"):
            x=parent.merge(z,on=["uid","tag"],how="left",validate="one_to_one");known=x.support.notna().to_numpy()
            for estimator in ("distance_success","flow_success"):
                for floor in (.75,.85):
                    yes=(x[stage+"_signal"].to_numpy()>=0)&(x[estimator].to_numpy()>=floor)
                    for orient in ("same","flip"):
                        cash=np.where(yes,x[stage+"_"+orient],0.);data=pd.DataFrame(dict(date=x.date,net=np.where(known,cash,np.nan),orders=yes.astype(int),
                                  fired=1,known=known,returned=(yes&(x.reason==1)).astype(int)))
                        daily=data.groupby("date").agg(net=("net","sum"),attempts=("orders","sum"),ok=("known","all"),returned=("returned","sum")).reindex(days)
                        daily["unknown"]=daily.ok.eq(False);daily["net"]=daily.net.fillna(0.).where(~daily.unknown);daily["attempts"]=daily.attempts.fillna(0)
                        daily["split"]=[partition(d) for d in daily.index];daily=daily.reset_index()
                        for split,d in daily.groupby("split"):
                            w=weeks(d);v=w.net.dropna();valid=x.date.map(partition).eq(split).to_numpy()&yes&known
                            rows.append(dict(organizer=org,stage=stage,estimate=estimator,floor=floor,action=orient,split=split,days=len(d),
                                eligible_slots=sum(parent.date.map(partition)==split),orders=d.attempts.sum(),mean_daily=d.attempts.mean(),median_daily=d.attempts.median(),
                                active_days=(d.attempts>0).sum(),overlap_known=valid.sum(),returned=np.mean(x.reason.to_numpy()[valid]==1) if valid.any() else np.nan,
                                mean_filled=cash[valid].mean() if valid.any() else np.nan,net=d.net.sum(),known_days=d.net.count(),
                                weeks=len(v),positive=(v>1e-8).sum(),median=v.median(),worst=v.min()))
    pd.DataFrame(rows).to_csv(OUT/"high_probability_entries.csv",index=False)


def run():
    VALUE.mkdir(exist_ok=True)
    for i,p in enumerate(sorted(RESCUE.glob("*.parquet"))):
        day(p)
        if (i+1)%50==0:print(i+1,flush=True)
    f,s=read();p=learn(f,s);accounts(f,p);probability_entries(f,p)


if __name__=="__main__":
    with threadpool_limits(1):run()
