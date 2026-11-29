"""One intervention only after confirmed break/reclaim of a frozen adverse POI."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .accounts import period
from .context import Context
from .engine import Path, intervention
from .inputs import MS100, NS, OUT, book
from .learn import BASE, KEY, LIVE, MAP, fit_model, frame_data


ARMS=["hold","close","flip","add"]


def reaction(ctx,r,asof=None):
    t,b,a,_,_,seg=ctx.arrays
    side=int(r.side)
    i=t.searchsorted(r.signal_ns,"right")-1
    l=ctx.zt.searchsorted(max(ctx.start[i],r.signal_ns-7200*NS))
    u=ctx.zt.searchsorted(r.signal_ns,"right")
    levels=np.rint(np.r_[ctx.pz,ctx.zp[l:u]]*20).astype("int64")
    away=side*(ctx.mid[i]-levels)
    reachable=away[(away>=10)&(away<=60)]
    if not len(reachable):
        return None
    level=ctx.mid[i]-side*int(reachable.min())
    e=t.searchsorted(r.entry_ns,"right")-1
    h=t.searchsorted(r.state_ns,"right")-1
    expiry=r.entry_ns+300*NS
    stop=min(expiry,r.small_trigger) if r.small_trigger>=0 else expiry
    if asof is not None:
        stop=min(stop,asof+1)
    k=t.searchsorted(stop,"left")
    if k<=h or seg[e]!=seg[h]:
        return None
    breaks=np.flatnonzero(seg[h:k]!=seg[e])
    if len(breaks):
        k=h+int(breaks[0])
        stop=min(stop,t[k])
    hits=np.flatnonzero(side*(ctx.mid[h:k]-level)<=0)
    if not len(hits):
        return None
    touch=max(r.state_ns,int(t[h+hits[0]]))
    clocks=np.arange((touch+NS-1)//NS*NS,stop,NS,dtype="int64")
    if len(clocks)<3:
        return None
    ix=t.searchsorted(clocks,"right")-1
    good=(seg[ix]==seg[e]) & (clocks-t[ix]<=NS)
    d=side*(ctx.mid[ix]-level)
    sign=np.where(good & (d>=6),1,np.where(good & (d<=-6),-1,0))
    triple=np.flatnonzero((sign[:-2]!=0)&(sign[:-2]==sign[1:-1])&(sign[1:-1]==sign[2:]))
    if not len(triple):
        return None
    at=int(triple[0])+2
    now=int(clocks[at])
    paid=int(a[e] if side==1 else b[e])
    liq=b if side==1 else a
    marks=side*(liq[e:ix[at]+1]-paid)
    if marks[-1]>=0 or now+MS100>=expiry:
        return None
    # A later mandatory order outranks a pending amendment under the original protocol.
    hold=Path(0 if not np.isfinite(r.small_cash) else round(20*r.small_cash),
              int(r.small_reason),int(r.small_trigger),int(r.small_end),
              0 if not np.isfinite(r.small_low) else round(20*r.small_low),
              0 if not np.isfinite(r.small_high) else round(20*r.small_high),
              0 if not np.isfinite(r.small_dd) else round(20*r.small_dd),-1,0)
    y={"hold":hold}
    for action,name in enumerate(ARMS[1:]):
        y[name]=intervention(*ctx.arrays,r.entry_ns,expiry,side,paid,now,hold,action)
    row=dict(id=r.id,relative=r.relative,side=side,day=r.day,family3=r.family3,scale=r.scale,
             level=level/20,touch_ns=touch,decision=now,reclaim=int(sign[at]==1),
             distance=(ctx.mid[i]-level)*side/20,elapsed=(now-r.entry_ns)/NS,
             mark=marks[-1]/20,low=min(0,marks.min())/20,high=max(0,marks.max())/20,
             **ctx.snapshot(now,side))
    for name,arm in y.items():
        for key in ("end","reason","changed","cash","low","high","dd"):
            value=getattr(arm,key)
            if key in ("cash","low","high","dd"):
                value=value/20 if arm.reason else np.nan
            row[name+"_"+key]=value
    return row


def run(g,codes,ledger,policy):
    free=-1
    cash=[]
    interventions=0
    dd=peak=balance=0.
    for j,r in enumerate(g.itertuples()):
        if r.signal_ns<free:
            continue
        name=ARMS[codes[j]]
        pnl=getattr(r,name+"_cash")
        t=getattr(r,name+"_end")
        free=t if t>=0 else r.entry_ns+300*NS+MS100
        interventions+=int(getattr(r,name+"_changed"))
        cash.append(pnl)
        ledger.append(dict(day=r.day,id=r.id,signal_ns=r.signal_ns,side=r.side,policy=policy,
                           decision=getattr(r,"decision",-1),action=name,changed=getattr(r,name+"_changed"),
                           cash=pnl,exit_ns=t))
        if not np.isfinite(pnl):
            balance=peak=0.
        else:
            dd=max(dd,getattr(r,name+"_dd"),peak-balance-getattr(r,name+"_low"))
            peak=max(peak,balance+getattr(r,name+"_high"))
            balance+=pnl
    cash=np.asarray(cash)
    return len(cash),int(np.isnan(cash).sum()),float(np.nansum(cash)),interventions,dd


def main():
    x,_=frame_data()
    x=x[x.day.gt("2026-09-01") & x.signal_ok]
    records=[]
    for day,g in x[x.stage.eq(-1)].groupby("day"):
        ctx=Context(day,"GCZ6",book(day))
        for r in g.itertuples():
            obs=reaction(ctx,r)
            if obs is not None:
                records.append(obs)
    z=pd.DataFrame(records).merge(x[KEY+["past_n","past_cash","past_hit"]],on=KEY,validate="one_to_one")
    prefix_checks=0
    for day in ("2026-09-22","2026-09-25"):
        raw=book(day)
        for _,observed in z[z.day.eq(day)&z.relative.eq(1)].groupby("reclaim"):
            item=observed.iloc[0]
            now=int(item.decision)
            pre=Context(day,"GCZ6",raw[raw.available_ns<=now].copy(),cutoff=now)
            origin=x[(x.id==item.id)&(x.relative==item.relative)].iloc[0].copy()
            # No terminal label or future protection clock is supplied to the truncated run.
            for name in ("small_cash","small_low","small_high","small_dd"):
                origin[name]=np.nan
            for name in ("small_end","small_trigger"):
                origin[name]=-1
            origin["small_reason"]=0
            copy=reaction(pre,origin,asof=now)
            assert copy is not None and copy["decision"]==now and copy["touch_ns"]==item.touch_ns
            for key in ["level","reclaim","distance","mark","low","high",*BASE,*LIVE]:
                np.testing.assert_allclose(copy[key],item[key],equal_nan=True)
            prefix_checks+=1
    cols=BASE+MAP+LIVE+["reclaim","distance"]
    train=z.day.between("2026-09-02","2026-09-08")
    cal=z.day.between("2026-09-09","2026-09-11")
    forecasts=[np.zeros(len(z))]
    for name in ARMS[1:]:
        valid=train&z.hold_cash.notna()&z[name+"_cash"].notna()
        head=fit_model(z.loc[valid,cols],(z[name+"_cash"]-z.hold_cash)[valid],small=True)
        forecasts.append(head.predict(z[cols]))
    scores=np.stack(forecasts,axis=1)
    pick=scores.argmax(axis=1)
    increments=z[[name+"_cash" for name in ARMS]].to_numpy()-z.hold_cash.to_numpy()[:,None]
    delta=increments[np.arange(len(z)),pick]
    mask=cal & (pick!=0) & np.isfinite(delta)
    correction=float(np.mean((delta-scores.max(axis=1))[mask])) if mask.any() else 0.
    scores[:,1:]+=correction
    z["choice"]=scores.argmax(axis=1)
    z["mechanic"]=np.where(z.reclaim==1,3,2)
    # Exploratory interpretable comparison, added after inspection of aggregate wall results.
    cash_cols=[n+"_cash" for n in ARMS]
    history=z[z.day.le("2026-09-11") & z.relative.eq(1)].dropna(subset=cash_cols)
    means=history.groupby("reclaim")[cash_cols].mean()
    cheap=means.to_numpy().argmax(axis=1)
    z["table_action"]=z.reclaim.map(pd.Series(cheap,index=means.index))
    means.assign(n=history.groupby("reclaim").size(),choice=np.array(ARMS)[cheap]).to_csv(OUT/"wall_table_fit.csv")
    comparison=z[z.relative.eq(1)].copy()
    comparison["period"]=np.select([comparison.day.le("2026-09-11"),comparison.day.eq("2026-09-23")],
                                   ["early","chart_day"],default="september_late")
    for arm in ARMS[1:]:
        comparison[arm+"_minus_hold"]=comparison[arm+"_cash"]-comparison.hold_cash
    comparison.groupby(["period","reclaim"])[[arm+"_minus_hold" for arm in ARMS[1:]]].agg(
        ["mean","count"]).to_csv(OUT/"wall_pairs.csv")
    z.to_parquet(OUT/"wall_states.parquet",index=False)
    (OUT/"wall_fit.json").write_text(json.dumps(dict(train_states=int(train.sum()),cal_states=int(cal.sum()),
                                                     selected_cal=int(mask.sum()),offset=correction,
                                                     truncated_reactions=prefix_checks)))
    f=x[x.relative.eq(1)&x.day.ge("2026-09-21")].copy()
    cols_y=[n+"_"+v for n in ARMS for v in ("cash","end","changed","low","high","dd")]
    for n in ARMS:
        z[n+"_end"]=z[n+"_end"].astype("Int64")
    z["decision"]=z.decision.astype("Int64")
    f=f.drop(columns=[k for k in cols_y if k in f]).merge(z[KEY+cols_y+["mechanic","choice","table_action","reclaim","decision"]],on=KEY,
                                                        how="left",validate="one_to_one")
    f["decision"]=f.decision.fillna(-1).astype("int64")
    f["eligible"]=f.choice.notna()
    for n in ARMS:
        for v in ("cash","end","changed","low","high","dd"):
            f.loc[~f.eligible,n+"_"+v]=f.loc[~f.eligible,"small_"+v]
        f[n+"_end"]=f[n+"_end"].astype("int64")
    # Unknown wall actions still hold the original slot to a deterministic deadline.
    rng=np.random.default_rng(8929)
    result=[]
    ledger=[]
    for day,g in f.groupby("day"):
        g=g.sort_values(["signal_ns","priority"])
        ix=np.flatnonzero(g.eligible)
        default=np.zeros(len(g),dtype=int)
        for name,values in [("hold",default),("close_wall",g.eligible.astype(int).to_numpy()),
                            ("wall_rule",g.mechanic.fillna(0).to_numpy(int)),
                            ("wall_table_exploratory",g.table_action.fillna(0).to_numpy(int)),
                            ("wall_model",g.choice.fillna(0).to_numpy(int))]:
            n,un,cash,actions,dd=run(g,values,ledger,name)
            result.append(dict(day=day,period=period(day),policy=name,available=len(ix),n=n,unknown=un,
                               net=cash,interventions=actions,mtm_dd_day=dd))
        # Cache alternative payoff/occupancy arrays and shuffle the same actions only at observed reactions.
        from .accounts import walk
        cash=g[[n+"_cash" for n in ARMS]].to_numpy()[:,None,:]
        ends=g[[n+"_end" for n in ARMS]].to_numpy(dtype=np.int64)[:,None,:].copy()
        # walk's general horizon table starts with a 60s arm; replace unknown with our reserved 300s end.
        fallback=(g.signal_ns.to_numpy()+300*NS+2*MS100)[:,None,None]
        unknown=ends<0
        ends=np.where(unknown,fallback,ends)
        finite=np.nan_to_num(cash,nan=0.)
        for src in ("mechanic","choice","table_action"):
            choices=g[src].fillna(0).to_numpy(int)
            sums=[]
            for rep in range(1000):
                code=choices.copy()
                code[ix]=choices[rng.permutation(ix)]
                picks,net,n,_=walk(g.signal_ns.to_numpy(),default,code[:,None],ends,finite)
                inds=np.flatnonzero(picks)
                sums.append((net,unknown[inds,0,code[inds]].sum()))
            result.append(dict(day=day,period=period(day),policy="random_"+src,available=len(ix),n=np.nan,
                               unknown=np.mean(sums,axis=0)[1],net=np.mean(sums,axis=0)[0],interventions=np.nan))
    pd.DataFrame(result).to_csv(OUT/"wall_accounts.csv",index=False)
    pd.DataFrame(ledger).to_parquet(OUT/"wall_ledger.parquet",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
