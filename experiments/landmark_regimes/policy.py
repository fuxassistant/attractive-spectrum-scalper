"""Compare the incremental value of a named phase on the existing mechanical offers."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.metrics import brier_score_loss,roc_auc_score
from threadpoolctl import threadpool_limits

from experiments.brick_risk_player.build import OUT as PARENT,KEY
from experiments.brick_risk_player.learn import read,transform
from experiments.brick_risk_player.evaluate import walk,summary
from experiments.small_take_player.context import main_hours
from .calendar import active_clocks,phases,MIN,NAMES,GROUP,MACRO
from .events import week_interval
from .native import OUT

STATE=["relative","side","is_range","scale","family3","spread","trend180","trend60","range60","re100_side",
       "re500_side","vw5","vw30","day_pos","prev_vwap","prev_edge","prev_coverage","ahead_dist","back_dist",
       "hot_ahead","hot_back","back_retreat30","back_cross30","book_imb","print_rate","burst"]
STATE_MEM=["history_cash","history_win","history_support"]
PHASE_MEM=["phase_cash","phase_win","phase_support"]
MODES=("state","clock","combo","state_memory","combo_memory","shift25","market_only","time_only")


def joined():
    f=pd.read_parquet(PARENT/"venue_model"/"decisions.parquet")
    a=read("arms")
    a=a[a.arm.eq("trail4")][KEY+["cash","end_ns","dd","low","high"]]
    p=pd.read_parquet(PARENT/"opening_profiles.parquet")
    p=p[p.horizon.eq("90m")][KEY+["success8"]]
    y=read("oracle")
    y=y[y.horizon.eq("5m")][KEY+["hit8_ns","status"]]
    y=y.merge(y.assign(relative=-y.relative),on=KEY,suffixes=("","_rev"),validate="one_to_one")
    hit=y.hit8_ns.gt(0)|y.hit8_ns_rev.gt(0)
    y["activity8"]=hit.astype(float).where(hit | (y.status.eq("complete")&y.status_rev.eq("complete")))
    f=f.merge(a,on=KEY,validate="one_to_one").merge(p,on=KEY,validate="one_to_one").merge(
        y[KEY+["activity8"]],on=KEY,validate="one_to_one")
    f=f.sort_values(["day","signal_ns","priority","bank","id","relative"],
                    ascending=[True,True,True,True,True,False]).reset_index(drop=True)
    assert (f.relative.to_numpy()[::2]==1).all() and (f.relative.to_numpy()[1::2]==-1).all()
    return f


def phase_features(f,shift=0):
    pieces=[];cats=[]
    for day,g in f.groupby("day",sort=False):
        times=g.signal_ns.to_numpy()
        clocks=[(t+shift*MIN,n) for t,n in active_clocks(day)]
        values={};grouped={}
        # Overlapping phase flags are all retained. For memory only, select the nearest
        # mark, preferring named news at an exact time tie, then an earlier active anchor.
        best=np.full(len(g),15*MIN+1,np.int64)
        cat=np.full(len(g),"ordinary",dtype=object)
        for t,names in clocks:
            name=next((n for n in names if n in MACRO),names[0])
            distance=np.abs(times-t)
            use=(distance<best)&(times>=t-15*MIN)&(times<t+15*MIN)
            cat[use]=np.where(times[use]<t,"pre_"+GROUP[name],"post_"+GROUP[name])
            best[use]=distance[use]
        for name in NAMES:
            mask=phases(times,clocks,name)
            for phase,m in zip(("pre","post"),mask):
                values[phase+"_"+name]=m.astype(float)
                label=phase+"_"+GROUP[name]
                if label not in grouped:grouped[label]=np.zeros(len(g),bool)
                grouped[label]|=m
        context=dict(follow=(g.trend180.gt(0)&g.re100_side.eq(1)),counter=g.trend180.lt(0),
            toward_hot=(g.ahead_dist.le(1)&g.hot_ahead.eq(1)),passed=g.back_cross30.eq(1),
            returned=g.back_retreat30.eq(1),vwap=g.vw30.gt(0),mechanical=g.relative.eq(1))
        for phase,mask in grouped.items():
            for k,c in context.items():values["ix_"+phase+"_"+k]=(mask&c.to_numpy()).astype(float)
        pieces.append(pd.DataFrame(values,index=g.index));cats.extend(cat)
    return pd.concat(pieces),np.asarray(cats)


def memory(f,categories):
    prior=[]
    all_rows=[]
    for day,g in f.groupby("day",sort=False):
        hist=pd.concat(prior[-10:],ignore_index=True) if prior else None
        row=g[["bank","relative","trend180","ahead_dist","success8","cash","day"]].copy()
        row["align"]=np.sign(row.trend180.fillna(0))
        row["near"]=row.ahead_dist.le(1)
        row["phase"]=categories[g.index]
        base_key=["bank","relative","align","near"]
        def lookup(keys):
            if hist is None:return pd.DataFrame(index=row.index,columns=["days","n","cash","win","nw"],dtype=float)
            stats=hist.groupby(keys,observed=True).agg(days=("day","nunique"),n=("cash","count"),cash=("cash","sum"),
                                                      nw=("success8","count"),win=("success8","sum"))
            out=stats.reindex(pd.MultiIndex.from_frame(row[keys]))
            out.index=row.index
            return out
        base=lookup(base_key)
        phase=lookup(base_key+["phase"])
        local=base.days.ge(3)&base.n.ge(5)&base.nw.ge(5)
        ok=local & phase.days.ge(3)&phase.n.ge(5)&phase.nw.ge(5)
        bg_cash=base.cash/base.n.clip(lower=1);bg_win=base.win/base.nw.clip(lower=1)
        res=pd.DataFrame(dict(history_cash=bg_cash.where(local),history_win=bg_win.where(local),
            history_support=np.log1p(base.n.fillna(0)),phase_cash=((phase.cash-phase.n*bg_cash)/(phase.n+12)).where(ok),
            phase_win=((phase.win-phase.nw*bg_win)/(phase.nw+12)).where(ok),
            phase_support=np.log1p(phase.n.fillna(0))),index=row.index)
        all_rows.append(res)
        # Even early outcomes from today are unavailable for today's memory.
        prior.append(row)
    return pd.concat(all_rows)


def design(f):
    core=f[STATE].copy()
    for minute in range(48):
        core[f"half_hour_{minute}"]=((f.signal_ns//(30*MIN))%48==minute).astype(float)
    real,rcat=phase_features(f)
    pseudo,pcat=phase_features(f,25)
    mem=memory(f,rcat);other_mem=memory(f,pcat)
    configs={
        "state":core,"clock":pd.concat([core,real[[c for c in real if not c.startswith("ix_")]]],axis=1),
        "combo":pd.concat([core,real],axis=1),"state_memory":pd.concat([core,mem[STATE_MEM]],axis=1),
        "combo_memory":pd.concat([core,real,mem],axis=1),"shift25":pd.concat([core,pseudo,other_mem],axis=1),
        "market_only":core[STATE],
        "time_only":pd.concat([core[[c for c in core if c.startswith("half_hour_")]],
                               real[[c for c in real if not c.startswith("ix_")]]],axis=1)}
    return configs,rcat,mem


def fit():
    f=joined()
    configs,rcat,mem=design(f)
    v=f[KEY+["part","signal_ns","priority","scale","family3","hour","side","eligible","success8","activity8","cash","end_ns","dd","low","high"]].copy()
    v["phase"]=rcat
    train=f.part.eq("fit")&f.eligible
    receipt={}
    for name,src in configs.items():
        z,prep=transform(src,src.columns.tolist(),train)
        regression=Ridge(alpha=500.)
        ix=train&v.cash.notna()
        regression.fit(z[ix],v.cash[ix]);v["ev_"+name]=regression.predict(z)
        models={"cash":{"weights":regression.coef_.tolist(),"bias":float(regression.intercept_)}}
        for target,prefix in (("success8","p_"),("activity8","a_")):
            ix=train & v[target].notna()
            if target=="activity8":ix&=v.relative.eq(1)
            clf=LogisticRegression(C=.03,max_iter=1600).fit(z[ix],v.loc[ix,target])
            v[prefix+name]=clf.predict_proba(z)[:,1]
            models[target]=dict(weights=clf.coef_[0].tolist(),bias=float(clf.intercept_[0]))
        ps=v["p_"+name].to_numpy().reshape(-1,2)
        sides=np.where(ps[:,0]>=ps[:,1],1,-1)
        v["best_"+name]=np.repeat(sides,2)
        chosen=v.relative.eq(v["best_"+name])
        q=float(v.loc[f.part.eq("july")&f.eligible&chosen,"ev_"+name].quantile(.75))
        v["request_"+name]=chosen & f.eligible & v["ev_"+name].gt(q)
        receipt[name]=dict(july_cut=q,columns=z.columns.tolist(),preparation=prep,models=models)
    keep=[c for c in v if c not in ["success8","activity8","cash","end_ns","dd","low","high"]]
    v[keep].to_parquet(OUT/"forecasts.parquet",index=False,compression="zstd")
    (OUT/"models.json").write_text(json.dumps(receipt,allow_nan=False),encoding="utf8")
    pd.concat([f[KEY+["signal_ns"]],mem],axis=1).to_parquet(OUT/"past_outcomes_features.parquet",index=False)
    return v


def skills(v):
    rows=[]
    for part,g in [*v.groupby("part"),("test",v[~v.part.isin(["fit","july"])])]:
        g=g[g.eligible]
        for name in MODES:
            known=g.dropna(subset="success8")
            cnt=known.groupby(KEY[:-1]).success8.agg(["size","sum"]).reset_index()
            exclusive=cnt[(cnt["size"]==2)&(cnt["sum"]==1)]
            duels=known[known.relative.eq(known["best_"+name])].merge(exclusive,on=KEY[:-1])
            reach=g[g.relative.eq(1)].dropna(subset="activity8")
            rows.append(dict(part=part,model=name,entries=len(g)//2,duels=len(duels),pick=duels.success8.mean(),
                side_auc=roc_auc_score(known.success8,known["p_"+name]),
                side_brier=brier_score_loss(known.success8,known["p_"+name]),
                active_n=len(reach),active_base=reach.activity8.mean(),active_auc=roc_auc_score(reach.activity8,reach["a_"+name]),
                active_brier=brier_score_loss(reach.activity8,reach["a_"+name]),requests=g["request_"+name].sum()))
    pd.DataFrame(rows).to_csv(OUT/"predictive_scores.csv",index=False)


def accounts(v):
    v=v[~v.part.isin(["fit","july"])]
    daily=[];ledgers=[];random=[]
    rng=np.random.default_rng(35841)
    for day,g in v.groupby("day"):
        pair=[g[g.relative==i].reset_index(drop=True) for i in (1,-1)]
        left,right=pair;ts=left.signal_ns.to_numpy()
        assert np.array_equal(ts,right.signal_ns)
        ends=np.column_stack([p.end_ns for p in pair]);cash=np.column_stack([p.cash for p in pair])
        req={n:np.where(left["request_"+n],0,np.where(right["request_"+n],1,-1)) for n in MODES}
        part=left.part.iat[0];bell=main_hours(day)[1]
        base=req["state"]
        for n in MODES[1:]:
            req[n+"_on_state"]=np.where(base>=0,(left["best_"+n]==-1).astype(int),-1)
        mask=req["combo_memory"]>=0
        req["mechanic_on_combo"]=np.where(mask,0,-1)
        req["inverse_on_combo"]=np.where(mask,1,-1)
        req["state_on_combo"]=np.where(mask,(left.best_state==-1).astype(int),-1)
        req["mechanics"]=np.where(left.eligible,0,-1)
        req["wait"]=np.full(len(left),-1)
        strata=[np.asarray(ids) for ids in left.groupby(["bank","scale","family3",left.hour.floordiv(3)]).groups.values()]
        for name,requests in req.items():
            picked,net,u=walk(ts,requests,ends,cash,bell)
            daily.append(dict(day=day,part=part,model=name,requests=(requests>=0).sum(),n=picked.sum(),unknown=u,net=net))
            for j in np.flatnonzero(picked):
                r=pair[requests[j]].iloc[j]
                ledgers.append(dict(day=day,part=part,model=name,id=r.id,bank=r.bank,side=r.side,signal_ns=r.signal_ns,
                                end_ns=r.end_ns,cash=r.cash,dd=r.dd,low=r.low,high=r.high,phase=r.phase))
        for rep in range(500):
            requests=req["combo_memory"].copy()
            for slot in strata:
                requests[slot]=req["combo_memory"][rng.permutation(slot)]
            picked,net,u=walk(ts,requests,ends,cash,bell)
            random.append(dict(day=day,part=part,rep=rep,n=picked.sum(),unknown=u,net=net))
    day=pd.DataFrame(daily);trades=pd.DataFrame(ledgers);rnd=pd.DataFrame(random)
    day.to_csv(OUT/"account_days.csv",index=False)
    trades.to_parquet(OUT/"ledger.parquet",index=False)
    rnd.to_parquet(OUT/"random_days.parquet",index=False)
    res=[];paired=[];controls=[]
    for part,g in [*day.groupby("part"),("test",day)]:
        trade=trades if part=="test" else trades[trades.part.eq(part)]
        random_days=rnd if part=="test" else rnd[rnd.part.eq(part)]
        full=g[g.model.eq("combo_memory")].set_index("day")
        for name,r in g.groupby("model"):
            stat=summary(trade[trade.model.eq(name)])
            clear=r[r.unknown==0]
            res.append(dict(part=part,model=name,days=len(r),complete_days=len(clear),complete_net=clear.net.sum(),
                            requests=r.requests.sum(),**stat))
            valid=full[full.unknown==0].net.sub(clear.set_index("day").net).dropna()
            lo,hi=week_interval(valid.to_numpy(),valid.index)
            paired.append(dict(part=part,comparison=name,n=len(valid),net_delta=valid.sum(),mean_day=valid.mean(),week_lo=lo,week_hi=hi))
        null=random_days.groupby("rep")[["net","unknown","n"]].sum()
        controls.append(dict(part=part,mean=null.net.mean(),lo=null.net.quantile(.025),hi=null.net.quantile(.975),
                             mean_trades=null.n.mean(),mean_unknown=null.unknown.mean()))
    pd.DataFrame(res).to_csv(OUT/"accounts.csv",index=False)
    pd.DataFrame(paired).to_csv(OUT/"account_comparisons.csv",index=False)
    pd.DataFrame(controls).to_csv(OUT/"random.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        predictions=fit()
        skills(predictions);accounts(predictions)
