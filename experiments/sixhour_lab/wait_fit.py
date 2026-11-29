"""Learn the cash value of waiting from already realized prequential policies."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .day_budget import universe
from .weekly import OUT,scores
from experiments.poi_reversal_cost.report import summarize

SPLIT=(("cal","2026-04-01","2026-05-31"),("test","2026-06-01","2026-09-01"),
       ("sep","2026-09-02","2026-09-25"))


def design(g,rich):
    cols={"remaining":4,"minutes":120,"side":1,"k":6,"spread":.6}
    if rich:
        cols.update(change=1,net_move=3,rebound=4,retreat=4,recent_dir=3,interval=45,elapsed=180,
            speed10=2,speed60=4,eff10=1,eff60=1,flips10=4,flips60=20)
    matrix=[np.ones(len(g))]
    for k,scale in cols.items():
        z=g[k].to_numpy(dtype=float)/scale
        if k in ("elapsed","minutes","interval"):z=np.log1p(np.maximum(z,0))
        matrix.extend([np.nan_to_num(z).clip(-5,5),np.isnan(z).astype(float)])
    return np.column_stack(matrix)


def forecast(g,x,y,clock,first_date):
    days=pd.DatetimeIndex(pd.to_datetime(g.day))
    if clock=="frozen":keys=np.where(days>=first_date,1,0)
    else:keys=days if clock=="daily" else days.to_period("W-SUN").start_time
    out=np.full(len(y),np.nan)
    hold=days>=first_date
    weights=(1/g.groupby("id").id.transform("size")).to_numpy()
    penalty=np.eye(x.shape[1])*12.;penalty[0,0]=.1
    for key in np.unique(keys[hold]):
        ix=hold&(keys==key)
        date=days[ix].min()
        previous=(days<date)&np.isfinite(y)
        if clock!="frozen":previous&=(days>=date-pd.Timedelta(days=84))
        if len(np.unique(days[previous]))<12:continue
        xx=x[previous];w=weights[previous]
        beta=np.linalg.solve(xx.T@(w[:,None]*xx)+penalty,xx.T@(w*y[previous]))
        out[ix]=x[ix]@beta
    return out


def continuation(g,open_scores,values):
    payoff=np.full(len(g),np.nan)
    for idx in g.groupby("id",sort=False).indices.values():
        if not np.isfinite(open_scores[idx]).all():continue
        subsequent=0.
        for j in idx[::-1]:
            payoff[j]=subsequent
            if open_scores[j]>0:subsequent=values[j]
    return payoff


def first(g,mask):
    return g.loc[mask].groupby("id",sort=False).head(1)


def policy(g,pe,pw):
    yield "now",g[g.k==0]
    yield "one_more_away",first(g,g.net_move<=-g.step+1e-8)
    yield "one_more_toward",first(g,g.net_move>=g.step-1e-8)
    yield "away_then_turn",first(g,(g.net_move<0)&(g.rebound>=g.step-1e-8)&(g.change>0))
    yield "positive_now_only",g[(g.k==0)&(pe>0)]
    yield "first_positive",first(g,pe>0)
    # One-step improvement: waiting at the first node delegates all later decisions
    # to the same first-positive policy whose mature cash was used for supervision.
    take0=(g.k==0)&(pe>0)&(pe>=pw)
    wait0=(g.k==0)&(pw>0)&~take0
    shadow=g.id.isin(g.loc[wait0,"id"])&(g.k>0)&(pe>0)
    yield "first_gate",first(g,take0|shadow)
    yield "recheck",first(g,(pe>0)&(pe>=pw))


def run():
    frame=pd.read_parquet(OUT/"wait_bricks.parquet").sort_values(["parent","id","k"])
    _,dates=universe()
    cal=pd.Series(dates)
    stats=[];daily=[]; forecasts=[]
    for step,g in frame.groupby("step"):
        g=g.reset_index(drop=True)
        for cap in ("tight","clock"):
            v=g[cap].to_numpy(dtype=float)
            for rich in (False,True):
                x=design(g,rich)
                # Weekly historical policies generate realized, unoptimized WAIT labels.
                precursor=forecast(g,x,v,"weekly",pd.Timestamp(g.day.min()))
                wait=continuation(g,precursor,v)
                for clock in ("frozen","weekly","daily"):
                    pay=forecast(g,x,v,clock,pd.Timestamp("2026-04-01"))
                    future=forecast(g,x,wait,clock,pd.Timestamp("2026-04-01"))
                    look=g[(g.day>="2026-04-01")&g.admitted].copy()
                    pe=pd.Series(pay,index=g.index).loc[look.index];pw=pd.Series(future,index=g.index).loc[look.index]
                    key=dict(step=step,cap=cap,rich=rich,clock=clock)
                    forecasts.append(look[["id","day","signal","k"]].assign(open=pe,wait=pw,**key))
                    for name,selected in policy(look,pe,pw):
                        orders=selected.assign(pnl=selected[cap],end=selected[cap+"_end"])
                        for split,a,b in SPLIT:
                            days=cal[cal.between(a,b)]
                            src=look[look.day.between(a,b)&(look.k==0)]
                            o=orders[orders.day.between(a,b)]
                            _,_,d=summarize(o,days)
                            d.index=pd.to_datetime(d.index)
                            stats.append(dict(**key,policy=name,split=split,parents=len(src),
                                candidates=len(o),sum_candidates=o.pnl.sum(),unknown_proposals=o.pnl.isna().sum(),
                                per_parent=o.pnl.sum()/max(1,len(src)) if o.pnl.notna().all() else np.nan,
                                **scores(d.net,d.attempts)))
                            daily.append(d.reset_index().assign(**key,policy=name,split=split))
    pd.concat(forecasts).to_parquet(OUT/"wait_forecasts.parquet",index=False,compression="zstd")
    pd.concat(daily).to_parquet(OUT/"wait_daily.parquet",index=False,compression="zstd")
    pd.DataFrame(stats).to_csv(OUT/"wait_scores.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=1):run()
