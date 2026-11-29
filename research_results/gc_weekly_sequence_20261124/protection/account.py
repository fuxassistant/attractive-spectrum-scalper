"""Past-only cash uplift of alternative protective exits; compare common and freed clocks."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
RUN=HERE.parent
sys.path.insert(0,str(RUN/"allocation"))
from session_rule import allocate,data,release,evaluate

ARMS=["base","take4","stop2","lock2","lock4","level"]
DELTA=["d_"+a for a in ARMS]


def choices(d):
    assignments={a:np.full(len(d),k) for k,a in enumerate(ARMS)}
    scopes={"past_all":[],"past_context":["base","vwap"],"past_context_risk":["base","vwap","risk_group"]}
    assignments.update({k:np.zeros(len(d),dtype=int) for k in scopes})
    receipts=[]
    for fold in range(4,44):
        now=d[d.fold_id.eq(fold)].copy()
        if now.empty:continue
        past=d[d.fold_id.between(max(0,fold-8),fold-1)&d.exit_base.ge(0)&d.exit_base.lt(now.signal_ns.min())].copy()
        if len(past)<12:continue
        median=past.groupby('base').risk.median()
        for frame in [past,now]:
            frame['risk_group']=frame.risk.ge(frame.base.map(median).fillna(past.risk.median()))
        prior=past[DELTA].mean().fillna(0).to_numpy()
        for key,levels in scopes.items():
            value=np.tile(prior,(len(now),1))
            for k in range(1,len(levels)+1):
                keys=levels[:k]
                gb=past.groupby(keys,dropna=False)[DELTA]
                totals=now[keys].merge(gb.sum().reset_index(),on=keys,how='left',sort=False)[DELTA].fillna(0).to_numpy()
                count=now[keys].merge(gb.count().reset_index(),on=keys,how='left',sort=False)[DELTA].fillna(0).to_numpy()
                value=np.where(count>=12,(totals+40*value)/(40+count),value)
            assignments[key][now.index]=value.argmax(1)
        receipts.append(dict(fold=fold,history=len(past),until_ns=int(past.exit_base.max()),
                             first_signal_ns=int(now.signal_ns.min())))
    return assignments,receipts


def main():
    d=allocate(data()).merge(pd.read_parquet(HERE/"native_actions.parquet"),on="origin_id",validate="one_to_one")
    p=pd.read_parquet(RUN/"mamba/runs/core/predictions.parquet",columns=["origin_id","p_break"])
    d=d.merge(p.rename(columns={"p_break":"risk"}),on="origin_id",validate="one_to_one").reset_index(drop=True)
    assert d.signal_ns.is_monotonic_increasing and len(d)==2500 and d.risk.notna().all()
    for a in ARMS:d['d_'+a]=d['cash_'+a]-d.cash_base
    plans,receipts=choices(d)
    cash=d[['cash_'+a for a in ARMS]].to_numpy()
    ends=d[['exit_'+a for a in ARMS]].to_numpy()
    rows=np.arange(len(d))
    outcomes=[];weeks=[];details=[]
    for strat in ['original','context_threshold']:
        accept=d[strat].ne(0).to_numpy()
        ref=release.queue(d.signal_ns.to_numpy(),d.exit_base.to_numpy(),accept)
        basic=np.where(ref,d.cash_base,np.nan)
        ref_week=pd.Series(basic).groupby(d.fold_id).sum().reindex(range(44),fill_value=0)
        assert np.isclose(ref_week.sum(),82.5 if strat=='original' else 293.3)
        for key,idx in plans.items():
            net,candidate_close=cash[rows,idx],ends[rows,idx]
            free=release.queue(d.signal_ns.to_numpy(),candidate_close,accept)
            for name,slots in [('same',ref),('released',free)]:
                netpos=np.where(slots,net,np.nan)
                by=pd.Series(netpos).groupby(d.fold_id).sum().reindex(range(44),fill_value=0.)
                delta=by-ref_week
                cl,ch=evaluate.ci(by);lo,hi=evaluate.ci(delta)
                mask=slots&np.isfinite(net)
                matched=mask&ref&d.cash_base.notna().to_numpy()
                paired=np.where(matched,net-d.cash_base,0)
                outcomes.append(dict(strategy=strat,model=key,clock=name,sent=slots.sum(),known=mask.sum(),
                    unknown=slots.sum()-mask.sum(),net=by.sum(),lo=cl,hi=ch,delta=delta.sum(),delta_lo=lo,delta_hi=hi,
                    dd=evaluate.max_dd(net[mask]),ex_best=by.sum()-by.max(),changed=(slots&(candidate_close!=d.exit_base)).sum(),
                    former_losses=paired[d.cash_base.lt(0)].sum(),former_wins=paired[d.cash_base.gt(0)].sum(),
                    new_slots=(slots&~ref).sum(),lost_slots=(~slots&ref).sum(),profitable_weeks=by.gt(0).sum()))
                weeks.extend(dict(strategy=strat,plan=key,clock=name,fold=i,net=v) for i,v in by.items())
            if strat=='context_threshold':
                details.extend(dict(origin_id=o,plan=key,arm=ARMS[i],selected=sel,net=n,exit_ns=e)
                    for o,i,sel,n,e in zip(d.origin_id,idx,free,net,candidate_close))
    w=pd.DataFrame(weeks)
    pair=[]
    for (strat,clock),g in w.groupby(['strategy','clock']):
        mat=g.pivot(index='fold',columns='plan',values='net')
        for candidate,control in [('past_context_risk','past_context'),('past_context','past_all'),('past_context_risk','base')]:
            diff=mat[candidate]-mat[control]
            lo,hi=evaluate.ci(diff)
            pair.append(dict(strategy=strat,clock=clock,plan=candidate,control=control,diff=diff.sum(),lo=lo,hi=hi,
                             wins=(diff>1e-8).sum(),losses=(diff<-1e-8).sum()))
    pd.DataFrame(receipts).to_csv(HERE/'history.csv',index=False)
    pd.DataFrame(outcomes).to_csv(HERE/'accounts.csv',index=False)
    pd.DataFrame(pair).to_csv(HERE/'paired.csv',index=False)
    pd.DataFrame(details).to_parquet(HERE/'choices.parquet',index=False)
    w.to_csv(HERE/'weekly.csv',index=False)
    print(pd.DataFrame(outcomes).query("strategy=='context_threshold' and clock=='released'")[['model','known','net','dd','delta']].round(1).to_string(index=False))


if __name__=='__main__':main()
