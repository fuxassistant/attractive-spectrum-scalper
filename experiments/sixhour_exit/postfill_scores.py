"""Compare staying with the original POI to an executable exit after confirmed passive fill."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from .postfill import ROOT
from .passive import DEST,DAYS
from .paths import BASE
from .passive_scores import ledger_stats
from .diagnostics import conf

GEO=['side','depth','proof','initial_ahead','wait_s','prob','kind','clock','mark','spread','room','minutes']
TAPE=[x+str(s) for s in (5,30) for x in ('move','eff','range','spread_mean','volume','flow','at_share')]


def forecasts(states,dates):
    timeline=pd.to_datetime(dates,utc=True).asi8;out=[]
    for delay,raw in states[states.eligible].groupby('delay'):
        z=raw.reset_index(drop=True).copy();z.initial_ahead=np.log1p(z.initial_ahead.clip(lower=0));z.wait_s=np.log1p(z.wait_s)
        y=z.scratch-z.hold;terminal=np.maximum(z.scratch_end,z.hold_end);day=pd.to_datetime(z.day,utc=True).astype('int64')
        week=day-pd.to_datetime(z.day,utc=True).dt.weekday*86400*10**9;first=pd.Timestamp('2026-04-01',tz='UTC').value
        for model,cols in [('geometry',GEO),('tape',GEO+TAPE)]:
            x=pd.get_dummies(z[cols],dtype=float).replace([np.inf,-np.inf],np.nan)
            for cadence in ('frozen','daily','weekly'):
                group=pd.Series(first,index=z.index) if cadence=='frozen' else (day if cadence=='daily' else week)
                outside=z.split.ne('train')
                for cutoff in np.sort(group[outside].unique()):
                    train=day.lt(cutoff)&terminal.ge(0)&terminal.lt(cutoff)&y.notna();prev=timeline[timeline<cutoff]
                    if cadence!='frozen' and len(prev)>60:train &= day.ge(prev[-60])
                    apply=outside&group.eq(cutoff);p=z.loc[apply,['id','depth','fill','now','day','split','delay']].copy()
                    p['model']=model;p['cadence']=cadence;p['cutoff']=cutoff;p['latest']=terminal[train].max() if train.any() else -1;p['n']=int(train.sum());p['ev']=0.
                    if train.sum()>=120:
                        a=x[train];med=a.median().fillna(0.);iq=(a.quantile(.75)-a.quantile(.25)).replace(0.,1.).fillna(1.)
                        def mat(m):
                            v=x[m];return np.c_[((v.fillna(med)-med)/iq).clip(-6,6).to_numpy(),v.isna().to_numpy(float)]
                        reg=Ridge(alpha=60.).fit(mat(train),y[train],sample_weight=np.full(int(train.sum()),1/3))
                        p['ev']=reg.predict(mat(apply))
                    assert p.latest.lt(cutoff).all() and p.now.ge(cutoff).all();out.append(p)
    return pd.concat(out,ignore_index=True)


def render_action(z,selected):
    out=z.copy();out['changed']=np.asarray(selected,bool)&out.eligible.fillna(False).to_numpy(bool)
    out.loc[out.changed,'pnl']=out.loc[out.changed,'scratch'].to_numpy()
    out.loc[out.changed,'end']=out.loc[out.changed,'scratch_end'].to_numpy(dtype='int64')
    return out


def run():
    dates=json.loads((DEST/'protocol.json').read_text())['all_dates'];states=pd.read_parquet(ROOT/'states.parquet')
    p=forecasts(states,dates);p.to_parquet(ROOT/'forecasts.parquet',index=False)
    rows=pd.concat([pd.read_parquet(DAYS/(d+'.parquet')) for d in dates],ignore_index=True)
    cut=pd.read_parquet(BASE/'predictions.parquet').query("model=='geometry' and split=='train'").prob.quantile(.25)
    def split_of(day):
        return 'train' if day<'2026-04-01' else 'cal' if day<'2026-06-01' else 'test' if day<='2026-09-01' else 'sept'
    calmap={s:[d for d in dates if split_of(d)==s] for s in set(rows.split)}
    f=rows[rows.prob.ge(cut)];out=[];wk=[];proofs=[];metrics=[]
    for delay,part in states.groupby('delay'):
        keys=['id','depth','fill'];cols=keys+['eligible','scratch','scratch_end','weak','mark','spread']
        part=part.copy();part['scratch_end']=part.scratch_end.astype('Int64')
        data=f.merge(part[cols],on=keys,how='left',validate='many_to_one')
        for col in ('eligible','weak'):data[col]=data[col].astype('boolean').fillna(False).astype(bool)
        for (split,depth,ttl),z in data.groupby(['split','depth','ttl']):
            days=sorted(calmap[split]);base=render_action(z,np.zeros(len(z),bool))
            bs,bl,_,bw=ledger_stats(base,days);valid=bl[bl.eligible];typ=[]
            for typ,g in valid.groupby('proof'):
                d=g.scratch-g.pnl;proofs.append(dict(split=split,delay=delay,depth=depth,ttl=ttl,proof=typ,n=len(g),known=d.count(),
                    avg_mark=g.mark.mean(),scratch=g.scratch[d.notna()].sum(),hold=g.pnl[d.notna()].sum(),gain=d.sum(),avg=d.mean()))
            plans={'hold':base,'scratch':render_action(z,z.eligible),'through':render_action(z,z.proof.eq('through')),
                   'weak':render_action(z,z.weak.fillna(False))}
            for (name,cadence),pred in p[(p.split==split)&(p.depth==depth)&(p.delay==delay)].groupby(['model','cadence']):
                a=z.merge(pred[keys+['ev']],on=keys,how='left',validate='many_to_one')
                plans[name+'_'+cadence]=render_action(a,a.ev.gt(1e-8))
                plans[name+'_'+cadence+'_half_spread']=render_action(a,a.ev.gt(.5*a.spread+1e-8))
                e=a[a.eligible];delta=e.scratch-e.pnl
                metrics.append(dict(split=split,delay=delay,depth=depth,ttl=ttl,model=name,cadence=cadence,n=delta.count(),
                    rank=e.ev.corr(delta,method='spearman'),mean_increment=delta.mean(),mean_forecast=e.ev.mean()))
            for name,zp in plans.items():
                st,led,_,w=ledger_stats(zp,days);pair=pd.concat([w.net,bw.net],axis=1,keys=['policy','base']).dropna();pair=pair[w.days.reindex(pair.index)>=3]
                delta=pair.policy-pair.base;lo,hi=conf(delta)
                match=zp.set_index('id').loc[bl.id];d=match.pnl.to_numpy()-bl.pnl.to_numpy();tag=dict(split=split,delay=delay,depth=depth,ttl=ttl,policy=name)
                out.append(dict(**tag,**st,actually_scratched=int(led.changed.sum()),hold_week=bs['median_week'],hold_sum=bs['known_sum'],
                      paired_weeks=len(delta),paired_median=delta.median(),paired_sum=delta.sum(),lo=lo,hi=hi,same_known=np.isfinite(d).sum(),same_increment=np.nansum(d)))
                wk.append(w.reset_index().assign(**tag))
    pd.DataFrame(out).to_csv(ROOT/'accounts.csv',index=False);pd.DataFrame(metrics).to_csv(ROOT/'metrics.csv',index=False)
    pd.DataFrame(proofs).to_csv(ROOT/'proofs.csv',index=False);pd.concat(wk).to_csv(ROOT/'weeks.csv',index=False)
    (ROOT/'verification.json').write_text(json.dumps(dict(unique_states=len(states),eligible=int(states.eligible.sum()),forecasts=len(p),maturity_violations=0),indent=2))


if __name__=='__main__':
    with threadpool_limits(1):run()
