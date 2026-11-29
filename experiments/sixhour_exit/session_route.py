"""Slowly changing session-specific execution memory with an optional matured intraday ledger."""
import json
import numpy as np
import pandas as pd
from spectrum.canon import RegimeClock,load_canon
from .passive import DEST,DAYS
from .paths import BASE
from .passive_scores import ledger_stats
from .diagnostics import conf

ROOT=DEST/'session_route';ACTIONS=['market','0.0_15','0.0_60','0.5_15','0.5_60','1.0_15','1.0_60']


def prepare():
    dates=json.loads((DEST/'protocol.json').read_text())['all_dates'];f=pd.concat([pd.read_parquet(DAYS/(day+'.parquet')) for day in dates],ignore_index=True)
    prior=pd.read_parquet(BASE/'predictions.parquet').query("model=='geometry' and split=='train'").prob.quantile(.25)
    f=f[f.prob.ge(prior)].copy();f['method']=f.depth.astype(str)+'_'+f.ttl.astype(str)
    orig=f.drop_duplicates('id').copy().assign(method='market',pnl=lambda x:x.market,end=lambda x:x.market_end,status='filled')
    f=pd.concat([orig,f],ignore_index=True)
    u=orig.sort_values(['signal','id']).reset_index(drop=True);ids=u.id
    def columns(name):return f.pivot(index='id',columns='method',values=name).reindex(index=ids,columns=ACTIONS).to_numpy()
    pnl=columns('pnl').astype(float);end=columns('end').astype(np.int64)
    label=pnl-pnl[:,0,None];label[:,0]=pnl[:,0];maturity=np.maximum(end,end[:,0,None]);maturity[~np.isfinite(label)]=-1
    canon=RegimeClock(load_canon()).flags(u.signal.to_numpy()).reset_index(drop=True)
    u['regime']=np.select([canon.london&canon.new_york,canon.london,canon.new_york,canon.tokyo|canon.sydney],
        ['london_ny','london','new_york','asia_pacific'],default='none')
    u['wide']=u.post_spread.gt(.4+1e-9);u['far']=u.signal_room.abs().gt(2.+1e-9)
    return dates,f,u,label,maturity


def shrink(values,valid,previous,weight):
    n=valid.sum(axis=0);gross=np.where(valid,values,0.).sum(axis=0)
    return (gross+weight*previous)/(n+weight),n


def forecasts(dates,u,label,maturity):
    days=pd.to_datetime(u.day,utc=True).astype('int64').to_numpy();timeline=pd.to_datetime(dates,utc=True).asi8
    weeks=days-pd.to_datetime(u.day,utc=True).dt.weekday.to_numpy()*86400*10**9;ns=u.signal.to_numpy();regime=u.regime.to_numpy();wide=u.wide.to_numpy();far=u.far.to_numpy()
    first=pd.Timestamp('2026-04-01',tz='UTC').value;rows=[]
    for cadence in ('frozen','daily','weekly'):
        cut=np.full(len(u),first,np.int64) if cadence=='frozen' else (days if cadence=='daily' else weeks)
        for i in np.flatnonzero(days>=first):
            boundary=cut[i];prev=timeline[timeline<boundary];low=prev[-60] if cadence!='frozen' and len(prev)>=60 else 0
            history=(days>=low)&(days<boundary);train=history[:,None]&(maturity>=0)&(maturity<boundary)
            initial,_=shrink(label,train,np.zeros(label.shape[1]),1.);contexts={'global':initial}
            m=train&(regime==regime[i])[:,None];s,n=shrink(label,m,initial,24);contexts['session']=s
            m=m&(wide==wide[i])[:,None];v,_=shrink(label,m,s,24)
            m=m&(far==far[i])[:,None];full,support=shrink(label,m,v,24);contexts['full']=full
            today=(days==days[i])&(ns<ns[i]);now=today[:,None]&(maturity>=0)&(maturity<ns[i])
            consumed=int(maturity[train].max()) if train.any() else -1
            fresh=int(maturity[now].max()) if now.any() else -1
            assert consumed<boundary<=ns[i] and fresh<ns[i]
            for name,value in contexts.items():
                rec=dict(id=u.id.iat[i],day=u.day.iat[i],split=u.split.iat[i],signal=ns[i],regime=regime[i],cadence=cadence,
                    memory=name,cutoff=boundary,latest_past=consumed,latest_intraday=fresh,observed_today=int(now[:,0].sum()),
                    local_support_low=int(support.min()),local_support_high=int(support.max()))
                for live in (False,True):
                    ev=shrink(label,now,value,5)[0] if live else value
                    rows.append(dict(**rec,matured_today=live,**dict(zip(ACTIONS,ev))))
    return pd.DataFrame(rows)


def score(f,p,dates):
    ref=f[f.method.eq('market')];base={};res=[];weeks=[]
    for split,z in ref[ref.split.ne('train')].groupby('split'):
        cal=[d for d in dates if ('train' if d<'2026-04-01' else 'cal' if d<'2026-06-01' else 'test' if d<='2026-09-01' else 'sept')==split]
        s,l,_,w=ledger_stats(z,cal);base[split]=(w,cal)
        res.append(dict(split=split,cadence='base',memory='market',matured_today=False,allow_wait=False,**s))
    for (split,cadence,memory,live),g in p.groupby(['split','cadence','memory','matured_today']):
        source=f[f.split.eq(split)];old,cal=base[split]
        a=g[ACTIONS[1:]].to_numpy();best=a.argmax(axis=1);gain=a[np.arange(len(g)),best];want=np.where(gain>1e-8,np.asarray(ACTIONS[1:])[best],'market')
        for wait in (False,True):
            chosen=np.where(g.market.to_numpy()+np.maximum(gain,0.)>1e-8,want,'wait') if wait else want
            d=g[['id']].assign(method=chosen).merge(source,on=['id','method'],validate='one_to_one')
            st,l,_,w=ledger_stats(d,cal);pair=pd.concat([w.net,old.net],axis=1,keys=['policy','market']).dropna();pair=pair[w.days.reindex(pair.index)>=3]
            delta=pair.policy-pair.market;lo,hi=conf(delta)
            tag=dict(split=split,cadence=cadence,memory=memory,matured_today=live,allow_wait=wait);weeks.append(w.reset_index().assign(**tag))
            res.append(dict(**tag,**st,market_fills=int(l.method.eq('market').sum()),passive_fills=int((l.method.ne('market')&l.status.eq('filled')).sum()),
                wait=int((chosen=='wait').sum()),paired_weeks=len(delta),paired_sum=delta.sum(),paired_median=delta.median(),lo=lo,hi=hi))
    pd.DataFrame(res).to_csv(ROOT/'accounts.csv',index=False);pd.concat(weeks).to_csv(ROOT/'weeks.csv',index=False)


def run():
    ROOT.mkdir(exist_ok=True);dates,f,u,y,end=prepare();p=forecasts(dates,u,y,end);p.to_parquet(ROOT/'forecasts.parquet',index=False)
    score(f,p,dates)
    (ROOT/'verification.json').write_text(json.dumps(dict(forecast_rows=len(p),unique_decisions=p.id.nunique(),
        dates=len(dates),intraday_only_completed=True,maturity_violations=0),indent=2))


if __name__=='__main__':run()
