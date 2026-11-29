"""Offset logistic models separate bracket geometry from an increment in direction probability."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from .paths import BASE,OUT
from .scores import choose,summarize,account

DEST=OUT/'barriers'
GEOM=['loss_room','distance','remaining','elapsed','target_days','target_age']
FULL=GEOM+['spread','giveback','mae','range5','eff5','move5','range30','eff30','move30','range120','eff120','eff300','kind','clock']


def model(x,train,apply,prior,y):
    if train.sum()<40:return prior[apply]
    tr=x.loc[train];m=tr.median().fillna(0.)
    iq=(tr.quantile(.75)-tr.quantile(.25)).replace(0.,1.).fillna(1.)
    def matrix(mask):
        a=x.loc[mask];return np.c_[np.ones(len(a)),((a.fillna(m)-m)/iq).clip(-5,5).to_numpy(),a.isna().to_numpy(float)]
    a=matrix(train);target=y[train];offset=np.log(prior[train]/(1-prior[train]));reg=np.full(a.shape[1],30.);reg[0]=5.
    def objective(b):
        z=offset+a@b
        return np.logaddexp(0,z).sum()-target@z+.5*(reg*b)@b,a.T@(expit(z)-target)+reg*b
    opt=minimize(objective,np.zeros(a.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':120,'ftol':1e-10});assert opt.success,opt.message
    return expit(np.log(prior[apply]/(1-prior[apply]))+matrix(apply)@opt.x)


def dates():
    h=pd.read_csv(BASE.parent/'session_poi_profile/sessions.csv')[['day','split']]
    s=pd.DataFrame(json.loads((OUT.parent/'sixhour_forward/inputs/contract_census.json').read_text()))
    return pd.concat([h,s[['date']].rename(columns={'date':'day'}).assign(split='sept')])


def forecasts(f):
    z=f[f.contact.ge(0)&f.gain.gt(0)&f.distance.notna()].copy().reset_index(drop=True)
    z['loss_room']=np.minimum(z.gain*.5,z.gap)
    prior=(z.loss_room/(z.loss_room+z.distance)).clip(.001,.999).to_numpy();hit=z.next_reason.eq(1).to_numpy(float)
    delta=z.next-z.close;ideal=np.where(hit>0,z.distance,-z.loss_room);residual=delta-ideal
    valid=delta.notna()&z.next_reason.ge(0)&z.next_end.ge(0);days=pd.to_datetime(z.day,utc=True)
    day=pd.Series([x.value for x in days],index=z.index);week=day-days.dt.weekday*86400*10**9
    all_days=np.sort(pd.Series([x.value for x in pd.to_datetime(f.day.unique(),utc=True)]).unique())
    split=z.split.ne('train');first=pd.Timestamp('2026-04-01',tz='UTC').value
    features={kind:pd.get_dummies(z[list(cols)],dtype=float).replace([np.inf,-np.inf],np.nan) for kind,cols in [('geometry',GEOM),('context',FULL)]}
    result=[]
    for cadence in ('frozen','daily','weekly'):
        group=day if cadence=='daily' else (week if cadence=='weekly' else pd.Series(first,index=z.index))
        for cutoff in np.sort(group[split].unique()):
            earlier=all_days[all_days<cutoff];hist=day.lt(cutoff)
            if cadence!='frozen' and len(earlier)>60:hist &= day.ge(earlier[-60])
            train=hist&valid&z.next_end.lt(cutoff)&z.close_end.lt(cutoff);apply=split&group.eq(cutoff)
            assert z.loc[apply,'contact'].min()>=cutoff
            cash_error=residual[train].sum()/(train.sum()+20.)
            probs=dict(constant=np.full(apply.sum(),(hit[train].sum()+1)/(train.sum()+2)),barrier=prior[apply])
            for typ,x in features.items():probs[typ]=model(x,train,apply,prior,hit)
            pub=z.loc[apply,['id','split','day','contact','loss_room','distance','spread','prob']]
            for k,prob in probs.items():
                # The analytical null is intentionally left at zero expected ideal gain.
                edge=prob*(pub.distance+pub.loss_room)-pub.loss_room
                if k=='barrier':edge=np.zeros(len(pub))
                result.append(pub.assign(model=k,cadence=cadence,cutoff=cutoff,n_training=train.sum(),last_mature=z.loc[train,'next_end'].max(),
                    p=prob,p_geometry=prior[apply],execution_correction=cash_error,edge=edge,ev=edge+cash_error))
    return pd.concat(result,ignore_index=True)


def run():
    DEST.mkdir(exist_ok=True);f=pd.concat([pd.read_parquet(OUT/'paths.parquet'),pd.read_parquet(OUT/'forward/paths.parquet')],ignore_index=True).query('cap==4').reset_index(drop=True)
    p=forecasts(f);p.to_parquet(DEST/'predictions.parquet',index=False);cal=dates();metrics=[];acc=[];components=[]
    cut_hist=f[f.split=='train'].prob
    for q in (.25,.75):
        subset=f[f.prob>=cut_hist.quantile(q)]
        for split,g in subset.groupby('split'):
            if split=='train':continue
            days=cal.loc[cal.split==split,'day'];close=choose(g,np.full(len(g),'close'));ledger=account(close)
            cc=ledger[ledger.contact.ge(0)&ledger.gain.gt(0)&ledger.distance.notna()&ledger.next.notna()];yes=cc.next_reason.eq(1);plus=cc.next-cc.close
            if yes.any() and (~yes).any():
                w=plus[yes].mean();l=plus[~yes].mean();components.append(dict(quantile=q,split=split,n=len(cc),hits=yes.sum(),hit_rate=yes.mean(),
                    mean_on_target=w,mean_other=l,historical_break_even_fraction=-l/(w-l),net=plus.sum()))
            for (typ,cadence),scores in p[p.split==split].groupby(['model','cadence']):
                tab=cc[['id','day','next_reason']].merge(scores[['id','p','p_geometry']],on='id',validate='one_to_one')
                y=tab.next_reason.eq(1).to_numpy(float);b=np.mean((tab.p-y)**2);ref=np.mean((tab.p_geometry-y)**2)
                metrics.append(dict(quantile=q,split=split,model=typ,cadence=cadence,n=len(tab),hit=y.mean(),brier=b,
                    vs_geometry=b-ref,auc=roc_auc_score(y,tab.p) if len(np.unique(y))==2 else np.nan))
                z=g.merge(scores[['id','ev']],how='left',on='id',validate='one_to_one')
                for limit in ('zero','half_spread'):
                    threshold=0 if limit=='zero' else .5*z.spread
                    select=z.ev.gt(threshold+1e-8);result=choose(z,np.where(select,'next','close'))
                    stat,led,w=summarize(result,days);acc.append(dict(quantile=q,split=split,model=typ,cadence=cadence,
                        gate=limit,**stat,holds=int(led.arm.eq('next').sum())))
    pd.DataFrame(metrics).to_csv(DEST/'metrics.csv',index=False);pd.DataFrame(acc).to_csv(DEST/'accounts.csv',index=False)
    pd.DataFrame(components).to_csv(DEST/'barrier_payoffs.csv',index=False)


if __name__=='__main__':
    with threadpool_limits(1):run()
