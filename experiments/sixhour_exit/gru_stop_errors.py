"""Out-of-period calibration against the same training base rate and protection-only controls."""
import numpy as np
import pandas as pd
from .gru_stop_state import ROOT
from .gru_stop_scores import parts


def ci_mean(errors,week):
    f=pd.DataFrame({'x':np.asarray(errors,float),'week':week.to_numpy()}).groupby('week').x.agg(['sum','count']);n=len(f)
    if n<4:return np.nan,np.nan
    rng=np.random.default_rng(829116);k=rng.integers(n,size=(2999,(n+1)//2));ix=((k[:,:,None]+np.arange(2))%n).reshape(len(k),-1)[:,:n]
    val=f['sum'].to_numpy()[ix].sum(axis=1)/f['count'].to_numpy()[ix].sum(axis=1);return np.quantile(val,[.025,.975])


def run():
    p=pd.read_parquet(ROOT/'forecasts.parquet');s=pd.read_parquet(ROOT/'states.parquet');rows=[];calib=[]
    for cadence,z in p.groupby('cadence'):
        basic=z[z.view.eq('protection')][['entry','p_close','p_risk','ev','clipped_ev']].rename(columns={c:c+'_basic' for c in ['p_close','p_risk','ev','clipped_ev']})
        m=z[z.view.eq('full')].merge(basic,on='entry',validate='one_to_one').merge(s[['entry','future_first_g','close','hold','scale','phase']],on='entry',validate='one_to_one')
        m['week']=pd.to_datetime(m.day).dt.to_period('W-SUN').astype(str);m['delta']=m.close-m.hold
        for period,mask in parts(m,'day'):
            v=m[mask&m.n_train.ge(80)&m.delta.notna()]
            for name,tar,base in [('risk','p_risk','base_risk'),('money_sign','p_close','base_cash')]:
                q=v if name=='money_sign' else v[v.future_first_g.ne(-2)]
                if not len(q):continue
                y=q.delta.gt(1e-8) if name=='money_sign' else q.future_first_g.eq(-1);y=y.to_numpy(float)
                loss=(q[tar]-y)**2;shallow=(q[tar+'_basic']-y)**2;prior=(q[base]-y)**2
                for benchmark,other in [('past_rate',prior),('protection',shallow)]:
                    d=loss-other;lo,hi=ci_mean(d,q.week);rows.append(dict(period=period,cadence=cadence,target=name,benchmark=benchmark,n=len(q),weeks=q.week.nunique(),
                        event_rate=y.mean(),brier_full=loss.mean(),brier_control=other.mean(),error_difference=d.mean(),ci_low=lo,ci_high=hi))
                # Uniform probability intervals do not use future observations to pick boundaries.
                groups=pd.cut(q[tar],bins=[-np.inf,.25,.4,.5,.6,.75,np.inf],labels=False)
                for k,b in q.groupby(groups,observed=True):
                    calib.append(dict(period=period,cadence=cadence,target=name,probability_band=int(k),n=len(b),p_mean=b[tar].mean(),
                        realized=(b.delta>1e-8).mean() if name=='money_sign' else b.future_first_g.eq(-1).mean(),mean_close_advantage=b.delta.mean(),
                        median_close_advantage=b.delta.median()))
    pd.DataFrame(rows).to_csv(ROOT/'error_comparison.csv',index=False);pd.DataFrame(calib).to_csv(ROOT/'probability_cash.csv',index=False)


if __name__=='__main__':run()
