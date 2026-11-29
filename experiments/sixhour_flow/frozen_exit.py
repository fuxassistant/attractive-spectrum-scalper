"""Original quarter target against a 15-minute cap, executable breakeven and structural trailing."""
import numpy as np
import pandas as pd
from numba import njit
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at
from experiments.session_poi_profile.build import boundaries,PHASES
from .features import NS
from .first_waves import WAVES
from .native_first import WAVES as EXACT_WAVES
from .quarter_build import QUARTER
from .quarter_eval import metrics
from .organizer import DEST
from .models import partition

EXITS=QUARTER/'managed_days'


@njit(nogil=True)
def play(raw,t,b,a,seg,now,side,end,center,width,runner,breakeven):
    lag=100_000_000;arrival=now+lag;i=index_at(raw,t,seg,now);j=index_at(raw,t,seg,arrival)
    if i<0 or j<0 or seg[j]!=seg[i]:return np.nan,-1,-1,0,0,np.nan
    paid=(a[j] if side==1 else b[j])/10.;zpaid=side*(paid-center);protection=-width;half=(zpaid+width)/2;best=-np.inf
    why=0;met=0;raised=0;decision=max(arrival,end);worst=0.
    if arrival<end:
        for k in range(j,np.searchsorted(t,end,'right')):
            if seg[k]!=seg[i]:return np.nan,-1,-1,met,raised,np.nan
            mark=(b[k] if side==1 else a[k])/10.;z=side*(mark-center);worst=max(worst,side*(paid-mark));best=max(best,z)
            if z<=protection+1e-8:
                why=3 if protection>-width+1e-8 else 2;decision=max(arrival,t[k]);break
            if z>=width-1e-8:
                met=1
                if not runner:why=1;decision=max(arrival,t[k]);break
            if breakeven and best>=half-1e-8 and zpaid>protection:protection=zpaid;raised=1
            if runner and met:protection=max(protection,best-width/2)
    close=decision+lag;k=index_at(raw,t,seg,close)
    if k<j or seg[k]!=seg[i]:return np.nan,-1,-1,met,raised,np.nan
    mark=(b[k] if side==1 else a[k])/10.;cash=side*(mark-paid)
    return cash,close,why,met,raised,paid


def generate():
    EXITS.mkdir(exist_ok=True);pos=pd.read_parquet(QUARTER/'frozen_marks.parquet').query("origin=='sampled'")
    for d,g in pos.groupby('date'):
        path=EXITS/(d+'.parquet')
        if path.exists():continue
        ds=tape(d);clock=boundaries(d);sources={'sampled':WAVES,'native':EXACT_WAVES};centers={k:pd.read_parquet(sources[k]/(d+'.parquet')).set_index('uid').center for k in g.source.unique()};rows=[]
        for r in g.itertuples():
            c=centers[r.source].at[r.uid];now=r.decision_ns;end=clock[PHASES.index(r.phase)+1]
            for name,until,runner,be in [('fixed',end,False,False),('hard_15min',min(end,now+900*NS),False,False),
                       ('be_half',end,False,True),('ny_runner',end,r.phase=='NY',False),('all_runner',end,True,False),
                       ('ny_runner_be',end,r.phase=='NY',True)]:
                cash,closed,why,met,raised,paid=play(*ds,now,r.side,until,c,r.width,runner,be)
                if name=='fixed':assert np.isclose(cash,r.net,equal_nan=True) and why==r.why
                rows.append(dict(uid=r.uid,date=d,source=r.source,split=r.split,phase=r.phase,management=name,
                                 decision_ns=now,side=r.side,width=r.width,original=r.net,base_supported=r.supported,
                                 cash=cash,closed=closed,reason=why,target_seen=met,be_raised=raised,
                                 duration_min=(closed-now-NS//10)/(60*NS) if closed>=now else np.nan,
                                 risk_unit_cash=cash/max(1.,r.stop_room)))
        pd.DataFrame(rows).to_parquet(path,index=False,compression='zstd')


def evaluate():
    dates=np.array([p.stem for p in sorted(DEST.glob('*.parquet')) if p.stem>='2026-04-01']);f=pd.concat([pd.read_parquet(p) for p in sorted(EXITS.glob('*.parquet'))],ignore_index=True)
    key=['source','uid'];expected=pd.read_parquet(QUARTER/'frozen_marks.parquet').query("origin=='sampled'");assert len(f)==6*len(expected)
    support=f.groupby(key).cash.transform('count').eq(6)&f.base_supported;f['common']=support
    total=[];wk=[];outcomes=[]
    for (source,name),g in f.groupby(['source','management']):
        for split,p in g.groupby('split'):
            v=p[p.common];same=v[v.target_seen==1]
            outcomes.append(dict(source=source,rule=name,split=split,scheduled=len(p),known=len(v),had_original_target=len(same),raised=v.be_raised.sum(),
                    positive=(v.cash>1e-8).sum(),mean=v.cash.mean(),after_original_target=same.cash.mean(),
                    improvement_on_same_target=(same.cash-same.original).mean(),mean_win=v.loc[v.cash>0,'cash'].mean(),mean_loss=v.loc[v.cash<0,'cash'].mean(),
                    median_minutes=v.duration_min.median(),worst=v.cash.min(),q90=v.cash.quantile(.9)))
        for cover,ok in [('common',g.common),('own',g.cash.notna())]:
            for sizing,raw in [('oz',g.cash),('unit_risk',g.risk_unit_cash)]:
                p=g[['date','uid']].copy();p['v']=raw.where(ok);by=p.groupby('date').v
                d=pd.DataFrame({'date':dates,'split':[partition(x) for x in dates]});d['n']=d.date.map(by.size()).fillna(0);d['missing']=d.n-d.date.map(by.count()).fillna(0)
                d['net']=d.date.map(by.sum()).fillna(0.).mask(d.missing>0);d['week']=pd.to_datetime(d.date).dt.to_period('W').dt.start_time.dt.date.astype(str)
                rr,ww=metrics(d,dict(source=source,management=name,coverage=cover,sizing=sizing));total.extend(rr);wk.extend(ww)
    pd.DataFrame(total).to_csv(QUARTER/'managed_accounts.csv',index=False);pd.concat(wk).to_csv(QUARTER/'managed_weeks.csv',index=False)
    pd.DataFrame(outcomes).to_csv(QUARTER/'managed_paths.csv',index=False)


if __name__=='__main__':generate();evaluate()
