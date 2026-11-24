from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;RUN=HERE.parent
sys.path.insert(0,str(RUN/'evaluation'))
from evaluate import ci


def past_shift():
    fields=['x_run_seconds','x_contracts_per_dollar','x_spread','x_today_range']
    meta=pd.read_parquet(RUN/'data/meta.parquet',columns=['origin_id','date','scale','family'])
    src=pd.read_parquet(RUN.parent/'gc_session_trend_20261124/data/opportunities.parquet',columns=['origin_id',*fields])
    d=meta.merge(src,on='origin_id',validate='one_to_one')
    d[fields]=np.log1p(d[fields])
    d['week']=pd.to_datetime(d.date).dt.to_period('W-SUN').dt.start_time
    oct_samples=d[d.date<'2025-11-03'].groupby(['scale','family'])[fields]
    iqr=oct_samples.quantile(.75)-oct_samples.quantile(.25)
    iqr=iqr.where(iqr.gt(1e-6),oct_samples.std()).fillna(1.).clip(lower=.01)
    m=d.groupby(['week','scale','family'])[fields].median()
    w=m.index.get_level_values(0).unique().sort_values();history=[];rows=[]
    for i,week in enumerate(w):
        shift=np.nan;bound=np.nan
        if i>=5:
            window=m[m.index.get_level_values(0).isin(w[i-5:i-1])].groupby(level=[1,2]).median()
            val=((m.loc[w[i-1]]-window)/iqr).abs().to_numpy()
            shift=float(np.nanmedian(val))
        if np.isfinite(shift) and len(history)>=4:bound=np.median(history[-8:])
        if week>=pd.Timestamp('2025-11-03'):
            label='warmup' if not np.isfinite(bound) else 'high' if shift>bound else 'low'
            rows.append(dict(week=str(week.date()),shift=shift,cutoff=bound,past_state=label))
        if np.isfinite(shift):history.append(shift)
    out=pd.DataFrame(rows)
    assert len(out)==44
    out.to_csv(HERE/'past_state.csv',index=False)
    return out


def logerr(y,p):
    mask=np.isfinite(y)&np.isfinite(p)
    return np.where(mask,-np.log(np.where(y>0,p,1-p).clip(1e-7,1)),np.nan)


def main():
    states=past_shift().set_index('week')
    base=pd.read_parquet(RUN/'evaluation/ledger.parquet')
    base=base[base.common].set_index('origin_id')
    weeks=[];sums=[]
    for family,source in [('lstm',{'base':'base','cycle':'step_lr','low':'low_lr'}),
            ('mamba',{'base':'mamba_core','cycle':'mamba_decay_cycle','low':'mamba_lr_low','mean_lr':'mamba_mean_cycle_lr'})]:
        issued=pd.read_parquet(RUN/family/'predictions.parquet',columns=['origin_id','variant','p_follow','p_reach','p_break'],
                               filters=[('variant','in',list(source.values()))])
        modes={}
        for mode,name in source.items():
            p=issued[issued.variant==name].set_index('origin_id')
            if len(p)!=44200:continue
            j=base.join(p,how='left');assert j.p_follow.notna().all()
            for key,y in [('side','y_follow'),('reach','y_reach'),('break','y_break')]:
                model_score={'side':'p_follow','reach':'p_reach','break':'p_break'}[key]
                j[key]=logerr(j[y].to_numpy(),j[model_score].to_numpy())
            j['cash']=np.where(j.p_follow>=.5,j.follow,j.opp)
            modes[mode]=j.groupby('week').agg(side=('side','mean'),reach=('reach','mean'),
                                   gap=('break','mean'),cash=('cash','sum')).join(states)
        for state in ['high','low']:
            selected=modes['base'].copy();use=selected.past_state.eq(state)
            selected.loc[use]=modes['cycle'].loc[use]
            modes['cycle_if_'+state]=selected
        for mode,frame in modes.items():
            weekly=frame.reset_index().assign(family=family,mode=mode)
            weeks.append(weekly)
            for sub,mask in [('all',frame.past_state.notna()),('high',frame.past_state.eq('high')),('low',frame.past_state.eq('low'))]:
                g=frame[mask];ref=modes['base'].loc[mask]
                ds=ref.side-g.side;dc=g.cash-ref.cash
                # For headline uncertainty maintain all 44 calendar positions, including warmup.
                sl,sh=ci(ds);cl,ch=ci(dc)
                sums.append(dict(family=family,mode=mode,regime=sub,n=len(g),side_ll=g.side.mean(),reach_ll=g.reach.mean(),
                    break_ll=g.gap.mean(),side_gain=ds.mean(),side_lo=sl/len(g),side_hi=sh/len(g),net=g.cash.sum(),
                    money_gain=dc.sum(),money_lo=cl,money_hi=ch))
    pd.concat(weeks,ignore_index=True).to_csv(HERE/'weekly.csv',index=False)
    pd.DataFrame(sums).to_csv(HERE/'comparison.csv',index=False)


if __name__=='__main__':main()
