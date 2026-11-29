"""How far first session-edge tests travel before a Renko or a market-session clock expires."""
import numpy as np
import pandas as pd
from numba import njit
from experiments.landmark_level_routes.paths import index_at
from experiments.brick_risk_player.build import tape
from experiments.session_poi_profile.build import boundaries,PHASES
from .features import OUT,NS
from .organizer import DEST
from .edge_first import FIRST
from .first_waves import WAVES
from .models import partition,TRAIN_END
from .poc import execute
from .event_eval import expand,hash_coin
from .evaluate import ledger

SCALED=OUT/'first_scaled'


@njit(nogil=True)
def race(raw,t,b,a,seg,start,end,center,direction,bar):
    i=index_at(raw,t,seg,start)
    if i<0:return np.nan,-1
    for j in range(i,np.searchsorted(t,end,'right')):
        if seg[j]!=seg[i]:return np.nan,-1
        value=direction*((a[j]+b[j])/20.-center)
        if value>=bar-1e-8:return 1.,max(t[j],start)
        if value<=-bar+1e-8:return -1.,max(t[j],start)
    final=index_at(raw,t,seg,end)
    if final<i or seg[final]!=seg[i]:return np.nan,-1
    return 0.,end


def day(path):
    dest=SCALED/path.name
    if dest.exists():return
    waves=pd.read_parquet(path)
    if not len(waves):pd.DataFrame().to_parquet(dest);return
    f=waves[(waves.kind=='edge')&(waves.toward!=0)]
    bounds=boundaries(path.stem);data=tape(path.stem);levels=pd.read_parquet(FIRST/path.name);rows=[]
    for r in f.itertuples():
        level=levels[(levels.kind=='interior')&(levels.phase==r.phase)&(levels.outward==r.outward)].iloc[0]
        quarter=abs(r.center-level.center);phase_end=int(bounds[PHASES.index(r.phase)+1]);assert quarter>=1-1e-8
        now=r.decision_ns;direction=r.toward;change=r.r50_retreat_change
        state='compressed' if change<=-1+1e-8 else ('expanded' if change>=1-1e-8 else 'other')
        for size,width in [('usd2',2.),('recent_range',r.unit),('range_quarter',quarter)]:
            for clock,end in [('renko',int(r.deadline)),('phase_end',phase_end)]:
                row=dict(uid=r.uid,date=r.date,split=partition(r.date),phase=r.phase,state=state,toward=direction,
                         decision_ns=now,release=phase_end+NS//10,size=size,width=width,clock=clock,initial=r.initial)
                for bank,c,dr in [('real',r.center,direction),('mirror',2*r.mid-r.center,-direction)]:
                    q,at=race(*data,now,end,c,dr,width);row[bank+'_class']=q
                    row[bank+'_second']=(at-now)/NS if at>=0 else np.nan
                    for tag,side in [('pass',dr),('reflect',-dr)]:
                        cash,_,_=execute(*data,now,side,end,c,width,width,False,NS//10);row[bank+'_'+tag]=cash
                    if size=='usd2' and clock=='renko':
                        for target in ('class','pass','reflect'):
                            assert np.isclose(row[bank+'_'+target],getattr(r,bank+'_'+target),equal_nan=True)
                rows.append(row)
    pd.DataFrame(rows).to_parquet(dest,index=False,compression='zstd')


def evaluate():
    dates=[p.stem for p in sorted(DEST.glob('*.parquet')) if p.stem>=TRAIN_END]
    parts=[pd.read_parquet(p) for p in sorted(SCALED.glob('*.parquet'))];f=pd.concat([p for p in parts if len(p)],ignore_index=True)
    result=[];accounts=[];weeks=[]
    for (size,clock),g in f.groupby(['size','clock']):
        g=g.sort_values(['date','decision_ns','uid']).reset_index(drop=True)
        for split,q in g.groupby('split'):
            for state,m in [('all',q),*list(q.groupby('state'))]:
                for bank in ('real','mirror'):
                    y=m[bank+'_class'];obs=y.notna();resolved=y.isin([-1,1]);n=int(obs.sum());
                    result.append(dict(size=size,clock=clock,split=split,state=state,bank=bank,n=len(m),known=n,unknown=len(m)-n,
                              width_median=m.width.median(),p_pass=y.eq(1).sum()/n if n else np.nan,p_reflect=y.eq(-1).sum()/n if n else np.nan,
                              p_timer=y.eq(0).sum()/n if n else np.nan,median_if_resolved_s=m.loc[resolved,bank+'_second'].median(),
                              mean_pass=m[bank+'_pass'].mean(),mean_reflect=m[bank+'_reflect'].mean()))
        both=g.state.isin(['compressed','expanded']).to_numpy();push=g.state.eq('compressed').to_numpy()
        anyrow=np.ones(len(g),dtype=bool);coin=hash_coin(g.decision_ns.to_numpy())
        for model,side,allow in [('pass',anyrow,anyrow),('reflect',~anyrow,anyrow),('coin',coin,anyrow),('rule',push,both),('rule_flip',~push,both),('rule_coin',coin,both),('wait',anyrow,~anyrow)]:
            for bank in ('real','mirror'):
                p=g[['uid','date','decision_ns','release']].copy();known=g[[b+'_'+a for b in ('real','mirror') for a in ('pass','reflect')]].notna().all(axis=1)
                p['cash']=np.where(side,g[bank+'_pass'],g[bank+'_reflect']);p.loc[~known,'cash']=np.nan
                dd,tx=ledger(p,allow.astype(float),'cash','release',dates);dd['split']=dd.date.map(partition);tx['split']=tx.date.map(partition)
                rr,ww=expand(dd,tx,dict(size=size,clock=clock,model=model,arm=bank));accounts.extend(rr);weeks.extend(ww)
    pd.DataFrame(result).to_csv(OUT/'first_scaled_physical.csv',index=False);pd.DataFrame(accounts).to_csv(OUT/'first_scaled_accounts.csv',index=False)
    pd.concat(weeks).to_csv(OUT/'first_scaled_weeks.csv',index=False)


def run():
    SCALED.mkdir(exist_ok=True);paths=[p for p in sorted(DEST.glob('*.parquet')) if p.stem>=TRAIN_END]
    for i,p in enumerate(paths):
        day(WAVES/p.name)
        if (i+1)%30==0:print(i+1,p.stem,flush=True)
    evaluate()


if __name__=='__main__':run()
