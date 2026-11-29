"""Economic comparison on a common opening book, activity-preserving nulls and conditional support."""
import numpy as np
import pandas as pd

from .paths import OUT, BASE
from .scores import choose, account

SEED=291126


def period(x):
    return pd.to_datetime(x).dt.to_period('W-SUN').astype(str)


def conf(x):
    x=np.asarray(x,float);n=len(x)
    if n<3:return [np.nan,np.nan]
    rng=np.random.default_rng(SEED)
    starts=rng.integers(n,size=(5000,(n+1)//2))
    take=((starts[:,:,None]+np.arange(2))%n).reshape(len(starts),-1)[:,:n]
    return np.quantile(np.median(x[take],axis=1),[.025,.975])


def matched(g):
    base=choose(g,np.full(len(g),'close'))
    return account(base).reset_index(drop=True)


def test_null(rows,forecasts,dates):
    records=[]
    arr=np.column_stack([np.zeros(len(rows)),rows.next-rows.close,rows.trail-rows.close]);arms=('close','next','trail')
    eligible=rows.distance.notna()&rows.contact.ge(0)&rows.gain.gt(0)
    weeks=period(rows.day)
    strata=pd.DataFrame(dict(week=weeks,side=rows.side,dist=rows.distance.ge(2),eligible=eligible))
    strata_idx=[v.index.to_numpy() for _,v in strata.loc[eligible].groupby(['week','side','dist'])]
    recs=np.arange(len(rows));dates=dates.copy();dates['week']=period(dates.day)
    allowed=dates.groupby('week').size();allowed=set(allowed[allowed>=3].index)
    bywk={w:v.index.to_numpy() for w,v in rows.groupby(weeks) if w in allowed and v.close.notna().all()}
    # Missing reference days block a week. Using intersection of possible policies avoids null-specific denominators.
    bywk={w:ix for w,ix in bywk.items() if np.isfinite(arr[ix]).all()}
    for cadence in ('frozen','daily','weekly'):
        z=forecasts[(forecasts.cadence==cadence)&(forecasts.variant=='full')].set_index('id').reindex(rows.id)
        p=z[['pred_next','pred_trail']].fillna(-np.inf).to_numpy()
        original=np.where(p.max(axis=1)>0,p.argmax(axis=1)+1,0)
        shuff=np.random.default_rng(SEED); allstats=[]
        for iteration in range(400):
            act=original.copy()
            if iteration:
                for ix in strata_idx: act[ix]=shuff.permutation(act[ix])
            delta=arr[recs,act]
            wk=np.array([delta[ix].sum() for ix in bywk.values()]);allstats.append([wk.sum(),np.median(wk)])
        vals=np.asarray(allstats)
        for k,name in enumerate(('increment_sum','weekly_median_increment')):
            rand=vals[1:,k];records.append(dict(cadence=cadence,metric=name,observed=vals[0,k],
                null_median=np.median(rand),null_q025=np.quantile(rand,.025),null_q975=np.quantile(rand,.975),
                permutation_upper_tail=(1+(rand>=vals[0,k]-1e-8).sum())/len(vals),matched_weeks=len(bywk),
                matched_openings=sum(map(len,bywk.values())),eligible_n=int(eligible.sum()),
                hold_n=int(np.count_nonzero(original))))
    return records


def coverage(g,tag):
    changed=g.contact.ge(0)&g.gain.gt(0)&g.distance.notna();q=g[changed]
    s=dict(tag=tag,n=len(g),days=g.day.nunique(),contacts=int(g.contact.ge(0).sum()),eligible=len(q),
        no_next=int((g.contact.ge(0)&g.distance.isna()).sum()),no_gain=int((g.contact.ge(0)&g.gain.le(0)).sum()),
        target_hit=int(q.next_reason.eq(1).sum()),guard_hit=int(q.next_reason.eq(2).sum()),
        deadline=int(q.next_reason.eq(0).sum()),unknown=int(q.next.isna().sum()),
        median_clearance=q.distance.median(),median_guard=q.gap.median(),median_gain=q.gain.median(),
        median_next_seconds=((q.next_end-q.contact)/1e9)[q.next_end>=0].median(),
        adds=int(q.add_fill.ge(0).sum()),add_on_filled=(q.loc[q.add_fill.ge(0),'add']-q.loc[q.add_fill.ge(0),'reserve']).sum())
    for a in ('next','trail','half','shift','fixed','add','reserve'):
        d=(q[a]-q.close).dropna();s[a+'_mean_delta']=d.mean();s[a+'_positive_fraction']=(d>1e-8).mean()
    return s


def run():
    f=pd.read_parquet(OUT/'paths.parquet').query('cap==4').copy()
    forecasts=pd.read_parquet(OUT/'predictions.parquet').query('cap==4')
    dates=pd.read_csv(BASE.parent/'session_poi_profile/sessions.csv')
    train=pd.read_parquet(BASE/'predictions.parquet').query("model=='geometry' and split=='train'")
    records=[];null=[];groups=[]
    for quantile in [.25,.75]:
        chosen=f[f.prob>=train.prob.quantile(quantile)]
        dev=chosen[(chosen.split=='train')&chosen.contact.ge(0)&chosen.gain.gt(0)&chosen.distance.notna()].copy()
        dev['clear_over_gap']=dev.distance/dev.gap
        for split,g in chosen.groupby('split'):
            rows=matched(g);records.append(dict(quantile=quantile,split=split,**coverage(rows,'same_openings')))
            rows['clear_over_gap']=rows.distance/rows.gap
            if split!='train':
                for r in test_null(rows,forecasts[forecasts.split==split],dates[dates.split==split]):
                    null.append(dict(quantile=quantile,split=split,**r))
            eligible=rows[rows.contact.ge(0)&rows.gain.gt(0)&rows.distance.notna()].copy()
            for name in ('distance','clear_over_gap','gain','spread','eff30','remaining','kind','clock','target_days'):
                if name in ('kind','clock','target_days'):bins=eligible[name].astype(str)
                else:
                    thresh=np.unique(dev[name].dropna().quantile([.25,.5,.75]))
                    bins=pd.cut(eligible[name],bins=np.r_[-np.inf,thresh,np.inf],include_lowest=True)
                for token,z in eligible.groupby(bins,observed=True):
                    groups.append(dict(quantile=quantile,split=split,feature=name,group=str(token),**coverage(z,'stratum')))
    pd.DataFrame(records).to_csv(OUT/'contact_coverage.csv',index=False)
    pd.DataFrame(null).to_csv(OUT/'nulls.csv',index=False)
    pd.DataFrame(groups).to_csv(OUT/'strata.csv',index=False)
    w=pd.read_csv(OUT/'weeks.csv');ivs=[]
    for (cap,q,split),grp in w.groupby(['cap','quantile','split']):
        wide=grp[grp.days.ge(3)].pivot(index='week',columns='policy',values='cash')
        for arm in wide.columns:
            pair=wide[[arm,'close']].dropna() if arm!='close' else wide[['close']].dropna()
            diff=(pair[arm]-pair.close).to_numpy()
            lo,hi=conf(diff)
            ivs.append(dict(cap=cap,quantile=q,split=split,arm=arm,n=len(diff),median=np.median(diff),
                            lo2week=lo,hi2week=hi,total=diff.sum(),worst=diff.min(initial=0),best=diff.max(initial=0)))
    pd.DataFrame(ivs).to_csv(OUT/'paired_intervals.csv',index=False)


if __name__=='__main__':run()
