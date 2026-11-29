"""Compare protection policies on identical GC positions, days, and calendar weeks."""
import argparse
import json
import numpy as np
import pandas as pd
from .gru_management import ROOT, ARMS, LAT
from .diagnostics import conf


def sum_complete(x):return x.sum() if x.notna().all() else np.nan


def adaptive(daily):
    pool=['fixed','vol','poi_be','poi_trail'];out=[];daytime=pd.to_datetime(daily.index)
    for cadence in ('daily','weekly'):
        choices={}
        for day,dt in zip(daily.index,daytime):
            cutoff=dt if cadence=='daily' else dt-pd.Timedelta(days=dt.weekday())
            if cutoff not in choices:
                possible=daily[daytime<cutoff].tail(60);hist=possible[['parent',*pool]].dropna();choice='parent'
                d=hist[pool].sub(hist.parent,axis=0);weeks=pd.to_datetime(hist.index).to_period('W-SUN');counts=d.groupby(weeks).size()
                w=d.groupby(weeks).sum().loc[counts.ge(3)];qual=w.median().where(w.median().gt(1e-8)&d.sum().gt(1e-8)).dropna()
                if len(hist)>=25 and len(w)>=5 and len(qual):choice=qual.idxmax()
                choices[cutoff]=(choice,len(hist),len(w),hist.index[-1] if len(hist) else '')
            choice,n,nw,latest=choices[cutoff];assert not latest or pd.Timestamp(latest)<cutoff
            out.append(dict(day=day,cadence=cadence,arm=choice,n_train=n,n_weeks=nw,cutoff=str(cutoff.date()),latest=latest,
                            pnl=daily.loc[day,choice]))
    return pd.DataFrame(out)


def weekly(df):
    weeks=pd.to_datetime(df.index).to_period('W-SUN');w=df.groupby(weeks).agg(sum_complete)
    return w[df.groupby(weeks).size().ge(3)]


def scores(late=False):
    f=pd.read_parquet(ROOT/('late_paths.parquet' if late else 'paths.parquet'));cal=pd.read_csv(ROOT/'calendar.csv').set_index('day')
    if late:cal=cal[cal.index>='2026-06-01']
    d=f.groupby('day')[list(ARMS)].agg(sum_complete).reindex(cal.index)
    no_trade=~d.index.isin(f.day.unique());d.loc[no_trade]=0.;d['parent']=d.parent.where(cal.parent_known)
    assert np.allclose(d.parent[cal.parent_known],cal.native_parent[cal.parent_known],atol=1e-6)
    # The shadow player itself must be fully observed for all subsequent openings to be identified.
    optimistic=d.copy();d=d.where(cal.parent_known,np.nan)
    adapt=adaptive(d)
    for cadence in ('daily','weekly'):
        x=adapt[adapt.cadence==cadence].set_index('day');d['adapt_'+cadence]=x.pnl
    direct=list(ARMS);all_arms=list(d);stats=[];effects=[];chunk=[];miss=[]
    for period,start,stop in [('all','0000','9999'),('early','0000','2026-03-31'),('apr_may','2026-04-01','2026-05-31'),
                              ('late','2026-06-01','9999'),('jun_sep1','2026-06-01','2026-09-01'),('sep_after','2026-09-02','9999')]:
        ds=d[(d.index>=start)&(d.index<=stop)];opened=f[f.day.between(start,stop)]
        if not len(ds):continue
        w=weekly(ds);wk=w.copy();wk['period']=period;chunk.append(wk.reset_index(names='week'))
        common=w.dropna();di=ds.dropna()
        for arm in all_arms:
            v=w[arm].dropna();pair=w[['parent',arm]].dropna();delta=pair.iloc[:,1]-pair.iloc[:,0];lo,hi=conf(delta)
            cd=common[arm]-common.parent
            stats.append(dict(period=period,arm=arm,dates=len(ds),known_dates=ds[arm].count(),eligible_weeks=len(w),known_weeks=len(v),
                    known_sum=ds[arm].sum(),median_week=v.median(),positive_weeks=(v>1e-8).sum(),positive_days=(ds[arm]>1e-8).sum(),
                    negative_days=(ds[arm]<-1e-8).sum(),flat_days=(ds[arm].abs()<=1e-8).sum(),worst_day=ds[arm].min(),
                    without_best3_dates=ds[arm].sum()-ds[arm].nlargest(3).sum(),paired_weeks=len(delta),paired_median=delta.median(),
                    paired_sum=delta.sum(),paired_lo=lo,paired_hi=hi,common_weeks=len(common),common_med=common[arm].median(),
                    common_increment_median=cd.median(),common_days=len(di),common_cash=di[arm].sum(),common_parent_cash=di.parent.sum()))
            if arm not in direct:continue
            endpoints=opened[opened.parent.notna()];z=endpoints[endpoints[arm].notna()];activated=z[arm+'_active'].ge(0);early=z[arm+'_reason'].eq(1);e=z[early]
            diff=e[arm]-e.parent
            effects.append(dict(period=period,arm=arm,opens=len(opened),pairs=len(z),known_parent=len(endpoints),activated=activated.sum(),
                    early=len(e),earlier_saved=int(diff.gt(1e-8).sum()),earlier_cost=int(diff.lt(-1e-8).sum()),
                    saved=diff[diff>0].sum(),lost=diff[diff<0].sum(),delta=diff.sum(),parent_at_early=e.parent.sum(),
                    early_cash=e[arm].sum(),gross_saved_losses=(diff.where(e.parent.lt(0)&diff.gt(0),0)).sum(),
                    profitable_parent=int(e.parent.gt(1e-8).sum()),negative_early=int(e[arm].lt(-1e-8).sum()),
                    gap_or_end_unknown=opened[arm].isna().sum(),median_after_trigger_to_parent_s=((e.parent_exit-e[arm+'_end'])/1e9).median()))
            alternatives=optimistic.loc[ds.index,arm];parentbad=~cal.loc[ds.index].parent_known
            miss.append(dict(period=period,arm=arm,unknown_parent=int(parentbad.sum()),unknown_own=int(ds[arm].isna().sum()),
                parent_unknown_rescued_by_early=int((parentbad&alternatives.notna()).sum()),cash_at_rescued_dates=alternatives[parentbad].sum()))
    prefix='late_' if late else '';pd.DataFrame(stats).to_csv(ROOT/(prefix+'scores.csv'),index=False);pd.DataFrame(effects).to_csv(ROOT/(prefix+'effects.csv'),index=False)
    pd.DataFrame(miss).to_csv(ROOT/(prefix+'unknown.csv'),index=False);pd.concat(chunk).to_csv(ROOT/(prefix+'weeks.csv'),index=False)
    adapt.to_csv(ROOT/(prefix+'adaptive.csv'),index=False);d.to_csv(ROOT/(prefix+'daily.csv'))
    (ROOT/(prefix+'verification.json')).write_text(json.dumps(dict(dates=len(cal),opens=len(f),parent_known_dates=int(cal.parent_known.sum()),
        native_cash_all_parent_known_days_matches=True,non_overlapping_openings=bool(all((g.entry.iloc[1:].to_numpy()>g.parent_exit.iloc[:-1].to_numpy()).all() for _,g in f.groupby('day'))),
        source_before_or_at_entry=bool((f.published<=f.entry).all()&(f.shift_pub<=f.entry).all()),
        unknown_parent_days=cal.index[~cal.parent_known].tolist(),parent_first_clock_cash=10000),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--late',action='store_true');scores(parser.parse_args().late)
