"""Separate directional risk, sign accuracy, and achieved incremental cash at a stop event."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from .gru_stop_state import ROOT,BASE
from .gru_management_scores import sum_complete,weekly
from .gru_management_detail import drawdown
from .diagnostics import conf


def parts(x,col):
    d=x[col]
    return [('all',np.ones(len(x),bool)),('early',d<'2026-04-01'),('apr_may',d.between('2026-04-01','2026-05-31')),
            ('apr_on',d>='2026-04-01'),('late',d>='2026-06-01'),('jun_sep1',d.between('2026-06-01','2026-09-01')),('sep_after',d>'2026-09-01')]


def auc(y,v):return roc_auc_score(y,v) if y.nunique()>1 else np.nan


def run():
    g=pd.read_parquet(ROOT/'states.parquet').set_index('entry').sort_index();f=pd.read_parquet(BASE/'paths.parquet').set_index('entry').sort_index();p=pd.read_parquet(ROOT/'forecasts.parquet')
    cal=pd.read_csv(BASE/'calendar.csv').set_index('day');qual=g.close.notna()&g.hold.notna()
    options={'hold_on_signal':pd.Series(False,index=g.index),'close_on_signal':pd.Series(True,index=g.index)};metrics=[];conditions=[];perms=[]
    for (view,cadence),z in p.groupby(['view','cadence']):
        pr=z.set_index('entry').sort_index();j=g.join(pr[['p_close','ev','clipped_ev','p_risk','n_train']],how='inner');j['adv']=j.close-j.hold
        j['win']=j.adv>1e-8;j['risk']=j.future_first_g.eq(-1)
        for target,threshold in [('p_close',.5),('ev',0.),('clipped_ev',0.),('p_risk',.5)]:
            arm=view+'_'+cadence+'_'+target;options[arm]=pr[target].gt(threshold+1e-8).reindex(g.index,fill_value=False)
            for period,mask in parts(j,'day'):
                k=j[mask&j.adv.notna()];risk=k[k.future_first_g.ne(-2)]
                if k.empty:continue
                val=k[target];take=val.gt(threshold+1e-8);delta=k.adv
                metrics.append(dict(period=period,arm=arm,n=len(k),support80=k.n_train.ge(80).sum(),fraction_closed=take.mean(),
                    close_better=k.win.mean(),auc_win=auc(k.win,val),auc_future_risk=auc(risk.risk,risk[target]) if len(risk) else np.nan,
                    price_rank=val.corr(delta,method='spearman'),usd_at_signal=delta[take].sum(),close_wins=int((take&k.win).sum()),close_losses=int((take&~k.win).sum()),
                    brier_cash=np.mean((val-k.win.astype(float))**2) if target=='p_close' else np.nan,
                    brier_risk=np.mean((risk[target]-risk.risk.astype(float))**2) if len(risk) and target=='p_risk' else np.nan))
    actions=pd.DataFrame(options);cash=pd.DataFrame({'parent':f.parent},index=f.index)
    for arm in actions:
        original=f.vol.copy();original.loc[g.index]=g.close.where(actions[arm],g.hold);cash[arm]=original
    cash['day']=f.day
    d=cash.groupby('day').agg(sum_complete).reindex(cal.index);d.loc[~d.index.isin(f.day)]=0.;d=d.where(cal.parent_known,np.nan);d.to_csv(ROOT/'daily.csv');assert np.allclose(d.parent[cal.parent_known],cal.native_parent[cal.parent_known],atol=1e-6)
    stats=[];weeks=[]
    for label,mask in parts(cal.reset_index(),'day'):
        ds=d.loc[np.asarray(mask)];w=weekly(ds);common=w.dropna();known=ds.dropna();window=g.day.isin(ds.index);common_trades=g.day.isin(known.index)
        wk=w.copy();wk['period']=label;weeks.append(wk.reset_index(names='week'));shared=g[window&qual].copy();adv=shared.close-shared.hold
        if shared.empty:continue
        idx=np.arange(len(shared),dtype=int);rng=np.random.default_rng(391129);sh=shared.reset_index();strata=pd.DataFrame(dict(week=pd.to_datetime(sh.day).dt.to_period('W-SUN').astype(str),side=sh.side,phase=sh.phase))
        bins=[v.index.to_numpy() for _,v in strata.groupby(list(strata))];permutation=np.tile(idx,(399,1))
        for block in bins:
            if len(block)>1:permutation[:,block]=block[np.argsort(rng.random((399,len(block))),axis=1)]
        matched=permutation.shape[1];matrix=adv.to_numpy()
        for arm in d:
            diff=(w[arm]-w.hold_on_signal).dropna();lo,hi=conf(diff);common_diff=common[arm]-common.hold_on_signal
            a=actions[arm] if arm in actions else None;count=int(a[window].sum()) if a is not None else 0
            stats.append(dict(period=label,arm=arm,calendar_days=len(ds),own_days=ds[arm].count(),calendar_weeks=len(w),own_weeks=w[arm].count(),
                    own_sum=ds[arm].sum(),own_med=w[arm].median(),common_days=len(known),common_cash=known[arm].sum(),common_weeks=len(common),
                    common_med=common[arm].median(),common_positive_weeks=(common[arm]>1e-8).sum(),positive_days=(known[arm]>1e-8).sum(),
                    common_med_diff=common_diff.median(),common_day_add=(known[arm]-known.hold_on_signal).sum(),paired_med=diff.median(),lo=lo,hi=hi,
                    common_day_dd=drawdown(known[arm].to_numpy()),without_best3=known[arm].sum()-known[arm].nlargest(3).sum(),
                    signal_count=int(window.sum()),closes=count,closes_common=int(a[common_trades].sum()) if a is not None else 0))
            if arm not in actions:continue
            ac=a.loc[shared.index].to_numpy();observed=matrix[ac].sum();null=(ac[permutation]*matrix[None,:]).sum(axis=1)
            perms.append(dict(period=label,arm=arm,matched=matched,closes=int(ac.sum()),observed=observed,null_median=np.median(null),
                    null_lo=np.quantile(null,.025),null_hi=np.quantile(null,.975),upper=(1+(null>=observed-1e-8).sum())/(1+len(null)),
                    mixed_strata=sum(0<ac[block].sum()<len(block) for block in bins)))
        for name,selection in [('known_poi',shared.poi_known.eq(1)),('no_poi',shared.poi_known.eq(0)),('no_spaced_retest',shared.spaced_retests.eq(0)),
                ('one_retest',shared.spaced_retests.eq(1)),('repeated',shared.spaced_retests.ge(2)),('close_to_zone',shared.zone_dist_g.abs().le(1)),
                ('far_from_zone',shared.zone_dist_g.abs().gt(1)),('spread_above_median_tick',shared.log_spread.gt(np.log(.4)))]:
            h=shared[selection];obs=h[h.future_first_g.ne(-2)];ea=h.close-h.hold
            conditions.append(dict(period=label,condition=name,n=len(h),risk_known=len(obs),risk_first=(obs.future_first_g==-1).mean(),favorable_first=(obs.future_first_g==1).mean(),
                     close_better=(ea>1e-8).mean(),mean_close_add=ea.mean(),sum_close_add=ea.sum(),median_age_s=np.expm1(h.age).median(),median_cash=ea.median()))
    pd.DataFrame(stats).to_csv(ROOT/'accounts.csv',index=False);pd.concat(weeks).to_csv(ROOT/'weeks.csv',index=False);pd.DataFrame(perms).to_csv(ROOT/'matched_null.csv',index=False)
    pd.DataFrame(conditions).to_csv(ROOT/'character.csv',index=False);pd.DataFrame(metrics).to_csv(ROOT/'predictability.csv',index=False);actions.to_parquet(ROOT/'choices.parquet')
    (ROOT/'verification.json').write_text(json.dumps(dict(all_trades=len(f),observable_stop_commands=len(g),paired_commands=int(qual.sum()),
           only_past_targets=bool((p.latest<p.cutoff).all()),forecast_count=len(p),economic_choices=len(actions.columns),
           always_close_equals_mechanical=bool(np.allclose(cash.close_on_signal,f.vol,equal_nan=True))),indent=2))


if __name__=='__main__':run()
