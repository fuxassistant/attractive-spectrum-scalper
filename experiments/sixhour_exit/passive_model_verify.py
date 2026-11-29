"""Check missingness, staged label maturity and ledger replay for learned routing choices."""
import json
import numpy as np
import pandas as pd
from .passive import DEST,DAYS
from .passive_scores import ledger_stats


def run():
    root=DEST/'learning';f=pd.read_parquet(root/'forecasts.parquet');key=['id','method','variant','cadence'];assert not f.duplicated(key).any()
    assert f.cutoff.le(f.signal).all()
    for col in [x for x in f if x.startswith('latest_')]:assert f[col].lt(f.cutoff).all(),col
    assert f.fill_probability.between(0.,1.).all() and f.method_prior.between(0.,1.).all()
    np.testing.assert_allclose(f.decomposed,f.fill_probability*f.gain_if_filled-(1-f.fill_probability)*f.missed_if_unfilled,atol=1e-10)
    assert np.isfinite(f[['direct','decomposed','market_value']]).all().all()
    comparison=root/'sept_frozen_corrected_after_audit.parquet'
    if not comparison.exists():comparison=root/'sept_frozen_before_full.parquet'
    frozen=pd.read_parquet(comparison).set_index(key)
    live=f[f.split.eq('sept')&f.cadence.eq('frozen')].set_index(key).reindex(frozen.index)
    cols=['fill_probability','gain_if_filled','missed_if_unfilled','direct','decomposed','market_value']
    diff=np.abs(live[cols].to_numpy()-frozen[cols].to_numpy());assert np.isfinite(diff).all() and diff.max()<1e-5
    meta=json.loads((DEST/'protocol.json').read_text());old=pd.concat([pd.read_parquet(DAYS/(d+'.parquet'),columns=['id','day','signal','depth','ttl','pnl','end','status','market','market_end']) for d in meta['all_dates']],ignore_index=True)
    old['method']=old.depth.astype(str)+'_'+old.ttl.astype(str);master=old.drop_duplicates('id').copy().assign(method='market',pnl=lambda x:x.market,end=lambda x:x.market_end,status='filled');old=pd.concat([old,master],ignore_index=True)
    learned=pd.read_parquet(root/'orders.parquet');s=pd.read_csv(root/'accounts.csv');tag=['quantile','variant','cadence','split','target','gate','allow_wait']
    assert not learned.duplicated(tag+['id']).any()
    book=learned.merge(old[['id','method','status','pnl','end','signal']],on=['id','method'],validate='many_to_one',suffixes=('','_native'))
    assert book.status.eq(book.status_native).all() and np.allclose(book.pnl,book.pnl_native,equal_nan=True)
    count=0
    for (_,_,_,_,_,_,_,day),g in book.groupby(tag+['day']):
        end=-1
        for r in g.sort_values(['signal','id']).itertuples():
            assert r.signal>=end;end=r.end if np.isfinite(r.pnl) else np.iinfo(np.int64).max;count+=1
    n=s.merge(learned.groupby(tag).size().rename('reconstructed_orders').reset_index(),on=tag,how='left');assert n.orders.eq(n.reconstructed_orders.fillna(0)).all()
    out=dict(forecasts=len(f),unique_signal_method_forecasts=True,all_staged_maturities_before_update=True,
        decision_visible_schema=True,method_probability_and_cash_identity=True,independent_sept_frozen_rows=len(frozen),independent_sept_frozen_max_error=float(diff.max()),
        isolated_frozen_source=comparison.name,ledger_orders=count,policies=len(s),all_ledger_native_outcomes_and_capacity_match=True)
    (root/'verification.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':run()
