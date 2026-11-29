"""Reconcile all proposed routes, fills, queue proofs and capacity windows against their parent."""
import hashlib
import json
import numpy as np
import pandas as pd
from .passive import DEST,DAYS,ARCH,signals
from .paths import LAT
from .passive_scores import ledger_stats


def run():
    manifest=json.loads((DEST/'protocol.json').read_text());base=signals();tables=[];hashes={}
    for day in manifest['all_dates']:
        path=DAYS/(day+'.parquet');hashes[day]=hashlib.sha256(path.read_bytes()).hexdigest();tables.append(pd.read_parquet(path))
    f=pd.concat(tables,ignore_index=True);assert set(f.day)==set(base.day)
    assert len(f)==6*len(base) and not f.duplicated(['id','depth','ttl']).any()
    one=f.drop_duplicates('id').merge(base[['id','pnl','end']],on='id',suffixes=('_test','_original'),validate='one_to_one')
    assert np.allclose(one.market,one.pnl_original,equal_nan=True) and one.market_end.eq(one.end_original).all()
    entered=f.status.eq('filled');empty=f.status.isin(['cancelled','post_reject']);unknown=f.status.eq('unresolved')
    assert f[entered].fill.gt(f[entered].arrival).all() and f[entered].fill.le(f[entered].cancel_effective).all()
    assert f[empty].pnl.eq(0.).all() and f[empty].fill.eq(-1).all() and f[unknown].pnl.isna().all()
    assert f[entered].queue_status.eq(1).all() and f[entered].proof.isin(['worse','behind','refill','through']).all()
    assert (f.loc[entered&f.pnl.notna(),'end']>=f.loc[entered&f.pnl.notna(),'fill']+LAT).all()
    assert not (f[entered].exit_status.eq(3)&f[entered].first_contact.gt(f[entered].fill)).any()
    orig=json.loads((ARCH/'manifest.json').read_text());expected=set(x['key'] for x in manifest['sources']);history=[r for r in orig['captures'] if r['key'] in expected]
    assert all((r['entry']['reset_flags']&32) for r in history)
    ledger=pd.read_parquet(DEST/'full/orders.parquet');n=0
    for (_,_,_,_,day),g in ledger.groupby(['quantile','depth','ttl','split','day']):
        n+=len(g);end=-1
        for r in g.sort_values(['signal','id']).itertuples():
            assert r.signal>=end;end=r.end if np.isfinite(r.pnl) else np.iinfo(np.int64).max
    conflicts=[]
    from .paths import BASE
    thresh=pd.read_parquet(BASE/'predictions.parquet').query("model=='geometry' and split=='train'").prob.quantile(.25)
    g=f[(f.depth==0)&(f.ttl==15)&f.prob.ge(thresh)].copy()
    for split,q in g.groupby('split'):
        days=sorted(f.loc[f.split.eq(split),'day'].unique());a=q.copy();flag=a.violations.gt(0);a.loc[flag,'pnl']=np.nan;a.loc[flag,'end']=-1
        s,_,_,_=ledger_stats(a,days);conflicts.append(dict(split=split,flagged_proposals=int(flag.sum()),flagged_filled=int((flag&q.status.eq('filled')).sum()),
                                               eligible_weeks=s['eligible_weeks'],known_weeks=s['weeks'],median_after_quarantine=s['median_week']))
    pd.DataFrame(conflicts).to_csv(DEST/'fifo_conflict_sensitivity.csv',index=False)
    v=dict(days=len(tables),signals=len(base),rows=len(f),historical_snapshots=len(history),all_historical_snapshot_start=True,
        declared_placements_and_cancel_races_checked=int(entered.sum()),filled_with_unknown_exit=int((entered&f.pnl.isna()).sum()),
        uncertain_order=int(unknown.sum()),expired_or_rejected=int(empty.sum()),queue_conflict_events=int(f.violations.sum()),
        rows_with_queue_conflict=int(f.violations.gt(0).sum()),capacity_windows_checked=n,original_market_orders_equal=True,
        atomic_outputs={d:hashes[d] for d in sorted(hashes)})
    (DEST/'full_verification.json').write_text(json.dumps(v,indent=2))


if __name__=='__main__':run()
