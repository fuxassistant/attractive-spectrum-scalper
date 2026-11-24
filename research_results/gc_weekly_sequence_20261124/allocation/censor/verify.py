"""Report cohort denominators, separate censored marks from cash, and lock core accounting identities."""
import json
import pandas as pd
import numpy as np
from admission import HERE


def main():
    a=pd.read_parquet(HERE/'admission_receipt.parquet')
    cases=pd.read_csv(HERE/'candidate_unknown_47.csv')
    orig=a[a.candidate_original_clock].copy()
    left=a[a.candidate_calendar_and_utc].copy()
    np.testing.assert_array_equal(np.sort(cases.origin_id),np.sort(orig.loc[orig.cash_100.isna(),'origin_id']))
    assert cases.terminal_cash.isna().all() and not cases.crosses_utc_midnight.any()
    assert not cases.exit_trigger_known_before_end.any() and cases.observed_entry.all()
    assert set(left.origin_id).issubset(set(orig.origin_id))
    assert (~orig.origin_id.isin(left.origin_id)).sum()==6
    assert ((cases.next_source=='same_capture')&cases.next_same_symbol).all()
    assert (cases[cases.reason.eq('invalid_next_quote')].next_epoch!=cases[cases.reason.eq('invalid_next_quote')].epoch).all()
    orig['signal_ny_hour']=pd.to_datetime(orig.signal_ns,unit='ns',utc=True).dt.tz_convert('America/New_York').dt.hour
    orig['month']=orig.date.str[:7];orig['unknown']=orig.cash_100.isna()
    for key in ['signal_ny_hour','month','date']:
        stats=orig.groupby(key,as_index=False).agg(accepted=('origin_id','size'),unknown=('unknown','sum'),known_cash=('cash_100','sum'))
        stats['unknown_fraction']=stats.unknown/stats.accepted
        stats.to_csv(HERE/('rate_by_'+key+'.csv'),index=False)
    pa=pd.read_csv(HERE/'accounts.csv')
    select=pd.read_csv(HERE/'selection_effects.csv')
    for gate,base,netnew in [('candidate',293.3,295.3),('global_activity',269.6,271.6),('original',82.5,84.5)]:
        tab=pa[pa.gate.eq(gate)].set_index('calendar')
        assert tab.at['original_clock','net']==base and tab.at['calendar_and_utc','net']==netnew
        v=select[select.gate.eq(gate)&select.calendar.eq('calendar_and_utc')].set_index('status')
        assert v.at['baseline_no_longer_on_account','unknown']==4 and v.at['released_new_entries','n']==0
        assert np.isclose(base-v.at['baseline_no_longer_on_account','net']+v.at['released_new_entries','net'],netnew)
    s=pd.read_csv(HERE/'gap10_cases.csv');k=s[s.limit_10_known]
    gaps=pd.read_csv(HERE/'gap10_evidence.csv')
    assert set(cases.loc[cases.reason.eq('quote_gap_over_5s'),'origin_id'])==set(s.origin_id)
    assert len(k)==31 and np.isclose(k.new_cash.sum(),20.1) and (gaps.duration_s.between(5.,10.)).all()
    assert (gaps.strictly_interior_bbo==0).all()
    assert np.allclose(k.new_cash, k.executed_side*(np.where(k.executed_side==1,k.exit_bid,k.exit_ask)-k.entry_paid))
    assert ((k.new_exit_ns-k.new_trigger_ns)==100_000_000).all()
    fully_evidence=k[k.all_gaps_have_internal_source_watermarks]
    strong=k[k.all_auxiliary_observations_at_most_5s_apart]
    summary=dict(primary_known_count=len(orig)-len(cases),primary_unknown_count=len(cases),primary_cash=float(orig.cash_100.sum()),
        real_fills_with_unknown_terminal=len(cases),positive_last_marks=int(cases.liquidation_mark.gt(0).sum()),
        last_marks_sum=float(cases.liquidation_mark.sum()),unobserved_per_trade_cash_to_erase_primary=-293.3/47,
        calendar_known_count=int(left.cash_100.count()),calendar_unknown_count=int(left.cash_100.isna().sum()),
        calendar_cash=round(left.cash_100.sum(),6),unobserved_per_trade_cash_to_erase_calendar=-295.3/43,
        first_last_utc_dates=[cases.utc_date.min(),cases.utc_date.max()],physical_source_unchanged=True,
        original_47_calendar_unknown_sources=cases.reason.value_counts().to_dict(),
        ten_second_completion=json.loads((HERE/'gap10_verification.json').read_text()),all_observed_endpoint_money_reconciled=True,
        extra_cash_with_activity_in_each_gap=round(fully_evidence.new_cash.sum(),5),n_with_activity_in_each_gap=len(fully_evidence),
        conditional_cash_with_auxiliary_evidence_at_most_5s_apart=round(strong.new_cash.sum(),5),
        strict_primary_pnl_unchanged=True)
    (HERE/'verification.json').write_text(json.dumps(summary,indent=2))
    print('Checked sources, terminal masks, calendar accounting and 10s sensitivity.')


if __name__=='__main__':main()
