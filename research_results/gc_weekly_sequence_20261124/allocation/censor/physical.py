"""Per-position diagnostic final marks and physical evidence for a termination of quote coverage."""
from pathlib import Path
import sys
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from admission import HERE,RUN,NS,session_hours
sys.path.insert(0,str(RUN.parent/'gc_renko100_20261123/data'))
import build as raw

Q=['available_ns','source_ordinal','epoch','valid','bid_nano','ask_nano']


def next_at(file,after):
    pf=pq.ParquetFile(file)
    c=pf.schema.names.index('available_ns')
    for j in range(pf.num_row_groups):
        st=pf.metadata.row_group(j).column(c).statistics
        if st is not None and st.has_min_max and st.max<=after:continue
        chunk=pf.read_row_group(j,columns=Q,use_threads=False).to_pandas()
        tail=chunk[chunk.available_ns>after]
        if not tail.empty:
            at=int(tail.available_ns.iat[0])
            # A tie can cross row group boundaries. The physical BBO is the LAST row at timestamp.
            return pq.read_table(file,columns=Q,filters=[('available_ns','==',at)],use_threads=False).to_pandas().iloc[-1]
    return None


def stamp(t,zone):
    return pd.Timestamp(int(t),tz='UTC').tz_convert(zone).isoformat() if t>=0 else ''


def get(job):
    r,selector,cat=job
    stop=int(r.support_end_ns);sig=int(r.signal_ns);entry=int(r.entry_100);deadline=sig+900_200_000_000
    cutoff=min(int(session_hours.session_bounds_ns(r.date)[1]),(sig//(86400*NS)+1)*86400*NS)
    assert sig<cutoff and sig<=stop<deadline
    file=Path(selector['market'])/'quotes.parquet'
    df=pq.read_table(file,columns=Q,filters=[('available_ns','>=',sig),('available_ns','<=',stop)],use_threads=False).to_pandas()
    df=df.drop_duplicates('available_ns',keep='last').reset_index(drop=True)
    t=df.available_ns.to_numpy()
    assert t[0]==sig and t[-1]==stop and df.epoch.eq(r.epoch).all() and df.valid.all()
    assert (df.ask_nano>df.bid_nano).all() and (df.bid_nano>0).all() and (np.diff(t)<=5*NS).all()
    top=df.iloc[-1];side=int(r.signed_side);filled=entry<=stop
    last_liq=(top.bid_nano if side==1 else top.ask_nano)/NS
    value=np.nan
    if filled:
        index=t.searchsorted(entry,'right')-1
        inside=df.iloc[index];paid=(inside.ask_nano if side==1 else inside.bid_nano)/NS
        np.testing.assert_allclose(paid,r.px_in_100,atol=1e-9)
        value=round(side*(last_liq-paid),6)
    else:assert not np.isfinite(r.px_in_100)
    after=next_at(file,stop);next_from='same_capture';same_symbol=True
    if after is None:
        day=(pd.Timestamp(r.utc_date)+pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        next_from='no_adjacent_admitted_capture'
        if day in cat:
            rec=cat[day][0];same_symbol=rec['entry']['selection']['symbol']==r.symbol
            next_from='adjacent_capture';after=next_at(Path(rec['market'])/'quotes.parquet',stop)
    nxt=int(after.available_ns) if after is not None else -1
    gap=(nxt-stop)/NS if nxt>=0 else np.nan
    valid=bool(after.valid and after.bid_nano>0 and after.ask_nano>after.bid_nano) if after is not None else False
    epoch_change=bool(after.epoch!=r.epoch) if after is not None else False
    midnight=(sig//(86400*NS)+1)*86400*NS
    end=int(session_hours.session_bounds_ns(r.date)[1])
    # Calendar has precedence only if it is actually the *first* boundary since the last tick.
    # If the final quote is earlier by a full stale interval the quote gap was already binding.
    span_end=nxt if nxt>=0 else int(selector['entry']['end_ns'])+1
    clock_end=(stop<end<=span_end) and end-stop<=5*NS
    utc_end=(stop<midnight<=span_end or (next_from!='same_capture' and r.until_file_s<=900.2))
    utc_end=bool(utc_end and midnight-stop<=5*NS)
    if clock_end:reason='scheduled_session_end'
    elif utc_end:reason='utc_partition'
    elif after is None:reason='no_next_admitted_quote'
    elif not valid:reason='invalid_next_quote'
    elif epoch_change:reason='epoch_change'
    elif gap>5.:reason='quote_gap_over_5s'
    else:raise RuntimeError(('unexplained same supported BBO',r.origin_id,stop,nxt,cutoff))
    next_day_ok=bool(utc_end and next_from=='adjacent_capture' and same_symbol and valid and not epoch_change and gap<=5.)
    # Each case is verified against the last source quote. The first quote after the boundary
    # is recorded as evidence for its cause only; it never contributes any money.
    return dict(origin_id=r.origin_id,trade_day=r.date,utc_date=r.utc_date,symbol=r.symbol,side='LONG' if side==1 else 'SHORT',
                gate_candidate=bool(r.candidate_original_clock),gate_calendar=bool(r.candidate_calendar_and_utc),
                gate_original=bool(r.original_original_clock),gate_global=bool(r.global_activity_original_clock),
                observed_entry=filled,entry_ny=stamp(entry,'America/New_York'),signal_london=stamp(sig,'Europe/London'),
                signal_ns=sig,signal_ny=stamp(sig,'America/New_York'),origin_ny_hour=pd.Timestamp(sig,tz='UTC').tz_convert('America/New_York').hour,
                observed_entry_px=r.px_in_100,last_utc=stamp(stop,'UTC'),last_ny=stamp(stop,'America/New_York'),last_ns=stop,
                last_source_ordinal=int(top.source_ordinal),epoch=int(r.epoch),last_bid=top.bid_nano/NS,last_ask=top.ask_nano/NS,
                last_executable_side_quote=last_liq,liquidation_mark=value,
                observed_position_s=(stop-entry)/NS if filled else np.nan,
                max_remaining_until_timer_s=(deadline-stop)/NS,exit_trigger_known_before_end=bool(0<=r.flip_ns<=stop),
                reason=reason,next_source=next_from,next_ns=nxt,next_same_symbol=same_symbol,
                next_epoch=int(after.epoch) if after is not None else -1,next_valid=valid,
                next_raw_valid=bool(after.valid) if after is not None else False,
                next_raw_bid=after.bid_nano/NS if after is not None else np.nan,
                next_raw_ask=after.ask_nano/NS if after is not None else np.nan,
                next_gap_s=gap,session_end_ny=stamp(end,'America/New_York'),until_file_s=r.until_file_s,
                crosses_utc_midnight=bool(deadline>=midnight),adjacent_can_bridge=next_day_ok,terminal_cash=None)


def main():
    policy=pd.read_parquet(HERE/'admission_receipt.parquet')
    tape=pd.read_parquet(RUN/'evaluation/release_latency_offers.parquet',columns=['origin_id','epoch','flip_ns'])
    d=policy.merge(tape,on='origin_id',validate='one_to_one')
    d=d[d.cash_100.isna()].copy()
    catalog=raw.replay.source_catalog()
    jobs=[(s,catalog[s.utc_date][0],catalog) for s in d.itertuples()]
    with ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(get,jobs))
    frame=pd.DataFrame(rows).sort_values('signal_ns')
    frame.to_csv(HERE/'all_unknown_offers.csv',index=False)
    cases=frame[frame.gate_candidate].copy()
    cases.to_csv(HERE/'candidate_unknown_47.csv',index=False)
    assert len(cases)==47 and cases.gate_calendar.sum()==43
    assert cases.terminal_cash.isna().all()
    for group,cols in [('dates',['trade_day']),('months',['month']),('hours',['origin_ny_hour']),('causes',['reason'])]:
        cases['month']=cases.trade_day.str[:7]
        stats=cases.groupby(cols,as_index=False).agg(positions=('origin_id','size'),observed_entry=('observed_entry','sum'),
               last_marks=('liquidation_mark','sum'),median_mark=('liquidation_mark','median'),observed_seconds=('observed_position_s','median'),
               remaining_seconds=('max_remaining_until_timer_s','median'),residual_unknown=('gate_calendar','sum'))
        stats.to_csv(HERE/f'candidate_{group}.csv',index=False)
    summary=[]
    for name,g in [('all_47',cases),('calendar_removes',cases[~cases.gate_calendar]),('residual_43',cases[cases.gate_calendar])]:
        marks=g.liquidation_mark.dropna()
        summary.append(dict(group=name,n=len(g),distinct_dates=g.trade_day.nunique(),filled=int(g.observed_entry.sum()),
             last_mark_sum=round(marks.sum(),5),last_mark_median=round(marks.median(),5),last_mark_min=marks.min(),
             last_mark_max=marks.max(),mark_pos=int((marks>0).sum()),mark_neg=int((marks<0).sum()),
             mark_flat=int((marks==0).sum()),max_remaining_s_median=g.max_remaining_until_timer_s.median(),
             max_remaining_s_min=g.max_remaining_until_timer_s.min(),max_remaining_s_max=g.max_remaining_until_timer_s.max(),
             observed_s_median=g.observed_position_s.median(),physical_gap_median=g.next_gap_s.median(),
             physically_crossable_utc=int(g.adjacent_can_bridge.sum()),timer_crosses_midnight=int(g.crosses_utc_midnight.sum()),
             observed_exit_decision=int(g.exit_trigger_known_before_end.sum()),unknown_terminal=len(g)))
    pd.DataFrame(summary).to_csv(HERE/'mark_summary.csv',index=False)
    print(pd.DataFrame(summary).to_string(index=False));print(cases.reason.value_counts().to_string())


if __name__=='__main__':main()
