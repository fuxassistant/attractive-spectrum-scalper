"""Bounded diagnostic of the 32 originally accepted same-epoch 5–10 s gaps; no new entries."""
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from admission import HERE,RUN,NS,session_hours
from physical import raw,Q
from spectrum.features.renko import _crossings


def packets(t,mid,zero,step):
    align=np.flatnonzero((mid-zero)%step==0)
    if not len(align):raise ValueError("Original Renko anchor missing")
    start=align[0]
    observed=np.r_[True,np.diff(mid[start:])!=0];t0=t[start:][observed]
    br=np.asarray(_crossings(mid[start:][observed],step,2))[:-1]
    return t0[br[:,0]],br


def stamps(source,left,right):
    filters=[('available_ns','>',int(left)),('available_ns','<',int(right))]
    secs=pq.read_table(source,columns=['available_ns','t_ns','epoch','valid','book_valid','c_event_count'],filters=filters,use_threads=False).to_pandas()
    return secs


def replay(job):
    r,catalog,zero=job;date=r.utc_date
    cap,tr=catalog[date];mp=Path(cap['market']);assert cap['entry']['selection']['symbol']==r.symbol==tr['symbol'] and cap['key']==tr['capture']
    manifest=json.loads((mp/'manifest.json').read_text())
    matched_manifest=manifest['status']=='COMPLETE' and manifest['records']==cap['entry']['records'] and manifest['source_partition_sha256']==cap['entry']['sha256']
    assert matched_manifest
    sig,orig_stop=int(r.signal_ns),int(r.support_end_ns)
    entry=int(r.entry_100);lag=100_000_000;deadline=entry+900*NS;exit_max=deadline+lag
    cutoff=min(session_hours.session_bounds_ns(r.date)[1],(sig//(86400*NS)+1)*86400*NS)
    assert exit_max<cutoff
    # The old pre-gap state starts in precisely the archived 5-second segment.
    # Never restart at the first quote following silence.
    full=pq.read_table(mp/'quotes.parquet',columns=Q,filters=[('available_ns','>=',int(r.segment_start)),
        ('available_ns','<',int(min(exit_max+11*NS,cutoff)))],use_threads=False).to_pandas()
    raw_valid=full.valid & full.bid_nano.gt(0) & full.ask_nano.gt(full.bid_nano) & full.epoch.eq(r.epoch)
    invalid=full.loc[full.available_ns.gt(orig_stop)&~raw_valid]
    barrier=int(invalid.available_ns.iat[0]) if len(invalid) else 2**63-1
    # Prefix collapse reproduces the original setup; for the extension an invalid snapshot
    # is binding even if a later raw event has exactly the same timestamp.
    frame=full[full.available_ns<barrier].drop_duplicates('available_ns',keep='last')
    assert (frame.valid&frame.bid_nano.gt(0)&frame.ask_nano.gt(frame.bid_nano)&frame.epoch.eq(r.epoch)).all()
    all_t=frame.available_ns.to_numpy()
    delta=np.diff(all_t)
    assert np.all(delta[all_t[1:]<=orig_stop]<=5*NS)
    hard=np.flatnonzero(delta>10*NS);bound=hard[0]+1 if len(hard) else len(frame)
    if len(hard):halt='gap_above_10s'
    elif barrier<2**63-1:halt='invalid_snapshot_or_epoch_change'
    else:halt='file_or_calendar_end'
    frame=frame.iloc[:bound];t=frame.available_ns.to_numpy();b=frame.bid_nano.to_numpy();a=frame.ask_nano.to_numpy();ordn=frame.source_ordinal.to_numpy()
    assert t[0]==r.segment_start and t[-1]>orig_stop
    j=t.searchsorted(orig_stop);assert t[j]==orig_stop and 5*NS<t[j+1]-t[j]<=10*NS
    mid=(b+a)//2;step=int(r.scale*NS)
    bt,br=packets(t,mid,zero,step)
    before=np.flatnonzero(bt<=sig)
    i=before[-1];dr=br[:,3]
    assert bt[i]==sig and dr[i]==r.side
    opposites=np.flatnonzero(dr[:i]!=r.side);run_start=opposites[-1]+1
    count=br[run_start:i+1,5].sum();previous=count-br[i,5]
    required=int(r.family[-1]);assert previous<required<=count
    assert not np.any((bt>sig)&(bt<=orig_stop)&(dr==-r.side))
    old_prefix_t,old_br=packets(t[:j+1],mid[:j+1],zero,step)
    np.testing.assert_array_equal(old_prefix_t,bt[bt<=orig_stop]);np.testing.assert_array_equal(old_br[:,1:],br[bt<=orig_stop,1:])
    opp=bt[(bt>sig)&(dr==-r.side)&(bt<deadline)]
    trigger=max(entry,int(opp[0])) if len(opp) else deadline
    exit_ns=trigger+lag;known=exit_ns<=t[-1]
    reverse_seen=bool(len(opp));end_read=exit_ns if known else int(t[-1])
    pending_edge=(t[:-1]<end_read)&(t[1:]>orig_stop)&(np.diff(t)>5*NS)
    needed=np.flatnonzero(pending_edge)
    assert len(needed)>=1
    # Optional source evidence is timestamped strictly inside the uncovered interval.
    # Endpoints and backfilled 1s grid rows with availability at the right endpoint
    # cannot witness internal book activity.
    wide=full.available_ns.to_numpy();tfile=raw.replay.TRADES/'trades'/(date+'.parquet')
    gaps=[]
    for k in needed:
        left=int(t[k]);right=int(t[k+1])
        trades=pq.read_table(tfile,columns=['ts_recv','size'],filters=[('ts_recv','>',left),('ts_recv','<',right)],use_threads=False)
        seconds=stamps(mp/'seconds.parquet',left,right)
        raw_inside=int(((wide>left)&(wide<right)).sum())
        assert raw_inside==0
        nwater=int(seconds.available_ns.nunique())
        seg=seconds[seconds.epoch.eq(r.epoch)&seconds.book_valid]
        tr_at=trades['ts_recv'].to_numpy()
        internal=np.unique(np.r_[tr_at,seg.available_ns.to_numpy()])
        separation=np.diff(np.r_[left,internal,right])
        gaps.append(dict(origin_id=r.origin_id,left_ns=left,right_ns=right,duration_s=(right-left)/NS,
                 source_ordinal_difference=int(ordn[k+1])-int(ordn[k]),strictly_interior_bbo=raw_inside,
                 strictly_interior_trade_rows=len(trades),strictly_interior_trade_volume=int(trades['size'].to_numpy().sum()),
                 interior_source_watermarks=nwater,interior_valid_same_epoch_watermarks=int(seg.available_ns.nunique()),
                 max_silence_in_auxiliary_evidence_s=separation.max()/NS,
                 first_trade_ns=int(tr_at[0]) if len(tr_at) else -1,
                 first_interior_valid_publication_ns=int(seg.available_ns.min()) if len(seg) else -1,
                 manifest_records_equal_expected=matched_manifest,
                 exit_fill_in_gap=bool(known and left<exit_ns<right),source_capture=cap['key']))
    entry_idx=t.searchsorted(entry,'right')-1;paid=(a[entry_idx] if r.signed_side==1 else b[entry_idx])/NS
    np.testing.assert_allclose(paid,r.px_in_100,atol=1e-8)
    px_bid=px_ask=net=quote_age=np.nan
    if known:
        k=t.searchsorted(exit_ns,'right')-1;px_bid=b[k]/NS;px_ask=a[k]/NS;quote_age=(exit_ns-t[k])/NS
        net=round(r.signed_side*((px_bid if r.signed_side==1 else px_ask)-paid),6)
    return dict(origin_id=r.origin_id,trade_day=r.date,symbol=r.symbol,origin_side=int(r.side),executed_side=int(r.signed_side),
          step=float(r.scale),confirmation_required=required,signal_packet_count=int(count),source_start_ns=int(r.segment_start),
          first_gap_left_ns=orig_stop,first_gap_right_ns=int(t[j+1]),pre_gap_confirmed_packets=len(old_prefix_t),
          last_pre_gap_brick_close=old_br[-1,2]/NS,last_pre_gap_brick_side=int(old_br[-1,3]),
          strict_no_opposite=True,limit_10_known=known,limit_10_exit_reason=('reverse' if reverse_seen else 'timer') if known else halt,
          new_trigger_ns=trigger if reverse_seen or known else -1,new_exit_ns=exit_ns if known else -1,
          entry_paid=paid,exit_bid=px_bid,exit_ask=px_ask,new_exit_quote_age_s=quote_age,new_cash=net,
          crossed_gaps=len(needed),max_gap_s=max(g['duration_s'] for g in gaps),last_support_ns=int(t[-1]),
          all_gaps_have_observed_internal_trades=all(g['strictly_interior_trade_rows']>0 for g in gaps),
          all_gaps_have_internal_source_watermarks=all(g['interior_valid_same_epoch_watermarks']>0 for g in gaps),
          all_auxiliary_observations_at_most_5s_apart=all(g['max_silence_in_auxiliary_evidence_s']<=5. for g in gaps),
          next_unusable_gap_s=(all_t[hard[0]+1]-all_t[hard[0]])/NS if len(hard) and not known else np.nan,
          age_at_limit_10_fill_over_5=bool(known and quote_age>5)),gaps


def main():
    rawcases=pd.read_csv(HERE/'candidate_unknown_47.csv')
    ids=rawcases.loc[rawcases.reason.eq('quote_gap_over_5s'),'origin_id'];assert len(ids)==32 and ids.is_unique
    d=pd.read_parquet(RUN/'evaluation/release_latency_offers.parquet',filters=[('origin_id','in',ids.to_list())])
    assert len(d)==32 and d.cash_100.isna().all()
    zeros=pd.read_csv(RUN.parent/'gc_session_trend_20261124/data/sessions.csv').set_index(['date','symbol']).zero
    cat=raw.replay.source_catalog();jobs=[(r,cat,int(zeros.loc[(r.date,r.symbol)])) for r in d.itertuples()]
    rows=[];gaps=[]
    with ThreadPoolExecutor(max_workers=2) as ex:
        for row,silences in ex.map(replay,jobs):rows.append(row);gaps.extend(silences)
    s=pd.DataFrame(rows).sort_values('origin_id');g=pd.DataFrame(gaps)
    s.to_csv(HERE/'gap10_cases.csv',index=False);g.to_csv(HERE/'gap10_evidence.csv',index=False)
    known=s[s.limit_10_known]
    report=dict(original_mode='5 seconds; untouched',max_gap_sensitivity_s=10,
        same_original_admitted_known=1705,same_original_unknown=47,eligible_original_gaps=32,
        recovered=len(known),residual_from32=int((~s.limit_10_known).sum()),
        all_residual_unknown=47-len(known),same_fixed_entries_net_before=293.3,
        assumed_extra_net=float(known.new_cash.sum()),net_known_under_assumption=round(293.3+known.new_cash.sum(),6),
        calendar_known_under_assumption=1703+len(known),calendar_residual_unknown=43-len(known),
        calendar_net_known_under_assumption=round(295.3+known.new_cash.sum(),6),
        recovered_with_interior_trades_on_every_gap=int(known.all_gaps_have_observed_internal_trades.sum()),
        recovered_with_interior_witnesses_on_every_gap=int(known.all_gaps_have_internal_source_watermarks.sum()),
        recovered_with_auxiliary_evidence_at_most_5s_apart=int(known.all_auxiliary_observations_at_most_5s_apart.sum()),
        distinct_bridge_intervals=len(g.drop_duplicates(['left_ns','right_ns'])),
        gaps_with_internal_trade=int(g.strictly_interior_trade_rows.gt(0).sum()),
        gaps_with_internal_watermark=int(g.interior_source_watermarks.gt(0).sum()),
        stale_exit_bbo_over_5s=int(known.age_at_limit_10_fill_over_5.sum()),
        recalculated_entries=False,updated_policy_feedback=False,
        real_entries_and_clocks='same originally admitted 1752 slots; separate outcome completion diagnostic; not a fresh live account')
    (HERE/'gap10_verification.json').write_text(json.dumps(report,indent=2))
    print(report);print(s.limit_10_exit_reason.value_counts())


if __name__=='__main__':main()
