"""Trace the disputed executions to native BBO and an independent raw MBO book."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
import pandas as pd
from spectrum.market.acceptance import ReferenceBook
from spectrum.market.calendar import MarketCalendar
from spectrum.market.source import DbnSource
from experiments.poi_interaction_v1.prepare import dump, digest

ROOT = Path(__file__).resolve().parents[2]
NS = 10**9


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def distribution(values):
    v = np.asarray(values)
    return dict(n=len(v), minimum=float(v.min()) if len(v) else None,
                maximum=float(v.max()) if len(v) else None,
                quantiles={str(p): float(np.quantile(v, p)) for p in (.5, .9, .99)} if len(v) else {},
                histogram={str(k): int(n) for k, n in sorted(Counter(v.tolist()).items())})


def run(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    source = ROOT/'research_results/poi_trader_v1/study_v1'
    manifest = read(source/'manifest.json'); accounts = read(source/'accounts.json')
    original = ROOT/'data/derived/full_mbo_v1'
    members = {m['key']: m for m in read(original/'run_config.json')['members']}
    calendar = MarketCalendar(); reports=[]; details=[]
    for receipt in manifest['sources']:
        date = receipt['date']; path = Path(receipt['source'])
        assert digest(path) == receipt['source_sha256']
        q = pd.read_parquet(path); qt = q.available_ns.to_numpy(np.int64)
        market = read(path.parent/'manifest.json'); member = members[market['input']['member_key']]
        spread = q.ask_nano.to_numpy(np.int64)-q.bid_nano.to_numpy(np.int64)
        assert np.all(np.diff(qt) >= 0)
        assert np.all(np.diff(q.source_ordinal.to_numpy(np.int64)) > 0)
        assert np.all(spread[q.valid] > 0)
        # Schedule is calculated on unique seconds; no per-quote timezone conversion.
        seconds, inverse = np.unique(qt//NS, return_inverse=True)
        closed = calendar.closed(seconds*NS)[inverse]
        t0 = int(pd.Timestamp(date, tz='UTC').value)
        active = (qt >= t0+7*3600*NS) & (qt < t0+(20*3600+30*60)*NS) & q.valid.to_numpy()
        selected=set(np.linspace(0, len(q)-1, 1001, dtype=int).tolist())
        daily=[]
        for mode in ('bid', 'bbo'):
            for trade in accounts[mode]['policy']['records']:
                if trade['date'] != date: continue
                assert trade['status']=='COMPLETE'
                d,e,tr,x = (int(trade[k+'_index']) for k in ('decision','entry','trigger','exit'))
                selected.update((d,e,tr,x))
                assert int(qt[e]) == trade['entry_ns'] and int(qt[x]) == trade['exit_ns']
                assert e == int(np.searchsorted(qt, trade['decision_ns']+100_000_000, side='right'))
                assert x == int(np.searchsorted(qt, trade['trigger_ns']+100_000_000, side='right'))
                assert q.valid.iloc[d:x+1].all()
                assert q.epoch.iloc[d:x+1].nunique()==1
                assert not closed[d:x+1].any()
                assert np.diff(qt[d:x+1]).max(initial=0) < 30*NS
                side=trade['side']
                ep=int(q.iloc[e]['ask_nano' if mode=='bbo' and side==1 else 'bid_nano'])
                xp=int(q.iloc[x]['ask_nano' if mode=='bbo' and side==-1 else 'bid_nano'])
                gross=side*(xp-ep)/NS
                assert abs(gross-trade['gross_per_oz'])<1e-10
                assert abs(gross-trade['fee_per_oz']-trade['net_per_oz'])<1e-10
                row=dict(date=date,mode=mode,origin_id=trade['origin_id'],side=side,gross_per_oz=gross,
                         fee_per_oz=trade['fee_per_oz'],net_per_oz=trade['net_per_oz'],
                         entry_delay_ms=(int(qt[e])-trade['decision_ns'])/1e6,
                         max_gap_ms=float(np.diff(qt[d:x+1]).max(initial=0)/1e6),quotes={})
                for name,ix in zip(('decision','entry','trigger','exit'),(d,e,tr,x)):
                    row['quotes'][name]=dict(index=ix,source_ordinal=int(q.source_ordinal.iloc[ix]),
                        available_ns=str(int(qt[ix])),utc=pd.Timestamp(int(qt[ix]),unit='ns',tz='UTC').isoformat(),
                        bid=int(q.bid_nano.iloc[ix])/NS,ask=int(q.ask_nano.iloc[ix])/NS,
                        spread_ticks=int(spread[ix])//100_000_000,closed=bool(closed[ix]))
                daily.append(row)
        expected={int(q.source_ordinal.iloc[i]):q.iloc[i].to_dict() for i in sorted(selected) if bool(q.valid.iloc[i])}
        book=ReferenceBook(expected); raw=DbnSource(member['archive'],member['member']); offset=0; group_flags=0; flags_checked=0
        route=market['route']; first=int(market['input']['first_ordinal']); last=int(market['input']['last_ordinal'])
        for block in raw:
            pick=np.flatnonzero((block['publisher_id']==route[0]) & (block['instrument_id']==route[1]) & (block['channel_id']==route[2]))
            for i in pick:
                ordinal=offset+int(i)
                if not first<=ordinal<=last: continue
                r=block[i]; group_flags |= int(r['flags']); book.feed(r,ordinal)
                if ordinal in expected:
                    assert int(r['flags'])&128, ('PARTIAL_GROUP_PUBLICATION',ordinal)
                    assert not group_flags & 12, ('BAD_SOURCE_FLAG_AT_FILL',ordinal)
                    flags_checked+=1
                if int(r['flags'])&128:group_flags=0
            offset+=len(block)
        assert raw.sha256==member['sha256']
        assert book.checks==len(expected) and not book.errors, book.errors[:5]
        bbo=[r for r in daily if r['mode']=='bbo']; details.extend(daily)
        report=dict(date=date,quotes=len(q),source=str(path),source_sha256=digest(path),
            raw_source=dict(archive=member['archive'],member=member['member'],sha256=raw.sha256,selected_records=book.rows),
            independent_book_checks=book.checks,raw_flag_checks=flags_checked,book_errors=book.errors,
            unknown_cancels=book.unknown_cancels,unknown_modifies=book.unknown_modifies,
            invalid_quotes=int((~q.valid).sum()),crossed_quotes=int((spread<0).sum()),
            locked_quotes=int((spread==0).sum()),valid_nonpositive_spreads=int(((spread<=0)&q.valid).sum()),
            valid_closed_publications=int((q.valid&closed).sum()),
            active_spread_ticks=distribution(spread[active]/100_000_000),
            bbo_entry_spread_ticks=distribution([r['quotes']['entry']['spread_ticks'] for r in bbo]),
            bbo_decision_spread_ticks=distribution([r['quotes']['decision']['spread_ticks'] for r in bbo]),
            entries_over_three_ticks=sum(r['quotes']['entry']['spread_ticks']>3 for r in bbo),
            fills_in_scheduled_break=0,
            gross_per_oz=sum(r['gross_per_oz'] for r in bbo),fee_per_oz=sum(r['fee_per_oz'] for r in bbo),
            net_per_oz=sum(r['net_per_oz'] for r in bbo))
        dump(out/(date+'.json'),report);reports.append(report)
        print(json.dumps({k:report[k] for k in ('date','independent_book_checks','invalid_quotes','entries_over_three_ticks','gross_per_oz')}),flush=True)
    catalog=read(original/'training_catalog.json')
    exposure=[]
    for r in catalog['captures']:
        exposure.append(dict(key=r['key'],date=r['date'],symbol=r['symbol'],eligible=r['eligible'],
            exposure_status='KNOWN_EXPOSED' if '2026-06-22'<=r['date']<='2026-09-01' else 'EXPOSURE_UNVERIFIED',
            holdout_admitted=False))
    dump(out/'exposure_registry.json',dict(catalog_sha256=digest(original/'training_catalog.json'),captures=exposure,
        rule='Conservative known exposed research interval. Other dates are not certified untouched; no fresh holdout selected.'))
    dump(out/'trades.json',details)
    result=dict(status='BBO_RAW_RECONCILIATION_PASS',calendar=calendar.contract(),days=reports,
        entries_over_three_ticks=sum(r['entries_over_three_ticks'] for r in reports),
        valid_negative_spreads=sum(r['valid_nonpositive_spreads'] for r in reports),
        schedule_source='https://www.cmegroup.com/markets/metals/precious/gold.timeAndSales.html?videoId=6400825166112',
        scope='All primary trades, all quote support between decision and exit, independent raw book at trade clocks and uniform samples. Not a recertification of all 49 weeks.',
        limitations=['Ordinary GC schedule on the two August weekdays; not a complete holiday audit.',
                     'The market order has no entry spread cap. A new spread/price-limited order requires a different causal execution contract.'])
    dump(out/'receipt.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);run(p.parse_args().out)
