"""Reconcile every native two-unit price and the independent late-date output."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .legacy_depth import ROOT,DAYS,SCHEDULE
from .paths import OUT,LAT
from .passive import sources


def run(final=False,late=False):
    src=pd.read_parquet(SCHEDULE);dates=sorted(src.day.unique())
    files=sorted(DAYS.glob('*.parquet'));have=[v.stem for v in files]
    if final:assert have==dates and (ROOT/'schedule_depth.parquet').exists()
    f=pd.concat([pd.read_parquet(p) for p in files],ignore_index=True)
    if late:
        expected=[d for d in dates if d>='2026-06-01']
        assert all(d in have for d in expected)
        target=ROOT/'schedule_depth_late.parquet';temp=target.with_suffix('.partial')
        f[f.day.isin(expected)].to_parquet(temp,index=False);temp.replace(target)
    if final:pd.testing.assert_frame_equal(pd.read_parquet(ROOT/'schedule_depth.parquet').reset_index(drop=True),f)
    g=src[src.day.isin(have)].merge(f,on=['day','symbol','available_ms'],validate='one_to_one');assert len(g)==len(f)
    assert g.day.eq(g.date).all() and g.arrival_ns.eq(g.available_ms*1_000_000+LAT).all()
    valid=g.fill_seg_x.ge(0)&g.dec_seg_x.eq(g.fill_seg_x)
    assert (g.loc[valid,'quote_ns']<=g.loc[valid,'arrival_ns']).all()
    assert (g.loc[valid,'quote_ns']+15*10**9>=g.loc[valid,'arrival_ns']).all()
    for side,p1,vl,second,dirc,top,size in [('sell','bid_1','bid_size_1','bid_2nd',-1,'fill_bid','fill_bsize'),('buy','ask_1','ask_size_1','ask_2nd',1,'fill_ask','fill_asize')]:
        known=g[side+'_known'];avg=g[side+'_vwap_2']
        np.testing.assert_allclose(g[p1],g[top],equal_nan=True);assert g[vl].eq(g[size]).all()
        assert (valid[known]&g.loc[known,'book_matches_bbo']&g.loc[known,'verified_snapshot']).all()
        assert avg[~known].isna().all() and g[second][~known].isna().all()
        np.testing.assert_allclose(2*avg[known],g.loc[known,p1]+g.loc[known,second],atol=1e-7)
        np.testing.assert_allclose(10*g.loc[known,second],np.rint(10*g.loc[known,second]),atol=1e-7,rtol=0)
        np.testing.assert_allclose(20*avg[known],np.rint(20*avg[known]),atol=1e-7,rtol=0)
        diff=(g[second]-g[p1])*dirc
        assert diff[known&g[vl].ge(2)].abs().lt(1e-8).all()
        assert diff[known&g[vl].eq(1)].gt(0).all()
        g[side+'_increment']=(avg-g[p1])*dirc
    rows=[]
    for day,h in g.groupby('day'):
        row=dict(day=day,clocks=len(h),supported=int((h.fill_seg_x.ge(0)&h.dec_seg_x.eq(h.fill_seg_x)).sum()),
            exact_snapshots=int(h.book_matches_bbo.sum()),quote_age_median_ms=((h.arrival_ns-h.quote_ns).where(h.quote_ns.ge(0))/1e6).median())
        for side in ['buy','sell']:
            x=h[side+'_increment'];m=h[side+'_known'];row[side+'_known']=int(m.sum());row[side+'_second_level']=int(x.gt(1e-8).sum())
            row[side+'_max_vwap_extra']=x.max();row[side+'_mean_vwap_extra']=x.mean()
        rows.append(row)
    pd.DataFrame(rows).to_csv(ROOT/'coverage.csv',index=False)
    compdir=OUT.parent/'sixhour_forward/gru_spot/gc_depth/days';parts=[]
    for p in files:
        matching=compdir/p.name
        if not matching.exists():continue
        theirs=pd.read_parquet(matching,columns=['available_ms','source_ns','bid2','ask2']);ours=f[f.day.eq(p.stem)]
        z=ours.merge(theirs,on='available_ms',validate='one_to_one');ok=z.sell_known&z.buy_known&z.bid2.notna()&z.ask2.notna()
        if ok.any():
            assert z.loc[ok,'source_ns'].eq(z.loc[ok,'quote_ns']).all()
            np.testing.assert_allclose(z.loc[ok,'bid2'],z.loc[ok,'sell_vwap_2'],atol=1e-8,rtol=0)
            np.testing.assert_allclose(z.loc[ok,'ask2'],z.loc[ok,'buy_vwap_2'],atol=1e-8,rtol=0)
        parts.append(dict(day=p.stem,cross_rows=len(z),known_both=int(ok.sum()),exact_top_or_deeper=True,
            distinct_bid=int((ok&z.bid_size_1.eq(1)).sum()),distinct_ask=int((ok&z.ask_size_1.eq(1)).sum())))
    pd.DataFrame(parts).to_csv(ROOT/'independent.csv',index=False)
    v=dict(scheduled_dates=len(dates),dates=len(have),complete=have==dates,clocks=len(g),supported=int(valid.sum()),
       sell_known=int(g.sell_known.sum()),buy_known=int(g.buy_known.sum()),both_known=int((g.sell_known&g.buy_known).sum()),
       bbo_matches=int(g.book_matches_bbo.sum()),unknown_sell=g.loc[~g.sell_known,'reason_sell'].value_counts().to_dict(),
       unknown_buy=g.loc[~g.buy_known,'reason_buy'].value_counts().to_dict(),independent_dates=len(parts),
       independent_known=sum(r['known_both'] for r in parts),independent_sell_deeper=sum(r['distinct_bid'] for r in parts),
       independent_buy_deeper=sum(r['distinct_ask'] for r in parts))
    (ROOT/'verification.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
    if final:
        source=sources();code=Path(__file__).with_name('legacy_depth.py')
        provenance=dict(schedule_sha256=hashlib.sha256(SCHEDULE.read_bytes()).hexdigest(),code_sha256=hashlib.sha256(code.read_bytes()).hexdigest(),
             contract='2 GC contracts; dollar per troy ounce; native displayed depth; observed receive time; zero fees',
             routes={day:{k:source[day][k] for k in ['archive','member','sha256','key','first_ordinal','last_ordinal','route','records']} for day in dates},
             per_day_output_sha256={p.stem:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
        (ROOT/'provenance.json').write_text(json.dumps(provenance,indent=2))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--final',action='store_true');a.add_argument('--late',action='store_true')
    args=a.parse_args();run(args.final,args.late)
