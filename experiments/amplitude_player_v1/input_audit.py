"""Verify all development X against the raw archive, older birth contract and truncated prefixes."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.amplitude_trailing_v1.build import sha256, write_json
from . import events


def old_pilot(year,oracle,origin,choices,obs):
    f=oracle[oracle.year.eq(year)].set_index('minute').sort_index()
    ep=origin.set_index('episode_id').sort_index();end=obs.set_index('episode_id').sort_index()
    if not np.array_equal(ep.index,f.index) or not np.array_equal(ep.birth_status,f.birth_status):
        raise ValueError(('Development prior-pilot schedule/eligibility changed',year))
    active=f.birth_status.eq(0)
    if not np.allclose(ep.loc[active,['lower','upper','atr_birth']],f.loc[active,['lower','upper','atr']],atol=1.e-9,rtol=0):
        raise ValueError(('Prior-pilot origins differ',year))
    if not np.array_equal(end.loc[active,'end_reason'],f.loc[active,'end_reason']) or not np.array_equal(end.loc[active,'end_minute'],f.index[active]+f.loc[active,'end_minute']):
        raise ValueError(('Prior-pilot stop clock differs',year))
    hits=choices[choices.kind_code.eq(0)].set_index(['episode_id','decision_minute','side'])
    verified=0
    for field,count in [('first_visit',0),('return1',1),('return2',2)]:
        cases=f[active&f[field].between(0,110)]
        key=pd.MultiIndex.from_arrays([cases.index,cases.index+cases[field].astype(int)+1,cases.side.astype(int)])
        x=hits.reindex(key)
        if x.own_roundtrips.isna().any() or not x.own_roundtrips.eq(count).all():raise ValueError(('Directed historical trips disagree',year,field))
        verified+=len(x)
    return dict(year=year,eligible=int(active.sum()),prior_milestone_checks=verified)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('inputs',type=Path);ap.add_argument('--raw',type=Path,default=events.SOURCE)
    ap.add_argument('--old-pilot',type=Path,default=Path('research_results/amplitude_trailing_v1/spot_longlife_pilot_v1/episodes.parquet'))
    a=ap.parse_args();root=a.inputs;info=json.loads((root/'protocol.json').read_text(encoding='utf8'))
    if info['mode']!='development':raise ValueError('Raw input audit restricted to 2012-25 development')
    oracle=pd.read_parquet(a.old_pilot,columns=['minute','year','birth_status','lower','upper','atr','side','first_visit','return1','return2','end_reason','end_minute'])
    if not oracle.year.between(2018,2022).all():raise ValueError('Prior-pilot audit uses 2018-22 only')
    seed=np.random.default_rng(927016);previous=None;rows=[];old=[];totals={n:0 for n in ('bars','episodes','events','observation')}
    for year,raw,digest in events.source_years(a.raw,'xauusd_m1_full.csv',min(events.DEV_YEARS),max(events.DEV_YEARS)):
        dest=root/str(year);receipt=json.loads((dest/'complete.json').read_text(encoding='utf8'))
        if digest!=receipt['source_rows_sha256']:raise ValueError(('Raw yearly archive hash mismatch',year))
        tables=events.make_year(raw,history=previous)
        for name,df in zip(totals,tables):
            file=dest/(name+'.parquet')
            if sha256(file)!=receipt['hashes'][name]:raise ValueError(('Stored checksum differs',year,name))
            pd.testing.assert_frame_equal(df,pd.read_parquet(file),check_exact=True);totals[name]+=len(df)
        bars,ep,x,obs=tables;checked=0
        joined=pd.concat([events.as_bars(previous),bars],ignore_index=True) if previous is not None else bars
        for _,g in x.groupby(['side','kind_code']):
            row=g.iloc[int(seed.integers(len(g)))];birth=int(row.episode_id);decision=int(row.decision_minute)
            raw_prefix=joined[joined.minute.between(birth-48,decision-1)]
            _,_,prefix,terminal=events.make_year(raw_prefix,[birth]);stored=x[x.episode_id.eq(birth)&x.decision_minute.le(decision)].reset_index(drop=True)
            pd.testing.assert_frame_equal(prefix,stored,check_exact=True)
            if terminal.first_unobserved_minute.iat[0]!=decision:raise ValueError('Missing next open must preserve the current candidate')
            checked+=1
        if 2018<=year<=2022:old.append(old_pilot(year,oracle,ep,x,obs))
        eligible=ep.birth_status.eq(0)
        rows.append(dict(year=year,bars=len(bars),actual_first=pd.to_datetime(bars.minute.min(),unit='m',utc=True).isoformat(),
            actual_last=pd.to_datetime(bars.minute.max(),unit='m',utc=True).isoformat(),scheduled=len(ep),born=int(eligible.sum()),with_candidate=x.episode_id.nunique(),
            candidates=len(x),contact=int((x.kind_code==0).sum()),dwell=int((x.kind_code==1).sum()),inward_return=int((x.kind_code==2).sum()),
            closed_gaps=int((obs.end_reason==3).sum()),prefix_tests=checked));previous=raw.tail(48).copy()
    pd.DataFrame(rows).to_csv(root/'coverage.csv',index=False)
    write_json(root/'input_audit.json',dict(status='PASS',years=[r['year'] for r in rows],totals=totals,
        prior_pilot=old,prefix_tests=sum(r['prefix_tests'] for r in rows),raw_development_days_and_data_reconstructed=True,
        features=len(events.FEATURES),development_snapshot=info['code_sha256'],current_compatible_generator=sha256(Path(events.__file__)),
        scope='No numeric prices, target or score after 2025-12-31 were requested. Complete table-by-table equivalence, exact numerical equality including observable timestamps and masks.',
        receipt=sha256(root/'complete.json'),audit_code=sha256(Path(__file__))))


if __name__=='__main__':main()
