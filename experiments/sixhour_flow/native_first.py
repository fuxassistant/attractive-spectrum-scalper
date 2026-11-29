"""Repeat the predeclared first-contact wave test at subsecond observable prior-session extrema."""
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.adaptive_poi_route.build import catalog
from .features import OUT,FORWARD,NS
from .organizer import DEST
from .first_waves import prepare
from .edge_first import FIRST
from . import wave_eval

ROOT=OUT/'native_first'
LEVELS=ROOT/'levels'
WAVES=ROOT/'waves'


def ranges():
    matched=[]
    for p in sorted(LEVELS.glob('*.parquet')):
        native=pd.read_parquet(p);sample=pd.read_parquet(FIRST/p.name)
        if not len(native) or not len(sample):continue
        keys=['date','phase','kind','outward'];m=native.merge(sample,on=keys,suffixes=('_native','_seconds'),validate='1:1')
        assert np.allclose(m.sampled_center,m.center_seconds)
        m['shift']=abs(m.center_native-m.center_seconds);m['signed_shift']=m.outward*(m.center_native-m.center_seconds)
        m['different_time']=(m.signal_native-m.signal_seconds).abs().where((m.signal_native>=0)&(m.signal_seconds>=0))/NS
        m['same_time']=(m.signal_native==m.signal_seconds)&(m.signal_native>=0)
        m['short_extreme']=m.exact_dwell_s.lt(1.)
        matched.append(m)
    f=pd.concat(matched,ignore_index=True);f.to_parquet(ROOT/'source_comparison.parquet',index=False,compression='zstd')
    rows=[]
    for (split,kind),g in f.groupby(['split_native','kind']):
        for name,mask in [('all',np.ones(len(g),bool)),('positive_shift',g['shift']>.0001),('dwell_under_1s',g.short_extreme),('dwell_at_least_1s',~g.short_extreme)]:
            z=g[mask];both=(z.tradable_seconds==1)&(z.tradable_native==1)
            rows.append(dict(split=split,kind=kind,scope=name,slots=len(z),known_seconds=z.existed_seconds.count(),known_native=z.existed_native.count(),
                  shift_median=z['shift'].median(),shift_p90=z['shift'].quantile(.90),shift_max=z['shift'].max(),
                  shifted=sum(z['shift']>.0001),one_or_more=sum(z['shift']>=1-1e-7),exact_dwell_median=z.exact_dwell_s.median(),
                  seconds_contacts=z.existed_seconds.sum(),native_contacts=z.existed_native.sum(),eligible_seconds=z.tradable_seconds.sum(),
                  eligible_native=z.tradable_native.sum(),both=sum(both),same_time=sum(z.same_time&both),
                  time_change_median=z.loc[both,'different_time'].median(),minimum_previous_coverage=z.previous_coverage.min(),
                  push_seconds=z.loc[both,'push_seconds'].mean(),push_native=z.loc[both,'push_native'].mean(),
                  fade_seconds=z.loc[both,'fade_seconds'].mean(),fade_native=z.loc[both,'fade_native'].mean()))
    pd.DataFrame(rows).to_csv(ROOT/'range_summary.csv',index=False)


def run():
    WAVES.mkdir(parents=True,exist_ok=True);LEVELS.mkdir(parents=True,exist_ok=True)
    src=catalog();src.update({r['date']:r for r in json.loads((FORWARD/'inputs'/'contract_census.json').read_text())})
    for i,p in enumerate(sorted(DEST.glob('*.parquet'))):
        prepare(p,src,WAVES,LEVELS,True)
        if (i+1)%40==0:print(i+1,p.stem,flush=True)
    ranges();wave_eval.OUT=ROOT;wave_eval.WAVES=WAVES;wave_eval.run()


if __name__=='__main__':
    with threadpool_limits(1):run()
