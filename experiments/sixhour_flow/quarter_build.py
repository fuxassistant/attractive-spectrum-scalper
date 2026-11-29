"""Rescore quarter-range trades on real and interior first contacts under native execution delays."""
import numpy as np
import pandas as pd
from experiments.brick_risk_player.build import tape
from experiments.session_poi_profile.build import boundaries,PHASES
from .features import OUT,NS
from .organizer import DEST
from .first_waves import WAVES
from .edge_first import FIRST
from .native_first import WAVES as EXACT_WAVES,LEVELS as EXACT_LEVELS
from .poc import execute
from .models import partition

QUARTER=OUT/'quarter_check'
DATA=QUARTER/'days'


def day(path):
    target=DATA/path.name
    if target.exists():return
    d=path.stem;times=boundaries(d);data=tape(d);rows=[]
    reference=pd.read_parquet(OUT/'first_scaled'/path.name) if d>='2026-04-01' else None
    for source,waves,levels in [('sampled',WAVES,FIRST),('native',EXACT_WAVES,EXACT_LEVELS)]:
        seen=pd.read_parquet(waves/path.name);lv=pd.read_parquet(levels/path.name)
        if not len(seen):continue
        for r in seen[seen.toward!=0].itertuples():
            pair=lv[(lv.phase==r.phase)&(lv.outward==r.outward)].set_index('kind').center;width=abs(pair.edge-pair.interior)
            assert width>=1-1e-8
            now=int(r.decision_ns);phase_end=int(times[PHASES.index(r.phase)+1]);side=r.toward
            row=dict(uid=r.uid,date=d,split=partition(d),source=source,kind=r.kind,phase=r.phase,decision_ns=now,
                     release=phase_end+350_000_000,toward=side,outward=r.outward,unit=r.unit,width=width,offset=r.offset,
                     initial=r.initial,spread=r.spread,from_inside=r.from_inside,renko_deadline=r.deadline,
                     old_dwell=getattr(r,'exact_dwell_s',np.nan))
            for clock,stop in [('renko',int(r.deadline)),('phase_end',phase_end)]:
                for bank,center,dr in [('real',r.center,side),('mirror',2*r.mid-r.center,-side)]:
                    for choice,order in [('pass',dr),('reflect',-dr)]:
                        for latency in (0,100,350):
                            cash,closed,_=execute(*data,now,order,stop,center,width,width,False,latency*1_000_000)
                            row[f'{clock}_{bank}_{choice}_{latency}']=cash
                if source=='sampled' and r.kind=='edge' and reference is not None:
                    original=reference[(reference.uid==r.uid)&(reference['size']=='range_quarter')&(reference.clock==clock)].iloc[0]
                    for bank in ('real','mirror'):
                        for order in ('pass','reflect'):
                            assert np.isclose(row[f'{clock}_{bank}_{order}_100'],original[bank+'_'+order],equal_nan=True)
            rows.append(row)
    pd.DataFrame(rows).to_parquet(target,index=False,compression='zstd')


def run():
    DATA.mkdir(parents=True,exist_ok=True)
    for i,p in enumerate(sorted(DEST.glob('*.parquet'))):
        day(p)
        if (i+1)%40==0:print(i+1,p.stem,flush=True)


if __name__=='__main__':run()
