"""Diagnose whether the old fixed-map sign is explained by the constant modeled spread."""
import numpy as np
import pandas as pd

from experiments.sixhour_lab.phase_range_minutes import SAVE,ERAS,raw_spot,outcome,MIN
from .peer_phase_native import DEST


def run():
    DEST.mkdir(parents=True,exist_ok=True);raw,_=raw_spot();t,o,h,l,c=[raw[x].to_numpy() for x in ['timestamp_ms','open','high','low','close']]
    f=pd.read_parquet(SAVE/'spot_M1_mid_scenario.parquet');rows=[]
    for organizer,v in f[(f.kind=='edge')&(f.phase!='Overlap')].groupby('organizer'):
        v=v.copy();net=np.where(v.phase.eq('London'),v.reflect,v['pass']);g=np.full(len(v),np.nan);quoted=np.full(len(v),np.nan)
        for i,r in enumerate(v.itertuples()):
            if r.status!='offered':continue
            j=t.searchsorted(int(r.signal_ms)-MIN);sgn=r.side*(1 if r.phase=='NY' else -1)
            assert t[j]==r.signal_ms-MIN
            p=outcome(t,o,h,l,c,j,int(r.phase_end_ms),r.center,r.previous_range/4,sgn,.225)[0];assert np.isclose(p,net[i],equal_nan=True)
            g[i]=outcome(t,o,h,l,c,j,int(r.phase_end_ms),r.center,r.previous_range/4,sgn,0.)[0]
            quoted[i]=p+.45
        zero=v.status.isin(['known_skip_prior_range','no_contact']).to_numpy();valid=(np.isfinite(net)&np.isfinite(g))|zero
        for name,pay in [('spread_045',net),('zero_same_times',quoted),('zero_rechecked',g)]:
            s=pd.Series(np.where(zero,0.,pay)).where(valid);s.index=v.day;b=s.groupby(level=0).agg(['count','sum','size']);daily=b['sum'].where(b['count']==b['size'])
            for era,a,z in ERAS:
                val=daily.loc[a:z];w=val.groupby(pd.DatetimeIndex(val.index).to_period('W')).agg(['size','count','sum']);wk=w['sum'].where(w['count']==w['size']);rows.append(dict(organizer=organizer,era=era,scenario=name,dates=len(val),known=val.count(),known_weeks=wk.count(),sum=val.sum(),median_week=wk.median(),positive_weeks=(wk>0).sum()))
    pd.DataFrame(rows).to_csv(DEST/'archived_spread_scenarios.csv',index=False)


if __name__=='__main__':run()
