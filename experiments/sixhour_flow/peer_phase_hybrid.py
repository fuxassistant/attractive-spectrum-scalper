"""Verify hybrid admissions and liquidation cash independently against the GC tapes."""
import json

import numpy as np
import pandas as pd

from experiments.brick_risk_player.build import tape
from experiments.sixhour_lab.legacy import RESULT
from experiments.sixhour_lab.phase_range_minutes import SAVE
from experiments.sixhour_lab.coverage import bounds
from .peer_phase_native import DEST,NS


def idx(t,raw,seg,ts):
    i=t.searchsorted(ts,'right')-1;j=raw.searchsorted(ts,'right')-1
    if min(i,j)<0 or seg[i]<0 or ts>raw[-1] or ts-raw[j]>15*NS:return -1
    return i


def trajectory(book,signal,close,sign):
    raw,t,b,a,seg=book;e=signal+NS//10
    i=idx(t,raw,seg,e);j=idx(t,raw,seg,close) if close>=0 else -1
    if min(i,j)<0:return dict(net=np.nan,known_path=False,mae=np.nan,mfe=np.nan,draw=np.nan)
    buy=(a if sign==1 else b)[i]/10.;mark=(b if sign==1 else a)
    net=sign*(mark[j]/10.-buy)
    contiguous=seg[i]==seg[j]
    if not contiguous:return dict(net=net,known_path=False,mae=np.nan,mfe=np.nan,draw=np.nan)
    path=(mark[i:j+1]/10.-buy)*sign
    peak=np.maximum.accumulate(np.maximum(path,0.));draw=(peak-path).max()
    return dict(net=net,known_path=True,mae=max(0.,-float(path.min())),mfe=max(0.,float(path.max())),draw=float(draw))


def run():
    DEST.mkdir(parents=True,exist_ok=True);alltrades=pd.read_parquet(SAVE/'hybrid_selected.parquet');days=pd.read_parquet(SAVE/'hybrid_days.parquet')
    alltrades=alltrades[alltrades['mode']=='normal'].copy();keys=['date','signal_ns','close_ns','side','ticket'];unique=alltrades.drop_duplicates(keys);receipts=[]
    for day,g in unique.groupby('date'):
        book=tape(day)
        for r in g.itertuples():
            opening=int(r.signal_ns);closing=int(r.close_ns)
            receipt=trajectory(book,opening,closing,r.side)
            receipts.append(dict(date=day,signal_ns=opening,close_ns=closing,side=r.side,ticket=r.ticket,**receipt))
    paths=pd.DataFrame(receipts);m=alltrades.merge(paths.rename(columns={'net':'native'}),on=keys,validate='many_to_one')
    lost=m.net.notna()&m.native.isna();dis=(m.net-m.native).abs()>1e-7
    sums=[];coverage=[]
    for (parent,policy,date),g in m.groupby(['parent','policy','date']):
        g=g.sort_values('signal_ns');opens=g.signal_ns.to_numpy();closes=g.close_ns.to_numpy()
        assert np.all((closes[:-1]>=0)&(opens[1:]>closes[:-1]))
        if np.any(closes<0):assert np.sum(closes<0)==1 and closes[-1]<0
        daily=days[(days.parent==parent)&(days.policy==policy)&(days['mode']=='normal')&(days.date==date)].iloc[0]
        assert len(g)==daily.opens and np.isclose(g.net.sum(min_count=len(g)),daily.money,equal_nan=True)
        complete=g.known_path.all();prefix=peak=draw=0.
        if complete:
            for r in g.itertuples():
                draw=max(draw,r.draw,peak-prefix+r.mae);peak=max(peak,prefix+r.mfe);prefix+=r.native
        sums.append(dict(parent=parent,policy=policy,date=date,cash=daily.money,positions=len(g),with_endpoints=g.native.count(),continuous=g.known_path.sum(),known_risk=bool(complete),draw=draw if complete else np.nan,worst_position=g.mae.max()))
    dd=pd.DataFrame(sums);dd.to_csv(DEST/'hybrid_daily_risk.csv',index=False);m.to_parquet(DEST/'hybrid_native_receipts.parquet',index=False)
    for (actor,policy),g in dd[dd.date.between('2026-06-01','2026-09-01')].groupby(['parent','policy']):
        coverage.append(dict(actor=actor,policy=policy,active_dates=len(g),complete_risk=int(g.known_risk.sum()),positions=int(g.positions.sum()),continuous=int(g.continuous.sum()),max_observed_loss=float(g.worst_position.max()),max_daydraw=float(g.draw.max())))
    src=pd.read_parquet(RESULT/'seed31_oneway0.1/realized_days.parquet');cal=pd.DatetimeIndex(src[src.model=='enriched_adaptive'].day.unique()).sort_values();cal=cal[(cal>='2026-06-01')&(cal<='2026-09-01')];calresult=[]
    for actor,g in days.groupby('parent'):
        g=g.copy();g['date']=pd.to_datetime(g.date)
        for label,dates in [('parent',cal),('weekdays',cal[cal.weekday<5])]:
            panel=g.pivot(index='date',columns='scenario',values='money').reindex(dates);panel=panel.where(panel.notna().all(axis=1),axis=0)
            for policy,ser in panel.items():
                w=ser.groupby(ser.index.to_period('W')).agg(['sum','size','count']);s=w['sum'].where(w['size']==w['count']);lo,hi=bounds(s)
                calresult.append(dict(actor=actor,policy=policy,calendar=label,dates=len(dates),known_days=ser.count(),weeks=len(s),known_weeks=s.count(),sum=ser.sum(),median=s.median(),low=lo,high=hi))
    pd.DataFrame(calresult).to_csv(DEST/'hybrid_calendar.csv',index=False)
    report=dict(accepted_rows=len(m),unique=len(unique),unknown_endpoints=int(lost.sum()),mismatches=int(dis.sum()),cash_disagreements=m.loc[lost|dis,['date','ticket','signal_ns','close_ns','net','native']].drop_duplicates().head(8).to_dict('records'),summer_active_path=coverage)
    (DEST/'hybrid_native_receipt.json').write_text(json.dumps(report,indent=2),encoding='utf8');print(report,flush=True)


if __name__=='__main__':run()
