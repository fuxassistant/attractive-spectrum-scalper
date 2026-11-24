"""One-second mark-to-market on native MID; shared paths for fixed-entry overlays."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from experiments.scenario_lab_v1.tape import load_day,captures
from spectrum.market.calendar import MarketCalendar
from .run import read,dump,sha,POLICIES
from .model import NS


def replay(out):
    out=Path(out);protocol=read(out/'protocol.json');cfg=protocol['parent_config']
    frame=pd.read_parquet(out/'real_entries.parquet')
    cal=MarketCalendar();capture=captures()
    masks={'all':np.ones(len(frame),bool),'H2':(frame.date>=protocol['config']['evaluation_start']).to_numpy()}
    contexts={name:dict(cash=np.zeros(len(POLICIES)),peak=np.zeros(len(POLICIES)),dd=np.zeros(len(POLICIES))) for name in masks}
    lines=[];daily=[];sources=[];unknown=0;checked=0;path_stats=[]
    for n,(date,d) in enumerate(frame.groupby('date',sort=True)):
        tape=load_day(date,cfg,cal);fm=(tape.bid_fill+tape.ask_fill)/2
        assert np.allclose(fm[d.entry_s.to_numpy()],d.entry_px,rtol=0,atol=1e-8)
        assert np.allclose(fm[d.exit_s.to_numpy()],d.exit_px,rtol=0,atol=1e-8)
        assert np.all(tape.fill_ok[d.entry_s.to_numpy()] & tape.fill_ok[d.exit_s.to_numpy()])
        checked+=len(d)
        indices=[];unit=[];weights=[];trade_ends=[]
        for r in d.itertuples(index=False):
            ix=np.arange(r.entry_s+1,r.exit_s+1,dtype=np.int64)
            price=tape.mid[ix];valid=np.isfinite(price);unknown+=int((~valid).sum())
            clocks=tape.t0_ns+(ix[valid]+1)*NS
            # Include exact entry/exit fill marks, preserving order around the
            # second grid and keeping the final return identical to the ledger.
            times=np.r_[r.entry_ns+int(cfg['latency_ms']*1e6),clocks,r.exit_available_ns]
            path=np.r_[0.,r.side*(price[valid]-r.entry_px),r.net]
            assert np.all(np.diff(times)>=0)
            path_stats.append(dict(date=date,scenario=r.scenario,entry_ns=r.entry_ns,
                exit_available_ns=r.exit_available_ns,net=r.net,
                future_min_mark=float(path.min()),future_max_mark=float(path.max()),
                future_intratrade_drawdown=float((np.maximum.accumulate(path)-path).max()),
                future_unknown_seconds=int((~valid).sum())))
            indices.append(times);unit.append(path)
            weights.append(np.array([getattr(r,'size_'+k) for k in POLICIES]))
            trade_ends.append(r.net)
        for label,state in contexts.items():
            if label=='H2' and date<protocol['config']['evaluation_start']:continue
            values=[];clock=[]
            for t,p,q,pnl in zip(indices,unit,weights,trade_ends):
                eq=state['cash'][None,:]+p[:,None]*q[None,:]
                running=np.maximum.accumulate(np.vstack([state['peak'],eq]),axis=0)[1:]
                state['dd']=np.maximum(state['dd'],(running-eq).max(axis=0))
                state['peak']=running[-1];state['cash']+=pnl*q
                if label=='all':values.append(eq);clock.append(t)
            if label=='all':
                z=pd.DataFrame(np.concatenate(values),columns=POLICIES)
                z['ns']=np.concatenate(clock);z['date']=date
                # Plot samples only; drawdown above uses every supported second.
                z['minute']=z.ns//(60*NS)
                lines.append(z.groupby('minute',sort=False).last().reset_index(drop=True))
                daily.append(dict(date=date,**{k:float(v) for k,v in zip(POLICIES,state['cash'])}))
        c=capture[date][0]
        assert sha(Path(c['market'])/'manifest.json')==c['market_manifest_sha256']
        sources.append(dict(date=date,market=c['market'],manifest_sha256=c['market_manifest_sha256'],
            declared_quote_sha256=c['market_payloads']['quotes.parquet']))
        if n%25==0:print('MTM',n+1,date,'unknown',unknown,flush=True)
    result=dict(status='MID_MTM_REPLAY_COMPLETE',grid_seconds=1,exact_fill_marks=True,
        checked_trades=checked,unknown_holding_seconds=unknown,code_sha256=sha(Path(__file__)),
        scope='Supported 1-second MID marks plus exact 100ms entry/exit fills; subsecond extrema not measured. Source manifests checked; quote hashes recorded from catalog, not rehashed.',
        periods={name:{k:dict(final=float(s['cash'][j]),maximum_drawdown=float(s['dd'][j]))
                  for j,k in enumerate(POLICIES)} for name,s in contexts.items()},sources=sources)
    pd.concat(lines,ignore_index=True).to_parquet(out/'mtm_plot.parquet',index=False)
    pd.DataFrame(daily).to_parquet(out/'equity_daily.parquet',index=False)
    pd.DataFrame(path_stats).to_parquet(out/'future_path_stats.parquet',index=False)
    dump(out/'mtm.json',result)
    expected=read(out/'real_summary.json')
    for period in contexts:
        for k in POLICIES:
            assert abs(result['periods'][period][k]['final']-expected[period][k]['net'])<1e-7
    print({p:{k:round(v['maximum_drawdown'],2) for k,v in z.items()} for p,z in result['periods'].items()},flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);a=ap.parse_args();replay(a.out)
