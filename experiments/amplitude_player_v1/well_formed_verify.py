"""Independently inspect supplementary contact orders, raw hard exits and fill-time geometry."""
import argparse

import numpy as np
import pandas as pd
from pathlib import Path

from experiments.amplitude_trailing_v1.build import sha256, write_json
from . import runner
from .well_formed_entries import SOURCES


def hard_trade(prices,t,s,stop,target):
    bars=prices.reindex(np.arange(t,t+10));opening=bars.open.to_numpy();close=bars.close.to_numpy()
    if not np.isfinite(opening[0]):return None
    for k in range(9):
        if not np.isfinite(opening[k]) or not np.isfinite(close[k]):return None
        if s*(close[k]-stop)<=0 or s*(close[k]-target)>=0:
            return (float(opening[k+1]),k+1) if np.isfinite(opening[k+1]) else None
    return (float(opening[9]),9) if np.isfinite(opening[9]) else None


def main(root):
    out=root/'well_formed_v1';r=runner.read(out/'score'/'complete.json');f=pd.read_parquet(out/'score'/'supplementary_ledger.parquet');audit=[]
    for name,(src,_) in SOURCES.items():
        p=root/src/'2026';events=pd.read_parquet(p/'events.parquet').set_index('event_id');prices=pd.read_parquet(p/'bars.parquet').set_index('minute')
        checked=0;raw_mismatch=0.;subset=f[f.source==name]
        for controller in ['mechanical','active']:
            a=subset[subset.role.eq('wf_'+controller+'_hard')].sort_values('episode_id');b=subset[subset.role.eq('wf_'+controller+'_managed')].sort_values('episode_id')
            if not np.array_equal(a[['episode_id','event_id']],b[['episode_id','event_id']]):raise ValueError('Protection controls changed registered entry')
            used=a[a.sent];past_stop=cost_short=0;diffsq=0.
            for trade in used.itertuples():
                x=events.loc[trade.event_id];side=x.side;close=x.signal_close
                if x.kind_code!=0 or x.risk_to_stop<=0 or x.room_after_cost<=0:raise ValueError('Unregistered input')
                if not np.isclose(side*(close-x.stop_price),x.risk_to_stop) or not np.isclose(side*(x.target_price-close)-.50,x.room_after_cost):raise ValueError('Signal close geometry differs')
                pack=hard_trade(prices,int(x.fill_minute),side,x.stop_price,x.target_price)
                if pack is None:
                    if not trade.unknown:raise ValueError('Gap outcome mismatch')
                    continue
                paid=prices.at[int(x.fill_minute),'open'];sale,hold=pack;cash=side*(sale-paid)-.5
                if not trade.closed or abs(trade.net-cash)>1e-8 or hold!=trade.hold_min:raise ValueError('Independent raw hard-stop calculation disagrees')
                diffsq=max(diffsq,abs(trade.net-cash));past_stop+=int(side*(paid-x.stop_price)<=0);cost_short+=int(side*(x.target_price-paid)-.50<=0);checked+=1
            audit.append(dict(source=name,role=controller,sent=len(used),closed=int(used.closed.sum()),open_at_or_past_stop=past_stop,open_with_no_cost_room=cost_short,maximum_cash_error=diffsq))
        # A formatted positive target room can be exactly zero realized at a later open; these remain actual orders.
        raw_mismatch=max([row['maximum_cash_error'] for row in audit if row['source']==name],default=0.)
        if raw_mismatch>1e-8:raise ValueError('Numerical price mismatch')
    pd.DataFrame(audit).to_csv(out/'score'/'geometry_at_fill.csv',index=False)
    write_json(out/'score'/'matching_audit.json',dict(status='PASS',score_hash=sha256(out/'score'/'complete.json'),reconciliations=audit,
       independent='Same entry IDs in each stop pair, every hard payout reconstructed from actual next opening marks through original target, stop or 9 minutes. Signal-close geometry used solely for the original admission.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);main(p.parse_args().root)
