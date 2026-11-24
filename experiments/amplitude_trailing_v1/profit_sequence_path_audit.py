"""Reconstruct full pre-gate gross excursions in integer ticks from the last BBO publication."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .verify import Checks,ROOT,_sha,_sources


def audit(sequence,out):
    folder=sequence/'development_risk_prefix'
    receipt=json.loads((folder/'receipt.json').read_text()); file=folder/'causal_grade_support.parquet'
    if _sha(file)!=receipt['snapshot_sha'] or max(receipt['dates'])>='2026-03-01':
        raise ValueError('Incorrect checkpoint')
    frame=pd.read_parquet(file);checks=Checks();parts=Counter()
    if sorted(frame.date.unique())!=receipt['dates']:raise ValueError('Unexpected dates')
    sources=_sources({'start_date':min(receipt['dates']),'end_exclusive':'2026-03-01'})
    for date,rows in frame.groupby('date'):
        src=sources[date]
        q=pd.read_parquet(ROOT/src['market']/'quotes.parquet',columns=['available_ns','valid','epoch','bid_nano','ask_nano'])
        q=q.drop_duplicates('available_ns',keep='last')
        t=q.available_ns.to_numpy();b=q.bid_nano.to_numpy()//100_000_000;a=q.ask_nano.to_numpy()//100_000_000
        ep=q.epoch.to_numpy();ok=q.valid.to_numpy()&(a>b)&(b>0)&(ep>=0)
        starts=rows.origin_ns.to_numpy()+rows.fill_offset.to_numpy()
        ix=t.searchsorted(starts,'right')-1; jx=t.searchsorted(rows.gate_ns.to_numpy(),'right')-1
        for row,i,j in zip(rows.itertuples(index=False),ix,jx):
            risk80=round(80*row.risk);entry=round(10*row.entry_price)
            checks('full_path_support',ok[i:j+1].all() and ep[i]==ep[j] and t[j]==row.gate_ns)
            mark=row.side*((b if row.side==1 else a)[i:j+1]-entry)
            # A drawdown at time u is each older price peak less the minimum
            # attainable subsequently; the initial flat account is also a peak.
            future_low=np.minimum.accumulate(mark[::-1])[::-1]
            mae=max(0,-int(future_low[0]));giveback=max(mae,int((mark-future_low).max()))
            strict=(32*mae<=3*risk80 and 8*giveback<=risk80)
            fav=(16*mae<=3*risk80 and 8*giveback<=2*risk80)
            ctx=[date,int(row.origin_ns),int(row.side),int(row.gate_ns)]
            checks('exact_float_coordinates',np.isclose([mae*8/risk80,giveback*8/risk80],[row.prior_mae_r,row.prior_giveback_r],atol=1e-8,rtol=0),ctx)
            checks('both_grade_masks',[strict==row.strict_still_possible,fav==row.favorable_still_possible],ctx)
            parts['strict_impossible']+=int(not strict);parts['favorable_impossible']+=int(not fav)
            parts['strict_impossible_due_only_to_giveback']+=int(not strict and 32*mae<=3*risk80)
            parts['favorable_impossible_due_only_to_giveback']+=int(not fav and 16*mae<=3*risk80)
    result=dict(**checks.record(),gates=len(frame),dates=len(receipt['dates']),states=dict(parts),snapshot=receipt['snapshot_sha'])
    out.mkdir(parents=True,exist_ok=True);(out/'prior_risk_path_audit.json').write_text(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('sequence',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();r=audit(a.sequence,a.out);print(json.dumps(r,indent=2));raise SystemExit(r['status']!='PASS')
