"""Independent integer reconstruction and native order replay on transformed development tapes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from spectrum.market.calendar import MarketCalendar

from .verify import Checks, EXIT_REASONS, NS, Order, STATUS, Stop, _prefix_checks, _sha, replay


def reconstruct(raw, date, world):
    t = raw.available_ns.to_numpy()
    epoch = raw.epoch.to_numpy()
    sec = np.arange(t[0]//NS, t[-1]//NS+1, dtype=np.int64)
    ok = (raw.valid.to_numpy() & (epoch>=0) & (raw.bid_nano.to_numpy()>0) &
          (raw.ask_nano.to_numpy()>raw.bid_nano.to_numpy()) & ~MarketCalendar().closed(sec*NS)[t//NS-sec[0]])
    starts = np.flatnonzero(ok & np.r_[True, ~ok[:-1] | (np.diff(t)>5*NS) | (np.diff(epoch)!=0)])
    ends = np.flatnonzero(ok & np.r_[~ok[1:] | (np.diff(t)>5*NS) | (np.diff(epoch)!=0), True])+1
    b = np.where(ok, raw.bid_nano.to_numpy()//100_000_000, 0).astype('int64')
    a = np.where(ok, raw.ask_nano.to_numpy()//100_000_000, 0).astype('int64')
    if world!='real':
        left,right = world.split('_')
        block,seed = int(left[1:]),int(right[1:])
        key = f'block-sign-v1:{date}:{block}:{seed}'.encode()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8],'little'))
        ids = t//(block*NS)
        signs = rng.choice(np.array([-1,1],dtype=np.int8),size=int(ids[-1]-ids[0]+1))
        for start,end in zip(starts,ends):
            spread = a[start:end]-b[start:end]
            orig = a[start:end]+b[start:end]
            transformed = np.r_[orig[0],orig[0]+np.cumsum(np.diff(orig)*signs[ids[start+1:end]-ids[0]])]
            if np.any((transformed-spread)%2) or (transformed<=spread).any():
                raise AssertionError('Invalid transformed BBO')
            b[start:end] = (transformed-spread)//2
            a[start:end] = (transformed+spread)//2
    dig = hashlib.sha256(b)
    dig.update(a)
    return t,b,a,starts,ends,dig.hexdigest()


def verify(folder, out, dates):
    if any(d<'2025-10-01' or d>='2026-03-01' for d in dates):
        raise ValueError('Pre-March development only')
    cfg=json.loads((folder/'protocol.json').read_text())['config']
    check=Checks()
    rows=[]
    for date in dates:
        day=folder/'days'/date
        rec=json.loads((day/'receipt.json').read_text())
        source=Path(rec['source'])
        check('native_file',_sha(source)==rec['quote_sha256'])
        for name,h in rec['sha256'].items():
            check('day_files',_sha(day/name)==h)
        raw=pd.read_parquet(source,columns=['available_ns','epoch','bid_nano','ask_nano','valid'])
        ox=pd.read_parquet(day/'origins.parquet')
        ys=pd.read_parquet(day/'exits.parquet')
        for world in ['real','b015_s007','b060_s029','b300_s089']:
            t,b,a,starts,ends,h=reconstruct(raw,date,world)
            if world!='real':
                check('projected_bid_ask_digest',h==rec['projected_integer_bid_ask_sha256'][world])
            x=ox.loc[ox.world.eq(world)&ox.eligible].set_index('decision_ns',drop=False)
            world_y=ys.loc[ys.world.eq(world)]
            check('all_eligible_contracts',world_y.groupby('origin_ns').size().reindex(x.index,fill_value=0).to_numpy()==8)
            wanted=[]
            for status,g in world_y.groupby('status_balanced'):
                wanted.append(g.sample(n=min(3,len(g)),random_state=818))
            for activated,g in world_y.loc[world_y.status_balanced.eq(1)].groupby(world_y.activation_off_balanced.ge(0)):
                wanted.append(g.sample(n=min(3,len(g)),random_state=109))
            for row in pd.concat(wanted).drop_duplicates().itertuples(index=False):
                origin=int(row.origin_ns)
                o=x.loc[origin]
                i=int(np.searchsorted(t,origin,side='right')-1)
                seg=int(np.searchsorted(starts,i,side='right')-1)
                start=max(starts[seg],int(np.searchsorted(t,origin-361*NS,side='left'))-1)
                end=min(ends[seg],int(np.searchsorted(t,origin+666*NS,side='right')))
                ti=t[start:end]
                final=np.r_[ti[1:]!=ti[:-1],True]
                tape=ti[final],b[start:end][final]/10,a[start:end][final]/10
                _prefix_checks(check,o,tape)
                side=1 if o.position_frac<=.5 else -1
                edge=o.lower if side==1 else o.upper
                snap=lambda v: round(float(np.rint(v/.1))*.1,8)
                guard=round(snap(edge)-side*.1,8)
                stop=snap(edge-side*.1*o.width)
                stop=min(guard,stop) if side==1 else max(guard,stop)
                order=Order(side,snap(edge+side*.15*o.width),0. if row.mode=='touch' else max(.1,snap(.12*o.width)),
                            snap(edge+side*row.target_fraction*o.width),stop,max(.5,o.width*.25),540)
                check('scenario_contract',np.isclose([row.side,row.entry_level,row.confirm,row.target_px,row.stop_px,row.risk],
                      [side,order.trigger,order.confirmation,order.target,stop,order.risk],rtol=0,atol=1e-9))
                for name,activation,trail,be,age in cfg['management']:
                    plan=Stop(0.,0.,activation,trail,np.nan if be is None else be,age)
                    y=replay(tape,origin,order,plan,latency_ns=int(row.latency)*1_000_000)
                    key=dict(world=world,date=date,origin=origin,name=name)
                    actual=int(getattr(row,'status_'+name))
                    check('order_status',STATUS[actual]==y['status'],key)
                    if actual!=2:
                        check('exit_reason',EXIT_REASONS[int(getattr(row,'reason_'+name))]==y['reason'],key)
                    if 'entry_offset_ns' in y:
                        check('entry_time_price',[row.entry_offset==y['entry_offset_ns'],abs(row.entry_price-y['entry_price'])<1e-9],key)
                    if y['status']=='COMPLETE':
                        for col,k in [('exit_px_','exit_price'),('net_','net'),('mae_','mae'),('dd_','giveback')]:
                            check('exit_finance',abs(getattr(row,col+name)-y[k])<1e-8,key)
                        check('exit_stamp',getattr(row,'exit_off_'+name)==y['exit_offset_ns'],key)
                        if name!='hard':
                            check('amendment',getattr(row,'activation_off_'+name)==y['activation_offset_ns'],key)
                    elif y['status']!='UNKNOWN':
                        check('idle_net',getattr(row,'net_'+name)==0,key)
                    else:
                        check('censored_cash',np.isnan(getattr(row,'net_'+name)),key)
                rows.append([date,world,origin,int(row.latency),row.mode,float(row.target_fraction)])
    report={**check.record(),'rows':rows}
    out.mkdir(parents=True,exist_ok=False)
    (out/'independent_null_audit.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--dates',nargs='+',default=['2025-10-01','2025-10-02'])
    args=parser.parse_args()
    r=verify(args.study,args.out,args.dates)
    print(json.dumps({k:v for k,v in r.items() if k!='rows'},indent=2))
    raise SystemExit(r['status']!='PASS')
