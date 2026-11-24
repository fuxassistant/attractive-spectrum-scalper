"""Native M1 geometry, next-open trading and standing-order interval audit on early spot years."""
import argparse
import csv
from io import TextIOWrapper
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from .verify import Checks, _sha


def walls(history,tilted):
    h=len(history)//2; base=history[:h,3]
    slope=(np.median(base[h//2:])-np.median(base[:h//2]))/(h/2) if tilted else 0.
    slope=float(np.clip(slope,-1.5*np.ptp(base)/h,1.5*np.ptp(base)/h))
    return np.percentile(base-slope*np.arange(h),[10,90])+slope*(len(history)-1)


def amend(stop,mark,peak,activation,distance,risk,fee):
    if activation>=0 and peak-fee>=activation*risk:
        proposed=peak-distance*risk
        if stop<proposed<mark:return proposed
    return stop


def closed_trade(future,entry,side,sl,tp,hold,activation,distance,risk,fee):
    paid=future[entry,0];stop=(sl-paid)*side;target=(tp-paid)*side
    peak=mae=dd=0.;pending=False;amends=0
    for i,bar in enumerate(future[entry:entry+hold+1]):
        if np.isnan(bar[0]):break
        op=side*(bar[0]-paid);peak=max(peak,op);mae=max(mae,-op);dd=max(dd,peak-op)
        if pending or i==hold:return [1,op,mae,dd,entry,i,side,amends]
        last=side*(bar[3]-paid);peak=max(peak,last);mae=max(mae,-last);dd=max(dd,peak-last)
        pending=last<=stop or last>=target
        if not pending:
            proposed=amend(stop,last,peak,activation,distance,risk,fee)
            amends+=int(proposed>stop);stop=proposed
    return [2,np.nan,np.nan,np.nan,entry,np.nan,side,np.nan]


def standing(future,entry,side,sl,tp,hold,activation,distance,risk,fee):
    paid=future[entry,0];stop=(sl-paid)*side;target=(tp-paid)*side;peak=mae=0.
    for i,bar in enumerate(future[entry:entry+hold+1]):
        if np.isnan(bar[0]):break
        op,hi,lo,cl=(bar[:4]-paid)*side;lo,hi=min(lo,hi),max(lo,hi)
        if op<=stop or op>=target or i==hold:return [op,op,max(mae,-op),max(mae,-op)]
        fills=[];adverse=[]
        for path in [(op,hi,lo,cl),(op,lo,hi,cl)]:
            worst=mae
            for px in path:
                if px>=target or px<=stop:
                    fill=target if px>=target else stop
                    fills.append(fill);adverse.append(max(worst,-fill));break
                worst=max(worst,-px)
        if fills:return [min(fills),max(fills),min(adverse),max(adverse)]
        peak=max(peak,op,cl);mae=max(mae,-lo);stop=amend(stop,cl,peak,activation,distance,risk,fee)
    return [np.nan]*4


def prior_orders(future,previous,low,high,tactic,fee):
    z,c,tf,sf,hold,activation,distance=tactic;w=high-low;risk=max(.2,.25*w);orders=[]
    for side,edge in [(1,low),(-1,high)]:
        trigger=edge+side*z*w;prev=previous;row=np.full(12,np.nan);row[6]=side;status=0
        for k,bar in enumerate(future[:2]):
            if np.isnan(bar[0]):status=2;break
            mark=bar[2 if side==1 else 1]
            if side*(prev-trigger)>0 and side*(mark-trigger)<=0 and (not c or side*(bar[3]-trigger)>=c*w):
                if np.isnan(future[k+1,0]):status=2;break
                params=(future,k+1,side,edge-side*sf*w,edge+side*tf*w,int(hold),activation,distance,risk,fee)
                row[:8]=closed_trade(*params);row[8:]=standing(*params);status=None;break
            prev=bar[3]
        if status is not None:
            row[0]=status
            if status==0:row[[1,8,9]]=0.
        orders.append(row)
    near=0 if previous<=(low+high)/2 else 1
    at=np.array([r[4] for r in orders]);known=np.flatnonzero(np.isfinite(at))
    if len(known)==1 or (len(known)==2 and at[0]!=at[1]):both=orders[known[np.argmin(at[known])]]
    else:
        both=np.full(12,np.nan);both[0]=0 if len(known) or all(r[0]!=2 for r in orders) else 2
        if both[0]==0:both[[1,8,9]]=0.
    return np.array([orders[near],orders[1-near],both])


def read_raw(source,first,last,year):
    records={};prior=-1
    with ZipFile(source) as z,z.open('xauusd_m1_full.csv') as stream:
        for row in csv.DictReader(TextIOWrapper(stream,encoding='utf8')):
            stamp,rem=divmod(int(row['timestamp_ms']),60000)
            if stamp>last:break
            if rem or stamp<=prior:raise ValueError('Nonunique/nonmonotone UTC minute in inspected prefix')
            prior=stamp
            if stamp<first or pd.Timestamp(stamp,unit='m').year!=year:continue
            bar=[float(row[name]) for name in ['open','high','low','close','tick_volume']]
            if bar[1]<max(bar[:4]) or bar[2]>min(bar[:4]) or min(bar[:4])<=0 or bar[4]<0:raise ValueError('Unexpected OHLC')
            records[stamp]=bar
    return records


def selected_rows(path,key,indices):
    with ZipFile(path) as z,z.open(key+'.npy') as f:
        ver=np.lib.format.read_magic(f); read_header=np.lib.format.read_array_header_1_0 if ver==(1,0) else np.lib.format.read_array_header_2_0
        shape,fortran,dt=read_header(f)
        if fortran:raise ValueError('No row-major access')
        start=f.tell();size=int(np.prod(shape[1:]))*dt.itemsize;result={}
        for i in indices:
            f.seek(start+int(i)*size);result[i]=np.frombuffer(f.read(size),dtype=dt).reshape(shape[1:])
    return result


def verify(folder,source,out,year=2012):
    if not 2012<=year<2023:raise ValueError('Pre-2023 spot check only')
    cfg=json.loads((folder/'protocol.json').read_text());src=folder/(str(year)+'.npz');c=Checks()
    c('archive_sha',_sha(source)==cfg['storage']);c('train_cutoff',cfg['years'][1]<=2023)
    completed=folder/'complete.json'
    if completed.is_file():c('annual_hash',_sha(src)==json.loads(completed.read_text())[str(year)])
    with np.load(src) as f: minutes=f['minute']
    dt=pd.to_datetime(minutes,unit='m',utc=True);days=dt.normalize();c('unique_utc_clocks',np.diff(minutes)>0)
    c('year_scope',dt.year==year);c('weekdays',dt.weekday<5)
    for d in days.unique():
        t=dt[days==d];c('grid',np.array_equal(t.hour*60+t.minute,np.arange(15,1216,6)))
    ids=np.unique(np.r_[np.arange(18),np.arange(40,200,13),np.arange(201,600,17),np.arange(601,min(len(dt),1800),23)])
    xs=selected_rows(src,'x',ids);ys=selected_rows(src,'y',ids);bars=read_raw(source,minutes[ids[0]]-48,minutes[ids[-1]]+12,year)
    counts=dict(days=len(days.unique()),sampled_anchors=len(ids),raw_read_minutes=len(bars),complete=0,unknown=0,no_fill=0,
                unavailable=0,both_standing_barriers=0,oco_with_same_bar_fill_arms=0,trailed=0)
    for i in ids:
        stamp=minutes[i];history=np.array([bars.get(k,[np.nan]*5) for k in range(stamp-48,stamp)])
        future=np.array([bars.get(k,[np.nan]*5) for k in range(stamp,stamp+12)])
        for s,scale in enumerate(cfg['scales']):
            hist=history[-scale:]
            for a in range(2):
                ok=np.isfinite(hist[:,0]).all();obs=xs[i][s,a];raw=ys[i][s,a]
                if ok:lo,hi=walls(hist,a);ok=hi-lo>=.2
                c('source_admission',ok==np.isfinite(obs[0]))
                if not ok:
                    c('unavailable_known_flat',np.all(raw[:,:,0]==4)&np.all(raw[:,:,[1,8,9]]==0))
                    counts['unavailable']+=len(raw)*3;continue
                c('historical_width',np.isclose(obs[0],hi-lo,atol=1e-5,rtol=1e-5))
                for j,plan in enumerate(cfg['actions']):
                    want=prior_orders(future,hist[-1,3],lo,hi,plan,cfg['fee']);got=raw[j]
                    c('raw_ohlc_parity',np.isclose(got,want,equal_nan=True,atol=5e-5,rtol=1e-5),dict(row=int(i),s=s,tilt=a,tactic=j))
                    for name,code in [('complete',1),('unknown',2),('no_fill',0)]:counts[name]+=int((got[:,0]==code).sum())
                    counts['both_standing_barriers']+=int((got[:,8]<got[:,9]-1e-7).sum());counts['trailed']+=int((got[:,7]>0).sum())
                    counts['oco_with_same_bar_fill_arms']+=int(np.isfinite(got[0,4]) and got[0,4]==got[1,4])
    r={**c.record(),'counts':counts,'source_code_sha':_sha(Path(__file__)),'year':year}
    out.mkdir(parents=True,exist_ok=False);(out/'spot_independent.json').write_text(json.dumps(r,indent=2),encoding='utf8');return r


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('source',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--year',type=int,default=2012);a=p.parse_args();r=verify(a.study,a.source,a.out,a.year);print(json.dumps(r,indent=2));raise SystemExit(r['status']!='PASS')
