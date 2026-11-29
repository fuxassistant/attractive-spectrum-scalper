"""Blind observed order-book and trade history for a limit still working after fifteen seconds."""
import argparse
from datetime import datetime,timezone
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from experiments.sixhour_flow.features import trades_source
from .passive import DAYS,DEST,NS,tape
from .pending import QDIR
from .paths import BASE

ROOT=DEST/'pending'/'visual'


def run(reveal):
    if reveal and not (ROOT/'seal.txt').exists():raise RuntimeError('First seal the blind notes')
    if reveal and not (ROOT/'opened.txt').exists():(ROOT/'opened.txt').write_text(datetime.now(timezone.utc).isoformat())
    info=json.loads((DEST/'protocol.json').read_text());train=pd.read_parquet(BASE/'predictions.parquet').query("model=='geometry' and split=='train'").prob
    rng=np.random.default_rng(291128);prefix=[];future=[];folder=ROOT/('outcome' if reveal else 'prefix');folder.mkdir(parents=True,exist_ok=True)
    for j,wk in enumerate(info['historical_weeks']):
        dates=[day for day in info['pilot'] if wk<=day<(pd.Timestamp(wk)+pd.Timedelta(days=7)).strftime('%Y-%m-%d')]
        choices=pd.concat([pd.read_parquet(QDIR/(d+'.parquet')) for d in dates],ignore_index=True)
        z=choices[choices.eligible&choices.prob.ge(train.quantile(.25))&choices.method_depth.eq(0)].sort_values('id');r=z.iloc[rng.integers(len(z))]
        native=pd.read_parquet(DAYS/(r.day+'.parquet'));long=native[(native.id==r.id)&native.depth.eq(0)&native.ttl.eq(60)].iloc[0]
        cid='w0'+str(j+1);now=int(r.decision_ns);left=int(r.signal-45*NS);right=now
        if reveal:right=min(now+360*NS,max(r.cancel_end,r.keep_end,r.cross_end,now+65*NS))
        raw,t,b,a,seg=tape(r.day);st=np.r_[left,t[(t>left)&(t<right)],right];ix=t.searchsorted(st,'right')-1
        ok=(ix>=0)&(seg[ix]==seg[t.searchsorted(now,'right')-1]);bid=np.where(ok,b[ix]/10.,np.nan);ask=np.where(ok,a[ix]/10.,np.nan)
        x=(st-now)/NS;tr=pd.read_parquet(trades_source(r.day));tr=tr[(tr.ts_recv>left)&(tr.ts_recv<=right)]
        bins=np.arange(np.floor(x[0]),np.ceil(x[-1])+1.001,1.);tr_x=(tr.ts_recv-now)/NS
        vfirst,_=np.histogram(tr_x,bins,weights=tr['size']*tr.side.eq(66));vsell,_=np.histogram(tr_x,bins,weights=tr['size']*tr.side.eq(65))
        fg,(ax,fl,sp)=plt.subplots(3,1,figsize=(9.6,6.3),sharex=True,gridspec_kw={'height_ratios':[4,1.05,.8]})
        ax.fill_between(x,bid,ask,color='#5692a2',alpha=.2,label='bid–ask');ax.plot(x,(bid+ask)/2,c='#294954',lw=1,label='midpoint')
        ax.axhspan(long.center-.5,long.center+.5,color='#8e6baa',alpha=.16,label='исходная цель');ax.axhline(r.limit,c='#b36430',ls='--',label='работающий лимит')
        t0=(r.signal-now)/NS;ax.axvline(t0,ls=':',c='#b36430',lw=.9,label='сигнал 4→2')
        if reveal:
            if long['fill']>=0 and long['fill']<=right:ax.scatter((long['fill']-now)/NS,r.limit,marker='D',s=40,color='#8f4819',label='FIFO при сохранении')
            if getattr(r,'cross_time',-1)>=0 and r.cross_time<=right:ax.scatter((r.cross_time-now)/NS,r.cross_price,marker='x',s=44,color='#2c7e71',label='рыночный вход после отмены')
        fl.bar(bins[:-1]+.5,vfirst,color='#408b7c',width=.85,label='агрессивные покупки');fl.bar(bins[:-1]+.5,-vsell,color='#a95e51',width=.85,label='агрессивные продажи')
        sp.plot(x,ask-bid,color='#85637c',lw=.85);fl.axhline(0,c='#999',lw=.4)
        for panel in (ax,fl,sp):panel.axvline(0,c='#333',lw=.8);panel.grid(alpha=.15)
        ax.set_title(f"{cid}   {r.day}   {'BUY' if r.side>0 else 'SELL'}   {pd.to_datetime(now,utc=True):%H:%M:%S} UTC   впереди при постановке {int(r.level_ahead_at_placement)}",loc='left')
        ax.set_ylabel('USD / унция');fl.set_ylabel('Контракты / с');sp.set_ylabel('Спред');sp.set_xlabel('Секунды от решения по лимиту после 15 с в очереди')
        ax.legend(fontsize=7,ncol=3,loc='best');fl.legend(fontsize=7,ncol=2);fg.tight_layout();path=folder/(cid+'.png');fg.savefig(path,dpi=115);plt.close(fg)
        prefix.append(dict(case_id=cid,id=r.id,day=r.day,side='LONG' if r.side>0 else 'SHORT',decision_second=int(now//NS%86400),artifact=str(path)))
        future.append(dict(case_id=cid,status_keep=r.keep_status,keep=r.keep,status_cross=r.cross_status,cross=r.cross,cancel=r.cancel,
            seconds_to_kept_fill=(long['fill']-now)/NS if long['fill']>=0 else None,proof=long.proof,limit=r.limit,
            cross_price=r.get('cross_price',None),center=long.center,side=int(r.side),keep_end=(r.keep_end-now)/NS,cross_end=(r.cross_end-now)/NS))
    (ROOT/('selection.json' if reveal else 'prefix_cases.json')).write_text(json.dumps(future if reveal else {'cases':prefix},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reveal',action='store_true');run(p.parse_args().reveal)
