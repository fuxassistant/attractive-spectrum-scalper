"""Four preselected weeks, one blind limit-order choice from each, then reveal a native price path."""
import argparse
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .passive import DEST,DAYS,LAT,NS,tape
from .paths import BASE

VIS=DEST/'visual'


def run(reveal):
    if reveal and not (VIS/'seal.txt').exists():raise RuntimeError('Blind phase missing')
    info=json.loads((DEST/'protocol.json').read_text());data=pd.concat([pd.read_parquet(DAYS/(p+'.parquet')) for p in info['pilot']]);
    train=pd.read_parquet(BASE/'predictions.parquet').query("model=='geometry' and split=='train'").prob;data=data[(data.prob>=train.quantile(.25))&data.depth.eq(0)&data.ttl.eq(15)]
    rng=np.random.default_rng(20261201);cases=[];futures=[]
    for k,w in enumerate(info['historical_weeks']):
        start=pd.Timestamp(w);stop=(start+pd.Timedelta(days=7)).strftime('%Y-%m-%d');eligible=data[data.day.ge(w)&data.day.lt(stop)].sort_values('id');r=eligible.iloc[rng.integers(len(eligible))];cid=f'p0{k+1}'
        raw,t,b,a,seg=tape(r.day);left=r.signal-180*NS;right=r.signal
        if reveal:right=min(r.signal+240*NS,max(r.market_end,r.end,r.cancel_effective,r.signal+30*NS))
        stamps=np.r_[left,t[(t>left)&(t<right)],right];ix=t.searchsorted(stamps,'right')-1;diff=(stamps-r.signal)/NS;valid=seg[ix]==seg[t.searchsorted(r.signal,'right')-1]
        bid=np.where(valid,b[ix]/10.,np.nan);ask=np.where(valid,a[ix]/10.,np.nan)
        fig,(ax,sx)=plt.subplots(2,1,figsize=(8.8,4.8),sharex=True,gridspec_kw={'height_ratios':[3.7,1]})
        ax.fill_between(diff,bid,ask,color='#7ea0ad',alpha=.2,label='bid–ask');ax.plot(diff,(bid+ask)/2,lw=.9,color='#294954',label='midpoint')
        ax.axhspan(r.center-.5,r.center+.5,color='#795e9f',alpha=.16,label='целевая зона');ax.axhline(r.limit,color='#be6c38',lw=.9,ls='--',label='предложенный лимит')
        ax.axvline(0,lw=.8,color='#555');ax.set_title(f"{cid}   {r.day}   {'BUY' if r.side>0 else 'SELL'}   {pd.to_datetime(r.signal,utc=True):%H:%M:%S} UTC   лимит {r.limit:.1f}   TTL 15 с",loc='left',fontsize=10.5)
        if reveal:
            left_work=(r.arrival-r.signal)/NS;right_work=((r.fill if r.fill>=0 else r.end)-r.signal)/NS
            if right_work>=left_work:ax.plot([left_work,right_work],[r.limit,r.limit],c='#bc5c25',lw=3,label='приказ на бирже')
            if r.fill>=0:ax.scatter((r.fill-r.signal)/NS,r.limit,s=45,c='#91331c',marker='^' if r.side>0 else 'v',label='подтверждённый fill',zorder=5)
            if r.fill>=0 and r.end>=0 and r.end<=right:ax.scatter((r.end-r.signal)/NS,r.limit+r.side*r.pnl,c='#126a52',s=34,marker='s',label='выход лимитной',zorder=5)
        ax.legend(fontsize=7,ncol=3);ax.set_ylabel('USD / унция');ax.grid(alpha=.16)
        sx.plot(diff,ask-bid,color='#826477',lw=.75);sx.grid(alpha=.16);sx.axvline(0,c='#555',lw=.8);sx.set_ylabel('Спред, USD');sx.set_xlabel('Секунды относительно исходного сигнала 4→2')
        fig.tight_layout();folder=VIS/('outcome' if reveal else 'prefix');folder.mkdir(parents=True,exist_ok=True);path=folder/(cid+'.png');fig.savefig(path,dpi=115);plt.close(fig)
        cases.append(dict(case_id=cid,side='LONG' if r.side>0 else 'SHORT',decision_second=int(r.signal//NS%86400),artifact=str(path)))
        futures.append(dict(case_id=cid,id=r.id,day=r.day,side=int(r.side),depth=float(r.depth),ttl=int(r.ttl),limit=r.limit,market=r.market,market_entry=r.market_entry,
            market_end=(r.market_end-r.signal)/NS,status=r.status,proof=r.proof,ahead=int(r.ahead),passive=r.pnl,
            wait=(r.fill-r.arrival)/NS if r.fill>=0 else None,exit_status=int(r.exit_status),life=(r.end-r.signal)/NS,market_status=int(r.market_status)))
    if reveal:(VIS/'selection.json').write_text(json.dumps(futures,indent=2),encoding='utf8')
    else:(VIS/'prefix_cases.json').write_text(json.dumps({'cases':cases},indent=2),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reveal',action='store_true');run(p.parse_args().reveal)
