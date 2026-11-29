"""Anonymous prefix then paired execution reveal for four random weeks of replacement-zone decisions."""
import argparse
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .migration import DEST,BASE,NS,LAT,tape

VIS=DEST/'visual'


def run(reveal):
    if reveal and not (VIS/'seal.txt').exists():raise RuntimeError('A sealed blind review is required')
    f=pd.read_parquet(DEST/'paths.parquet').query("scenario=='native100'")
    cut=f[f.split=='train'].prob.quantile(.25)
    q=f[(f.split=='test')&f.prob.ge(cut)&f.published.ge(0)].copy();q['week']=pd.to_datetime(q.day).dt.to_period('W-SUN').astype(str)
    rng=np.random.default_rng(11302026);weeks=rng.choice(np.sort(q.week.unique()),4,replace=False)
    cases=[];receipt=[]
    for k,week in enumerate(weeks):
        s=q[q.week==week].sort_values('id');r=s.iloc[rng.integers(len(s))];cid='m0'+str(k+1)
        raw,t,b,a,seg=tape(r.day);j=t.searchsorted(r.published,'right')-1
        left=max(r.published-180*NS,r.signal-15*NS)
        right=r.published if not reveal else np.minimum(max(r.close_end,r.old_end,r.either_end),r.published+600*NS)
        ts=np.r_[left,t[(t>left)&(t<right)],right];ix=t.searchsorted(ts,'right')-1
        xx=(ts-r.published)/NS;mid=(a[ix]+b[ix])/20.;bad=seg[ix]!=seg[j];mid[bad]=np.nan
        liq=np.where(bad,np.nan,(b[ix] if r.side>0 else a[ix])/10.)
        fig,(ax,sx)=plt.subplots(2,1,figsize=(9,5),sharex=True,gridspec_kw={'height_ratios':[3.7,1]})
        ax.axhspan(r.old_center-.5,r.old_center+.5,color='#697bb7',alpha=.15,label='исходная цель')
        ax.axhspan(r.new_center-.5,r.new_center+.5,color='#bf7953',alpha=.2,label='новая зона, известна в нуле')
        ax.plot(xx,mid,lw=1.2,color='#435962',label='mid');ax.plot(xx,liq,lw=.7,color='#859193',label='цена закрытия исходной')
        ax.axhline(r.old_px-r.side*4,color='#b24932',ls=':',lw=.8,label='исходная защита')
        ax.axvline(0,color='k',lw=.8);ax.axvspan(-30,0,color='#d9cda1',alpha=.2)
        entry=(r.signal+LAT-r.published)/NS
        if left<=r.signal+LAT:ax.scatter(entry,r.old_px,color='#80567d',marker='^' if r.side==1 else 'v',s=40,label='первый вход',zorder=6)
        if reveal and r.confirmation>=0 and r.confirmation<=right:
            ci=t.searchsorted(r.confirmation,'right')-1;ax.scatter((r.confirmation-r.published)/NS,(b[ci]+a[ci])/20.,color='#1c6b3b',marker='^' if r.direction>0 else 'v',s=50,label='подтверждение')
        if reveal and r.old_end>=0 and r.old_end<=right:ax.scatter((r.old_end-r.published)/NS,r.old_px+r.side*r.old,marker='s',s=30,color='#596d9d',label='выход исходной')
        ax.set_title(f"{cid}   {r.day}   {'LONG' if r.side>0 else 'SHORT'}   вход {r.old_px:.1f}   {pd.to_datetime(r.published,utc=True):%H:%M:%S} UTC",loc='left');ax.grid(alpha=.18);ax.set_ylabel('USD / унция');ax.legend(fontsize=7,loc='best',ncol=3)
        sx.plot(xx,np.where(bad,np.nan,(a[ix]-b[ix])/10.),lw=.8,color='#806285');sx.axvline(0,color='k',lw=.8);sx.grid(alpha=.2);sx.set_ylabel('Спред, USD');sx.set_xlabel('Секунды от публикации новой зоны');fig.tight_layout()
        folder=VIS/('outcome' if reveal else 'prefix');folder.mkdir(parents=True,exist_ok=True);path=folder/(cid+'.png');fig.savefig(path,dpi=105);plt.close(fig)
        cases.append(dict(case_id=cid,decision_second=int((r.published//NS)%86400),side='LONG' if r.side==1 else 'SHORT',artifact=str(path)))
        receipt.append(dict(case_id=cid,id=r.id,old_price=r.old_px,old_center=r.old_center,new_center=r.new_center,gap=r.separation,
            old=r.old,old_status=int(r.old_status),close=r.close,monitor=r.monitor,either=r.either,runner=r.runner,direction=int(r.direction),
            released=(r.monitor_end-r.published)/NS,child_end=(r.either_end-r.published)/NS,old_end=(r.old_end-r.published)/NS,
            target=r.target,modal=int(r.modal_seconds),near=int(r.near_seconds),no_next=bool(r.no_next)))
    if reveal:(VIS/'selection.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')
    else:(VIS/'prefix_cases.json').write_text(json.dumps({'cases':cases},indent=2),encoding='utf8')


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--reveal',action='store_true');run(a.parse_args().reveal)
