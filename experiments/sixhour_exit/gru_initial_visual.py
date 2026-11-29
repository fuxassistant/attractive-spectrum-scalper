"""Blind decision at an observed five-second breach of the older rear zone."""
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .gru_initial import ROOT,BASE,NS,tape,index_at

VIS=ROOT/'visual'


def plot(reveal):
    VIS.mkdir(exist_ok=True)
    if reveal:assert hashlib.sha256((VIS/'blind.json').read_bytes()).hexdigest()==(VIS/'seal.txt').read_text().strip()
    f=pd.read_parquet(ROOT/'paths.parquet').merge(pd.read_parquet(BASE/'paths.parquet',columns=['entry','entry_px','parent_exit']),on='entry',validate='one_to_one')
    f['week']=pd.to_datetime(f.day).dt.to_period('W-SUN').astype(str)
    rng=np.random.default_rng(29110626);fig,axs=plt.subplots(2,2,figsize=(12,7.2));rows=[]
    for idx,(lo,hi,side) in enumerate([('0000','2026-03-31',1),('2026-04-01','2026-05-31',-1),('2026-06-01','2026-09-01',1),('2026-09-02','9999',-1)]):
        candidates=f[f.day.between(lo,hi)&f.side.eq(side)&f.real5_why.eq(2)]
        w=rng.choice(sorted(candidates.week.unique()));g=candidates[candidates.week.eq(w)].sort_values('entry');r=g.iloc[rng.integers(len(g))]
        raw,t,b,a,seg=tape(r.day);now=int(r.real5_signal);native=index_at(raw,t,seg,now);px=b if side>0 else a
        end=int(max(now,r.parent_exit)) if reveal else now
        start=max(t[0],min(now-6*60*NS,r.entry-30*NS));tt=np.r_[start,t[(t>start)&(t<end)],end];ii=t.searchsorted(tt,'right')-1
        # Draw the actually quoted price, downsampled only for display.
        x=(tt-now)/60e9;y=np.where((ii>=0)&(seg[ii]==seg[native]),px[ii]/10.,np.nan)
        width=max(1,len(x)//5000);ax=axs.flat[idx];ax.plot(x[::width],y[::width],c='#224b68',lw=.85)
        rear=r.entry_px-side*r.rear_risk;ax.axhspan(min(rear,rear+side),max(rear,rear+side),color='#63a091',alpha=.25)
        ax.axhline(r.entry_px,color='#a56d42',ls='--',lw=.9);ax.axvline(0,color='#653d87',lw=.9)
        ax.scatter((r.entry-now)/60e9,r.entry_px,s=50,c='#98501b',marker='^' if side>0 else 'v',label='Исполненный вход')
        row=dict(case=int(idx+1),day=r.day,side=side,entry=int(r.entry),decision=now,prior_g=r.scale,rear_edge=rear)
        if reveal:
            if r.parent_exit>=0:ax.scatter((r.parent_exit-now)/60e9,r.entry_px+side*r.parent,marker='x',s=50,c='#112d2d',label='Штатный выход')
            ax.scatter(.1/60,r.entry_px+side*r.real5,marker='o',s=38,c='#c8455d',label='Закрытие через 100 мс')
            row.update(close=r.real5,hold=r.parent,minutes_to_parent=(r.parent_exit-now)/60e9 if r.parent_exit>=0 else None)
        ax.grid(alpha=.2);ax.legend(fontsize=8);ax.set_xlabel('Минуты от подтверждения пробоя');ax.set_ylabel('GC, USD/oz')
        ax.set_title(f"{idx+1} · {r.day} · {'LONG' if side==1 else 'SHORT'} · g {r.scale:.2f}",fontsize=11,loc='left')
        rows.append(row)
    fig.suptitle('Дальний край задней зоны после пяти секунд за границей',fontsize=16)
    fig.tight_layout();kind='revealed' if reveal else 'prefix';fig.savefig(VIS/(kind+'.png'),dpi=118);plt.close(fig)
    (VIS/(kind+'.json')).write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--reveal',action='store_true');plot(ap.parse_args().reveal)
