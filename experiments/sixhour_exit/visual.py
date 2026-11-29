"""Create a shuffled, outcome-masked case pack, then reveal only after the blind file is sealed."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .paths import OUT, BASE, NS, LAT, tape, index_at

VIS=OUT/'visual'
SEED=11292026


def choose():
    f=pd.read_parquet(OUT/'paths.parquet').query("cap==4 and split=='test' and contact>=0 and gain>0 and distance>=0")
    cutoff=pd.read_parquet(BASE/'predictions.parquet').query("model=='geometry' and split=='train'").prob.quantile(.25)
    f=f[f.prob.ge(cutoff)].dropna(subset=['next','trail','close']).copy()
    f['delta']=f.next-f.close
    f['week']=pd.to_datetime(f.day).dt.to_period('W-SUN').astype(str)
    p=pd.read_parquet(OUT/'predictions.parquet').query("cap==4 and cadence=='weekly' and variant=='full' and split=='test'")
    f=f.merge(p[['id','pred_next','pred_trail']],on='id',validate='one_to_one')
    f['pred']=f[['pred_next','pred_trail']].max(axis=1)
    # Four independently seeded market weeks, then two explicit opposing cases on days not already used.
    rng=np.random.default_rng(SEED)
    weeks=rng.choice(np.sort(f.week.unique()),4,replace=False)
    records=[]
    for week in weeks:
        g=f[f.week==week].sort_values('id'); records.append((g.iloc[rng.integers(len(g))],'seeded_week'))
    excluded={r.day for r,_ in records}
    for tag,mask,asc in [('held_lost',f.pred.gt(0),True),('closed_missed',f.pred.le(0),False)]:
        g=f.loc[mask&~f.day.isin(excluded)].sort_values(['delta','id'],ascending=[asc,True])
        if g.empty: g=f.loc[~f.day.isin(excluded)].sort_values('delta',ascending=asc)
        r=g.iloc[0];records.append((r,tag));excluded.add(r.day)
    return [(f'c{k+1:02d}',*records[j]) for k,j in enumerate(rng.permutation(len(records)))]


def draw(cid,r,reveal):
    raw,t,b,a,seg=tape(r.day)
    j=index_at(raw,t,seg,r.contact)
    floor_px=r.entry_px+r.side*max(.5*r.gain,r.gain-r.gap)
    left=max(t[0],r.contact-300*NS)
    right=max(r.close_end,r.trail_end,r.next_end) if reveal else r.contact
    # Include a quote exactly at both display boundaries and show missing segments distinctly.
    times=np.r_[left,t[(t>left)&(t<right)],right]
    ix=np.searchsorted(t,times,'right')-1
    good=(seg[ix]==seg[j])&(ix>=0)
    xx=(times-r.contact)/NS
    liq=np.where(good,(b[ix] if r.side>0 else a[ix])/10.,np.nan)
    spreads=np.where(good,(a[ix]-b[ix])/10.,np.nan)
    fig,(ax,sx)=plt.subplots(2,1,figsize=(9,5),sharex=True,gridspec_kw={'height_ratios':[3.6,1]})
    ax.axhspan(r.center-.5,r.center+.5,color='#84509b',alpha=.12,label='исходный POI')
    ax.plot(xx,liq,color='#223c52',lw=.85,label='цена закрытия GC')
    ax.axhline(r.target,lw=.9,color='#157954',ls='--',label='край следующего POI')
    ax.axhline(floor_px,lw=.9,color='#aa5527',ls=':',label='первая защита')
    ax.axvline(0,lw=.9,color='#72599b'); ax.scatter(0,r.decision_mark,c='#72599b',zorder=5,s=22)
    if r.signal+LAT>=left:
        ax.scatter((r.signal+LAT-r.contact)/NS,r.entry_px,marker='^' if r.side>0 else 'v',color='#be7b06',s=47,zorder=6,label='вход')
    if reveal:
        for arm,mark,color in [('next','s','#157954'),('trail','x','#aa5527')]:
            ax.scatter((r[arm+'_end']-r.contact)/NS,r.entry_px+r.side*r[arm],marker=mark,color=color,s=48,label=arm+' выход',zorder=7)
    ax.set_title(f"{cid}   {r.day}   {'LONG' if r.side>0 else 'SHORT'}   {pd.to_datetime(r.contact,utc=True):%H:%M:%S} UTC   |   вход {r.entry_px:.1f}   защита {floor_px:.2f}",loc='left',fontsize=11)
    ax.set_ylabel('USD / унция');ax.legend(fontsize=8,ncol=3,loc='best');ax.grid(alpha=.18)
    sx.plot(xx,spreads,color='#8b6078',lw=.8);sx.axvline(0,lw=.9,color='#72599b');sx.grid(alpha=.17)
    sx.set_ylabel('Спред, USD');sx.set_xlabel('Секунды от наблюдаемого возврата в исходную зону');fig.tight_layout()
    directory=VIS/('outcome' if reveal else 'prefix');directory.mkdir(exist_ok=True,parents=True)
    path=directory/(cid+'.png');fig.savefig(path,dpi=110);plt.close(fig)
    return path


def run(reveal):
    if reveal and not (VIS/'seal.txt').exists(): raise RuntimeError('Blind pack has not yet been sealed')
    ids=[];selection=[]
    for cid,r,tag in choose():
        path=draw(cid,r,reveal)
        ids.append(dict(case_id=cid,side='LONG' if r.side>0 else 'SHORT',decision_second=int((r.contact//NS)%86400),artifact=str(path)))
        selection.append(dict(case_id=cid,source=tag,market_id=r.id,week=r.week,side=int(r.side),day=r.day,
            gain=r.gain,floor=r.entry_px+r.side*max(.5*r.gain,r.gain-r.gap),entry=r.entry_px,current=r.decision_mark,target=r.target,
            close=r.close,trail=r.trail,next=r.next,next_reason=int(r.next_reason),trail_reason=int(r.trail_reason),
            decision_ns=int(r.contact),entry_ns=int(r.signal+LAT),close_ns=int(r.close_end),next_ns=int(r.next_end),trail_ns=int(r.trail_end),
            next_s=(r.next_end-r.contact)/NS,trail_s=(r.trail_end-r.contact)/NS,weekly_next=r.pred_next,weekly_trail=r.pred_trail))
    if reveal:
        (VIS/'selection.json').write_text(json.dumps(selection,indent=2,ensure_ascii=False),encoding='utf8')
    else:
        (VIS/'prefix_cases.json').write_text(json.dumps({'cases':ids},indent=2,ensure_ascii=False),encoding='utf8')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--reveal',action='store_true');run(ap.parse_args().reveal)
