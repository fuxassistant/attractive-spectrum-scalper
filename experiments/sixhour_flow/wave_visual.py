"""Blind charts from actual first touches in the same four independently sampled weeks."""
import argparse
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.brick_risk_player.build import tape
from .features import OUT,NS,market_folder
from .first_waves import WAVES

VIS=OUT/'wave_visual'
INPUTS=['uid','date','phase','kind','outward','center','mid','decision_ns','toward','spread','unit','initial','r50_retreat_change','r50_last_retreat','r50_reach_change']
PHASE={'London':'Лондон','Overlap':'Перекрытие Лондона и Нью-Йорка','NY':'Нью-Йорк'}


def select():
    index=json.loads((OUT/'edge_visual'/'case_index.json').read_text(encoding='utf8'));rng=np.random.default_rng(650123);chosen=[]
    for j,src in enumerate(index):
        start,end=src['week'].split('/');parts=[]
        for p in sorted(WAVES.glob('*.parquet')):
            if start<=p.stem<=end and 'r50_retreat_change' in pq.ParquetFile(p).schema.names:
                parts.append(pd.read_parquet(p,columns=INPUTS))
        z=pd.concat(parts,ignore_index=True).query("kind=='edge' and initial==0 and toward!=0").dropna(subset=['r50_retreat_change'])
        subset=z[z.r50_retreat_change<=-1+1e-7] if j%2==0 else z[z.r50_retreat_change>=1-1e-7]
        if not len(subset):subset=z
        g=subset.sort_values('decision_ns');r=g.iloc[int(rng.integers(len(g)))].to_dict();r.update(case_id=f'wave{j+1}',week=src['week']);chosen.append(r)
    return pd.DataFrame(chosen)


def draw(r,reveal):
    now=int(r.decision_ns);ct=r.center;dr=r.toward;data=market_folder(r.date);_,t,b,a,seg=tape(r.date)
    cur=np.searchsorted(t,now,'right')-1;sg=seg[cur];br=pd.read_parquet(data/'bricks.parquet',columns=['sc','t','px','di','seg'])
    bl=br[(br.sc==50)&br.t.ge(now-1800*NS)&br.t.lt(now)].copy();second=pd.read_parquet(data/'seconds.parquet',columns=['t','bid','ask','seg'])
    st=second.t.searchsorted(now,'right')-1;group=second.seg.iat[st]
    # Only the contiguous current epoch enters wave measurements or the display.
    bad=bl.index[bl.seg!=group]
    if len(bad):bl=bl.loc[bl.index>bad[-1]]
    turns=np.flatnonzero(np.diff(bl.di.to_numpy())!=0);piv=bl.iloc[turns];stop=now;receipt=None
    if reveal:
        full=pd.read_parquet(WAVES/(r.date+'.parquet'));receipt=full[full.uid==r.uid].iloc[0]
        stop=min(int(receipt.deadline+NS//5),max(int(receipt.real_pass_end),int(receipt.real_reflect_end),now+10*NS)+3*NS)
    fig,axes=plt.subplots(2,1,figsize=(9.1,6.3),height_ratios=[1.13,1],layout='constrained')
    colors=('#35705e','#aa675b');ax=axes[0]
    hist=second[(second.t>=now-1200*NS)&(second.t<now)&(second.seg==group)];ym=(hist.bid+hist.ask)/2
    ax.plot((hist.t-now)/(60*NS),ym,color='#7897a6',lw=.75,label='mid на секундной сетке')
    piv=piv[piv.t>=now-1200*NS]
    ax.plot((piv.t-now)/(60*NS),piv.px,color='#494670',lw=.95,marker='o',ms=2,label='завершённые волны Renko 0.50')
    for axis in axes:
        axis.axhline(ct,color='#8b6227',lw=1.2,label='экстремум прошлой сессии')
        axis.axhspan(ct-.75,ct+.75,color='#dcb978',alpha=.19)
    ax.scatter(0,r.mid,s=24,marker='D',color='#242327',zorder=4)
    ax.set_title(f'{r.date}   {PHASE[r.phase]}   {pd.Timestamp(now,tz="UTC"):%H:%M:%S} UTC',fontsize=12,loc='left')
    ax.legend(loc='best',ncol=2,fontsize=8);ax.set_xlabel('Минуты до первого касания');ax.set_ylabel('GC, USD/oz')
    ax=axes[1];take=(t>=now-45*NS)&(t<=stop)&(seg==sg)
    x=(t[take]-now)/NS;bb=b[take]/10.;aa=a[take]/10.
    ax.fill_between(x,bb,aa,color='#a6bcc7',alpha=.55,step='post',label='bid–ask');ax.step(x,(bb+aa)/2,where='post',color='#315774',lw=.9,label='нативный mid')
    for d,cl,k in ((1,colors[0],'проход'),(-1,colors[1],'отражение')):ax.axhline(ct+d*dr*2,color=cl,ls='--',lw=1,label=k)
    ax.axvline(0,lw=.8,color='#222');ax.scatter(0,r.mid,s=22,color='#222',marker='D',zorder=4)
    ax.legend(loc='best',ncol=3,fontsize=8);ax.set_xlabel('Секунды от решения');ax.set_ylabel('GC, USD/oz')
    typ='верхняя' if r.outward==1 else 'нижняя';direction='снизу' if dr==1 else 'сверху'
    change=r.r50_retreat_change*.5;prev=(r.r50_last_retreat-r.r50_retreat_change)*.5;latest=r.r50_last_retreat*.5
    ax.set_title(f'{typ.capitalize()} граница {ct:.2f}, подход {direction}. Завершённые откаты {prev:.2f} → {latest:.2f} USD.',fontsize=11,loc='left')
    if reveal:
        tags={-1:'отражение',0:'истечение часов',1:'проход'};res=tags.get(receipt.real_class,'неизвестен')
        fig.suptitle(f'{r.case_id} · исход по mid — {res}. Выплаты за проход {receipt.real_pass:+.2f}, за отражение {receipt.real_reflect:+.2f} USD/oz.',fontsize=11,ha='left',x=.06)
    for ax in axes:ax.grid(axis='y',alpha=.14)
    dest=VIS/('outcome' if reveal else 'prefix');dest.mkdir(parents=True,exist_ok=True);fig.savefig(dest/(r.case_id+'.png'),dpi=130);plt.close(fig)


def run(reveal=False):
    VIS.mkdir(exist_ok=True)
    if reveal:
        assert (VIS/'blind_review.json').is_file();cases=pd.read_json(VIS/'case_index.json',convert_dates=False)
    else:
        cases=select();cases.to_json(VIS/'case_index.json',orient='records',indent=2)
        (VIS/'prefix_cases.json').write_text(json.dumps({'case_ids':cases.case_id.tolist()}),encoding='utf8')
    for r in cases.itertuples():draw(r,reveal)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reveal',action='store_true');run(p.parse_args().reveal)
