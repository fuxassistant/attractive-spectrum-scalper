"""Two mechanically selected phase-map tickets, with the same complete observed execution path."""
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at
from .features import OUT,NS
from .quarter_build import QUARTER,DATA
from .first_waves import WAVES


def choose():
    older=json.loads((OUT/'wave_visual'/'case_index.json').read_text());candidates=[];available=[]
    for day in sorted(e['date'] for e in older):
        p=pd.read_parquet(DATA/(day+'.parquet'),columns=['uid','date','source','kind','phase','decision_ns','toward','width'])
        p=p[(p.source=='sampled')&(p.kind=='edge')&p.phase.isin(['London','NY'])].sort_values(['decision_ns','uid']).drop_duplicates('phase')
        available.append(p)
        if set(p.phase)=={'London','NY'}:candidates=p.to_dict('records');break
    if not candidates:candidates=pd.concat(available).sort_values(['decision_ns','uid']).drop_duplicates('phase').to_dict('records')
    assert len(candidates)==2
    (QUARTER/'phase_case_index.json').write_text(json.dumps(candidates,indent=2),encoding='utf8')


def draw():
    cases=json.loads((QUARTER/'phase_case_index.json').read_text());marks=pd.read_parquet(QUARTER/'frozen_marks.parquet')
    extreme=marks.query("source=='sampled' and origin=='sampled' and split=='test' and supported").sort_values(['net','decision_ns']).iloc[0]
    cases.append({'date':extreme.date,'uid':extreme.uid,'extreme':True})
    fig,axes=plt.subplots(3,1,figsize=(10.5,10.6),layout='constrained');colors=['#35735f','#ae6251'];details=[]
    for ax,r in zip(axes,cases):
        day=r['date'];u=r['uid'];m=marks[(marks.source=='sampled')&(marks.origin=='sampled')&(marks.uid==u)].iloc[0]
        loc=pd.read_parquet(WAVES/(day+'.parquet')).set_index('uid').loc[u];c=loc.center;now=int(m.decision_ns);s=int(m.side)
        contract='Лондон, отражение' if m.phase=='London' else 'Поздний Нью-Йорк, проход';target=c+s*m.width;stop=c-s*m.width
        if r.get('extreme'):contract+=' · худшая летняя сделка'
        if not np.isfinite(m.net):ax.set_title(f'{contract} · исполнение неизвестно');continue
        raw,t,b,a,sg=tape(day);first=index_at(raw,t,sg,now);end=int(now+round(m.duration*NS)+NS//10)
        take=(t>=now-120*NS)&(t<=end)&(sg==sg[first]);times=t[take];price=(b[take] if s==1 else a[take])/10.
        # One-second envelopes retain intrasecond crossings on a long chart; fill markers retain exact timestamps.
        bins=(times-now)//NS;start=np.r_[0,np.flatnonzero(np.diff(bins))+1];last=np.r_[start[1:]-1,len(bins)-1]
        x=(times[last]-now)/(60*NS);ax.fill_between(x,np.minimum.reduceat(price,start),np.maximum.reduceat(price,start),color='#a4bcc4',alpha=.42)
        ax.plot(x,price[last],color='#3b6171',lw=.70,label='ликвидационная котировка');ax.axvline(0,color='#333',lw=.65)
        ax.axhline(c,color='#9c7333',lw=1.1,label='опубликованный экстремум');ax.axhspan(c-.75,c+.75,color='#d3b579',alpha=.19)
        for barrier,color,text in [(target,colors[0],'цель'),(stop,colors[1],'защита')]:ax.axhline(barrier,color=color,lw=.9,ls='--',label=text)
        ax.scatter(.1/60,m['open'],marker='o',s=45,color='#5e457b',zorder=5,label='вход');ax.scatter((end-now)/(60*NS),m['close'],marker='D',s=40,color='#242e32',zorder=5,label='выход')
        arm='LONG' if s>0 else 'SHORT';why={0:'конец фазы',1:'цель',2:'защита'}[int(m.why)];tm=pd.Timestamp(now,unit='ns',tz='UTC')
        ax.set_title(f'{day} · {contract} · {tm:%H:%M:%S} UTC · {arm} {m["open"]:.2f} → {m["close"]:.2f} · {m.net:+.2f} USD ({why})',fontsize=10.5,loc='left')
        ax.set_ylabel('GC, USD/oz');ax.set_xlabel('Минуты от первого касания');ax.grid(axis='y',alpha=.14)
        details.append(dict(uid=u,phase=m.phase,center=c,width=m.width,target=target,stop=stop,risk=m.mae,net=m.net,minutes=m.duration/60,
                             selection='worst_closed_summer_after_reveal' if r.get('extreme') else 'first_preselected_day_with_both_phase_offers'))
    axes[0].legend(loc='best',ncol=3,fontsize=8);fig.savefig(QUARTER/'phase_examples.png',dpi=140);plt.close(fig)
    (QUARTER/'phase_example_receipts.json').write_text(json.dumps(details,ensure_ascii=False,indent=2,default=lambda x:x.item()),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--choose',action='store_true');choose() if p.parse_args().choose else draw()
