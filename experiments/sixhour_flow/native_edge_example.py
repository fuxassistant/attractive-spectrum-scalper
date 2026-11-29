"""The preselected June 11 first contact viewed at both prior-extremum publication scales."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at
from experiments.session_poi_profile.build import boundaries,PHASES
from .features import OUT,NS
from .edge_first import FIRST
from .native_first import LEVELS


def run():
    cases=json.loads((OUT/'wave_visual'/'case_index.json').read_text());ex=cases[0];day=ex['date'];phase=ex['phase'];out=ex['outward']
    rows=[]
    for location in (FIRST,LEVELS):
        g=pd.read_parquet(location/(day+'.parquet'));rows.append(g[(g.kind=='edge')&(g.phase==phase)&(g.outward==out)].iloc[0])
    sampled,exact=rows;raw,t,b,a,sg=tape(day);mid=(a+b)/20.;brd=boundaries(day);idx=PHASES.index(phase)
    occurrences=np.flatnonzero((t>=brd[idx-1])&(t<brd[idx])&(sg>=0)&np.isclose(mid,exact.center,rtol=0.,atol=1e-8))
    assert len(occurrences);first=occurrences[0];tick=t[first];signal=int(sampled.signal)
    fig,ax=plt.subplots(2,1,figsize=(10.1,7),layout='constrained');colors=['#476d88','#a26943']
    series=[('Секундный минимум',sampled),('Нативный минимум',exact)]
    mask=(t>=tick-NS//4)&(t<=tick+NS//4)&(sg==sg[first]);x=(t[mask]-tick)/1e6
    ax[0].fill_between(x,b[mask]/10.,a[mask]/10.,step='post',alpha=.32,color='#a4b7c8',label='bid–ask');ax[0].step(x,mid[mask],where='post',lw=.85,color='#203e53',label='нативный mid')
    for i,(tag,r) in enumerate(series):ax[0].axhline(r.center,color=colors[i],ls='--',lw=1.2,label=tag)
    ax[0].scatter(0,exact.center,color=colors[1],zorder=3,s=30);ax[0].legend(fontsize=8,ncol=2)
    ax[0].set_xlabel('Миллисекунды от минимума прошлой фазы');ax[0].set_ylabel('GC, USD/oz');ax[0].set_title(f'11 июня 2026 · минимум прошлой фазы {exact.center:.2f} прожил суммарно {1e6*exact.exact_dwell_s:.0f} мкс',loc='left',fontsize=12)
    end=int(max(r.push_end for _,r in series));i=index_at(raw,t,sg,signal);mask=(t>=signal-2*NS)&(t<=end+NS)&(sg==sg[i]);x=(t[mask]-signal)/NS
    ax[1].fill_between(x,b[mask]/10.,a[mask]/10.,step='post',alpha=.32,color='#a4b7c8');ax[1].step(x,mid[mask],where='post',lw=.85,color='#203e53',label='нативный mid')
    details=[]
    for k,(tag,r) in enumerate(series):
        now=int(r.signal);open_i=index_at(raw,t,sg,now+NS//10);close_i=index_at(raw,t,sg,int(r.push_end));op=(a[open_i] if out==1 else b[open_i])/10.;cl=(b[close_i] if out==1 else a[close_i])/10.;assert np.isclose(out*(cl-op),r.push)
        xx=np.array([now+NS//10,int(r.push_end)],dtype='int64');xx=(xx-signal)/NS
        tone=colors[k];ax[1].axhline(r.center,lw=.8,color=tone,ls=':');ax[1].plot(xx,[op,cl],ls='--',color=tone,lw=1.1);ax[1].scatter(xx,[op,cl],s=50,marker='o' if k==0 else 'D',edgecolors='white',lw=.7,color=tone,zorder=5,label=f'{tag}, SHORT {r.push:+.2f}')
        details.append(dict(source=tag,center=r.center,after_first_signal_s=(now-signal)/NS,paid=op,liquidated=cl,net=r.push,exit_s=(r.push_end-signal)/NS))
    ax[1].legend(fontsize=8,ncol=3);ax[1].set_xlabel('Секунды после первого касания зоны секундного минимума');ax[1].set_ylabel('GC, USD/oz');ax[1].set_title('Первые рыночные SHORT на открытии перекрытия, вход и выход отмечены попарно',loc='left',fontsize=11)
    for p in ax:p.grid(axis='y',alpha=.14)
    fig.savefig(OUT/'native_vs_second_example.png',dpi=145);plt.close(fig)
    report=dict(date=day,older_native_min_ns=int(tick),native_dwell_us=exact.exact_dwell_s*1e6,native_bid=b[first]/10.,native_ask=a[first]/10.,
                number_of_published_events_at_extreme=len(occurrences),sampled_center=sampled.center,receipts=details)
    (OUT/'native_vs_second_example.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,default=lambda x:x.item()),encoding='utf8')


if __name__=='__main__':run()
