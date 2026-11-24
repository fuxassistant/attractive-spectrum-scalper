"""Report clean episode denominators, paired trade results and the first qualifying life."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .build import sha256,write_json


def ci(x,group):
    vals=pd.DataFrame({'x':x,'d':group}).groupby('d').x.agg(['sum','size']).to_numpy();n=len(vals)
    if n<3:return np.nan,np.nan
    w=np.random.default_rng(71353).multinomial(n,np.full(n,1/n),1000);v=w@vals;return np.quantile(v[:,0]/v[:,1],[.025,.975])


def disjoint(f):
    count=0;prev=-1
    for row in f.sort_values('minute').itertuples():
        if row.minute-48>=prev:count+=1;prev=row.minute+120
    return count


def display(root):
    if not (root/'example.json').exists():return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    c=json.loads((root/'example.json').read_text())['record'];s=pd.read_csv(root/'example_raw.csv');t=s.relative_minute.to_numpy();low,high=c['lower'],c['upper'];end=int(c['end_minute']);direction=int(c['side'])
    fig,ax=plt.subplots(figsize=(12,5.5),layout='constrained');ax.axvspan(-48,0,color='#abb8bd',alpha=.14);ax.axvspan(0,end,color='#e5f0ed',alpha=.45)
    ax.vlines(t+.5,s.low,s.high,color='#969d9b',alpha=.34,lw=.8);ax.plot(t+1,s.close,color='#283d4b',lw=1.45,label='Закрытие M1')
    ax.hlines([low,high],0,end,colors='#0f796f',lw=1.8);ax.hlines([(low+high)/2],0,end,colors='#5b8680',ls='--',lw=1,label='Центр');ax.axvline(0,color='#425b60',ls=':');ax.axvline(end,color='#985d49',ls=':',label='Конец наблюдения')
    for j,label,dy in [(int(c['first_visit']),'Первая стенка',-15),(int(c['opposite1']),'Дальний край',12),(int(c['return1']),'Возврат 1',-26),(int(c['opposite2']),'Дальний край',12),(int(c['return2']),'Возврат 2',-14)]:
        yy=s.loc[s.relative_minute==j,'close'].iloc[0];ax.scatter([j+1],[yy],c='#0c8175',s=24,zorder=4)
        ax.annotate(label,(j+1,yy),xytext=(0,dy),textcoords='offset points',ha='center',fontsize=8,color='#135d55')
    for k,col in [(1,'#956124'),(2,'#973e42')]:
        fi,ex=int(c['fill_'+str(k)]),int(c['exit_'+str(k)]);yy=s.loc[s.relative_minute==fi,'open'].iloc[0];zz=s.loc[s.relative_minute==ex,'open'].iloc[0]
        ax.plot([fi,ex],[yy,zz],ls='--',lw=1.3,color=col);ax.scatter(fi,yy,marker='^' if direction==1 else 'v',s=62,color=col,zorder=5,label='Вход '+str(k));ax.scatter(ex,zz,marker='X',s=55,color=col,zorder=5,label='Выход '+str(k))
    origin=pd.to_datetime(int(c['minute']),unit='m',utc=True);ax.set(title=f"XAUUSD  ·  {origin:%Y-%m-%d %H:%M} UTC  ·  {'Лонг' if direction==1 else 'Шорт'} у первой стенки",xlabel='Минуты от формирования коридора',ylabel='USD/oz');ax.grid(alpha=.13);ax.xaxis.set_major_locator(MaxNLocator(13));ax.legend(frameon=False,ncols=4,loc='best',fontsize=8);fig.savefig(root/'first_two_roundtrips.png',dpi=160);plt.close(fig)


def main():
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);a=p.parse_args();r=a.source;f=pd.read_parquet(r/'episodes.parquet');cov=[];cash=[];pairs=[]
    for yr,d in [(0,f),*list(f.groupby('year'))]:
        live=d[d.birth_status.eq(0)].copy();unknown=live.end_reason.eq(3)
        row=dict(year=yr,scheduled=len(d),dates=d.day.nunique(),weeks=d.week.nunique(),missing_history=int(d.birth_status.eq(1).sum()),
          width_excluded=int(d.birth_status.eq(2).sum()),last_outside=int(d.birth_status.eq(3).sum()),eligible=len(live),first_visit=int((live.side!=0).sum()),
          age_limit=int(live.end_reason.eq(0).sum()),break_low=int(live.end_reason.eq(1).sum()),break_high=int(live.end_reason.eq(2).sum()),gap=int(unknown.sum()),
          median_observed_minutes=live.end_minute.median(),no_overlap_incl_formation=disjoint(live));
        for col in ['trips','literal']:
            for k in (1,2):
                m=live[col]>=k;key=col+'_'+str(k);row[key]=m.sum();row[key+'_dates']=live.loc[m,'day'].nunique();row[key+'_weeks']=live.loc[m,'week'].nunique();row[key+'_disjoint']=disjoint(live[m]);row[key+'_possible_if_gap']=int((m|unknown).sum());row[key+'_n0']=int((~m&~unknown).sum())
        cov.append(row)
        for k in (1,2):
            sk='status_'+str(k);cashcol='net_'+str(k);filled=live[sk]==1;unknown_order=live[sk]==2;g=live[filled];z=g[cashcol];risk=np.maximum(.20,.25*(g.upper-g.lower));ad=g['mae_'+str(k)];give=g['give_'+str(k)]
            lo,hi=ci(z.to_numpy(),g.day.to_numpy())
            cash.append(dict(year=yr,after_trip=k,eligible=len(live),due=int((live['return'+str(k)]>=0).sum()),no_signal_known=int((live[sk]==0).sum()),
                 late=int((live[sk]==3).sum()),unknown_order=int(unknown_order.sum()),closed=int(filled.sum()),closed_dates=g.day.nunique(),
                 net=z.sum(),gross=(z+.50).sum(),known_contribution_per_scheduled=z.sum()/len(d),per_known_eligible=z.sum()/(len(live)-unknown_order.sum()),
                 net_mean=z.mean(),net_mean_lo=lo,net_mean_hi=hi,wins=int((z>0).sum()),loss_tail=int((z<=-np.maximum(1.,1.5*risk)).sum()),
                 strict=int(((z>=.5*risk)&(ad<=.75*risk)&(give<=risk)).sum()),favorable=int(((z>0)&(ad<=1.5*risk)&(give<=2*risk)).sum()),
                 stops=int((g['exit_reason_'+str(k)]==1).sum()),targets=int((g['exit_reason_'+str(k)]==2).sum()),zone_death=int((g['exit_reason_'+str(k)]==3).sum()),
                 timer=int((g['exit_reason_'+str(k)]==4).sum()),median_signal_age=(g['return'+str(k)]+1).median()))
        both=live[live.status_1.eq(1)&live.status_2.eq(1)];dif=both.net_2-both.net_1;lo,hi=ci(dif.to_numpy(),both.day.to_numpy())
        pairs.append(dict(year=yr,both_closed=len(both),dates=both.day.nunique(),weeks=both.week.nunique(),first_net=both.net_1.mean(),second_net=both.net_2.mean(),mean_delta=dif.mean(),lo=lo,hi=hi))
    pd.DataFrame(cov).to_csv(r/'support.csv',index=False);pd.DataFrame(cash).to_csv(r/'economics.csv',index=False);pd.DataFrame(pairs).to_csv(r/'both_attained.csv',index=False)
    display(r);write_json(r/'review.json',dict(status='PRE2023_LONG_LIFE_REVIEW',source=sha256(r/'complete.json'),code=sha256(Path(__file__))))


if __name__=='__main__':main()
