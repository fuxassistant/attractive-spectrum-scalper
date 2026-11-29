"""Week-by-week and re-trained null evidence for the London fade and New York passage."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .quarter_build import QUARTER


def run():
    accounts=pd.read_csv(QUARTER/'frozen_stress.csv');w=pd.read_csv(QUARTER/'frozen_weeks.csv');sims=pd.read_parquet(QUARTER/'refit_null_draws.parquet')
    filters="origin=='sampled' and cutoff=='2026-04-01' and kind=='edge' and coverage=='paired' and sizing=='one_oz' and latency==100"
    ww=w.query(filters+" and source=='sampled' and mode in ['frozen','always_pass']").copy();ww['key']=ww.split+'/'+ww.week
    dates=sorted(set(ww.week)|{'2026-09-14'});keys=[]
    for date in dates:
        xs=ww.loc[ww.week==date,'split'].unique();xs=sorted(xs,key={'cal':0,'test':1,'sep':2}.get);keys.extend([x+'/'+date for x in xs] or ['gap/'+date])
    fig=plt.figure(figsize=(13.3,8.3),layout='constrained');gr=fig.add_gridspec(2,2,height_ratios=[1.1,1]);top=fig.add_subplot(gr[0,:]);ax=fig.add_subplot(gr[1,0]);bx=fig.add_subplot(gr[1,1]);colors=['#3b6b7b','#bd8c61'];x=np.arange(len(keys))
    for i,(rule,title) in enumerate([('frozen','Лондон — отражение, поздний NY — проход'),('always_pass','Проход в обеих фазах, те же входы')]):
        z=ww[ww['mode']==rule].set_index('key').reindex(keys);ok=z.net.notna();top.bar(x[ok]+(i-.5)*.32,z.loc[ok,'net'],.3,color=colors[i],label=title)
    for i,key in enumerate(keys):
        if key.startswith('gap'):top.axvspan(i-.45,i+.45,color='#bbbbbb',alpha=.32)
        if key.startswith('sep/') and not keys[i-1].startswith('sep/'):top.axvline(i-.5,color='#777777',ls=':',lw=.75)
    top.set_xticks(x,[pd.Timestamp(k.split('/')[1]).strftime('%d.%m')+('†' if k.startswith('sep/2026-08-31') else '') for k in keys],rotation=52,ha='right',fontsize=7.5)
    top.set_ylabel('USD на унцию');top.set_title('Замороженная до апреля фазовая карта на первых сессионных экстремумах',loc='left',fontsize=13);top.legend(fontsize=8,ncol=2)
    top.set_xlabel('Неделя начала. † — сентябрьская часть пограничной недели. Серая зона — отсутствующие даты 14–18 сентября.')
    q=sims[sims.design=='week_phase_rotation'];sx=np.arange(3);splits=['cal','test','sep'];labels=['Апр.–май','Лето','Сентябрь']
    ax.boxplot([q.loc[(q.split==k)&(q.seed>=0),'median'].dropna() for k in splits],positions=sx,widths=.5,showfliers=False,patch_artist=True,boxprops={'facecolor':'#cddbdd'},medianprops={'color':'#385567'})
    actual=q[q.seed==-1].set_index('split').loc[splits,'median'];ax.scatter(sx,actual,marker='D',color='#9f6946',label='Исходная карта',zorder=5)
    ax.set_xticks(sx,labels);ax.set_ylabel('Медиана недели, USD/oz');ax.set_title('1 024 переобучения после сдвига сторон\nвнутри недели и фазы',loc='left',fontsize=11);ax.legend(fontsize=8)
    al=accounts.query(filters+" and mode=='frozen' and split in ['test','sep']");sx=np.arange(3)
    for i,source in enumerate(['sampled','native']):
        z=al[al.source==source].set_index('split');num=[z.loc['test','median_week'],z.loc['sep','median_week'],z.loc['sep','five_median']]
        bx.bar(sx+(i-.5)*.32,num,.30,color=colors[i],label=['Секундная граница','Нативная граница'][i]);
        for j,val in enumerate(num):bx.text(j+(i-.5)*.32,val+(.45 if val>=0 else -.45),f'{val:.1f}',ha='center',va='bottom' if val>=0 else 'top',fontsize=8)
    bx.set_xticks(sx,['Лето\n14 недель','Сентябрь\n3 блока','Сентябрь\n2 пятидневные']);bx.set_ylim(-28,24);bx.set_ylabel('Медиана, USD/oz');bx.set_title('Тот же выбор действий при смене источника уровня',loc='left',fontsize=11);bx.legend(fontsize=8,loc='lower left')
    for a in [top,ax,bx]:a.axhline(0,color='#555',lw=.7);a.grid(axis='y',alpha=.15)
    fig.savefig(QUARTER/'frozen_phase_summary.png',dpi=145);plt.close(fig)


if __name__=='__main__':run()
