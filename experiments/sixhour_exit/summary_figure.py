"""Show each complete late week and both decision denominators."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .paths import OUT


def run():
    main=pd.read_csv(OUT/'weeks.csv');m=main[(main.split=='test')&(main['quantile']==.25)&(main.cap==4)&(main.days>=3)]
    a=m.pivot(index='week',columns='policy',values='cash');alt=pd.read_csv(OUT/'migration/weeks.csv');alt=alt[(alt['quantile']==.25)&alt.bank.eq('acceptance')&alt.scenario.eq('native100')&alt.split.eq('test')&alt.arm.eq('close')]
    a['migration']=alt.set_index('week').cash;xs=np.arange(len(a));fig,(ax,bar)=plt.subplots(2,1,figsize=(10,6.4),gridspec_kw={'height_ratios':[2.1,1]})
    ax.axhline(0,c='#555',lw=.8);ax.plot(xs,a.close,'o-',c='#184f65',lw=1.9,ms=4.5,label='Исходная фиксация при возврате')
    ax.plot(xs,a.next,'s--',c='#ad7131',lw=1.3,ms=3.7,label='Держать до следующего POI');ax.plot(xs,a.migration,'^:',c='#9b4963',lw=1.5,ms=4,label='Отказ при новой убыточной зоне')
    ax.legend(ncol=1,fontsize=8);ax.set_xticks(xs,[pd.Timestamp(x[:10]).strftime('%d.%m') for x in a.index]);ax.grid(axis='y',alpha=.18)
    ax.set_title('Результат по каждой из 13 недель с тремя или более архивными датами',loc='left',fontsize=12);ax.set_ylabel('USD за исходную унцию');ax.set_xlabel('Понедельник недели, 2026')
    x=pd.read_csv(OUT/'contact_coverage.csv').query("split=='test' and quantile==.25").iloc[0]
    y=pd.read_csv(OUT/'migration/episodes.csv').query("split=='test' and quantile==.25 and scenario=='native100' and bank=='acceptance'").iloc[0]
    vals=np.array([[x.target_hit,x.guard_hit,x.deadline],[y.original_recovered,y.original_stopped,y.signals-y.original_recovered-y.original_stopped]])
    total=vals.sum(axis=1);starts=np.zeros(2);colors=['#40827a','#b66a58','#8c939a']
    for k,name in enumerate(['Достигнута цель','Сначала защита','Граница времени']):
        width=vals[:,k]/total;bar.barh([1,0],width,left=starts,color=colors[k],height=.48,label=name)
        for row,pos in enumerate([1,0]):
            if width[row]>.08:bar.text(starts[row]+width[row]/2,pos,str(int(vals[row,k])),ha='center',va='center',c='white',fontsize=10)
        starts+=width
    bar.set_yticks([1,0],['После прибыльного возврата\nцель — следующий POI (177)','При новой убыточной зоне\nцель — исходный POI (162)'])
    bar.set_xlim(0,1);bar.set_xticks([0,.25,.5,.75,1],['0%','25%','50%','75%','100%']);bar.set_ylim(-.75,1.6)
    bar.legend(ncol=3,loc='lower left',bbox_to_anchor=(0,-.58),fontsize=8);bar.set_title('Как разрешилась каждая из двух задач на одинаковом потоке исходных открытий',loc='left',fontsize=12)
    fig.tight_layout();fig.savefig(OUT/'weekly_and_routes.png',dpi=145,bbox_inches='tight');plt.close(fig)


if __name__=='__main__':run()
