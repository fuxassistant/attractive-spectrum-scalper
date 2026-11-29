"""Calendar-week cash and price improvement versus the cost of unfilled orders."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .passive import DEST


def run():
    folder=DEST/'full';w=pd.read_csv(folder/'weeks.csv');w=w[(w['quantile']==.25)&w.split.eq('test')&w.days.ge(3)]
    w['mode']=w.depth.astype(str)+'_'+w.ttl.astype(str);x=w.pivot(index='week',columns='mode',values='net');labs=[pd.Timestamp(d[:10]).strftime('%d.%m') for d in x.index];xx=np.arange(len(x))
    f=pd.read_csv(folder/'matched.csv');f=f[(f['quantile']==.25)&f.split.eq('test')].sort_values(['depth','ttl']);y=np.arange(len(f));names=[f'{r.depth:.2f} USD · {r.ttl} с' for r in f.itertuples()]
    fig,axes=plt.subplots(2,1,figsize=(10,7.9),gridspec_kw={'height_ratios':[1.35,1]});ax,dx=axes
    for col,color,m,label in [('-1.0_0','#657078','o','Рынок'),('0.0_15','#236f78','s','Свой BBO · 15 с'),('0.5_60','#b27046','^','На 0,50 USD глубже · 60 с')]:
        ax.plot(xx,x[col],marker=m,c=color,lw=1.6,ms=4,label=label)
    ax.axhline(0,lw=.8,c='#555');ax.grid(axis='y',alpha=.18);ax.set_xticks(xx,labs);ax.set_ylabel('USD за исходную унцию');ax.set_xlabel('Понедельник недели, 2026');ax.set_title('Недельная выплата на позднем историческом периоде',loc='left');ax.legend(fontsize=8,ncol=3)
    dx.axvline(0,c='#666',lw=.8);dx.barh(y-.17,f.fill_delta,height=.28,color='#358481',label='Изменение выплаты у заполненных');dx.barh(y+.17,f.missed_delta,height=.28,color='#b88856',label='Выплата при пропуске − рыночная')
    dx.scatter(f.paired_total_delta,y,marker='D',s=30,c='#293d4e',label='Сумма разностей',zorder=5);dx.set_yticks(y,names);dx.invert_yaxis();dx.grid(axis='x',alpha=.17)
    dx.set_xlabel('Добавочная выплата к рынку на одинаковых сигналах, USD / унция');dx.set_title('Вклад исполнившихся и пропущенных заявок',loc='left');dx.legend(fontsize=8,ncol=3,loc='lower left',bbox_to_anchor=(0,-.46));fig.tight_layout();fig.savefig(folder/'weekly_and_fill.png',dpi=140,bbox_inches='tight');plt.close(fig)


if __name__=='__main__':run()
