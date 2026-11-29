"""Plot the dated one-account replay and paired conditional deltas, only after scoring is complete."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def decimal(value, digits=2, signed=False):
    return format(value,('+' if signed else '')+'.'+str(digits)+'f').replace('.',',')


def render(folder):
    seal=json.loads((folder/'freeze.json').read_text())
    if not (folder/'gate_scored.json').is_file() or not (folder/'portfolio_complete.json').is_file():
        raise ValueError('Complete scoring and native replay before generating the figure')
    account=pd.read_csv(folder/'portfolio_days.csv')
    account=account[account.frac.eq(.50)].copy()
    intervals=pd.read_csv(folder/'paired_session_intervals.csv')
    choices=['selected','binary','tight']
    colors={'selected':'#216b84','binary':'#95622c','tight':'#5c6d75'}
    names={'selected':'Выбранный контроллер','binary':'Модель HARD / TIGHT','tight':'Постоянный TIGHT'}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                        'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':'#4c595f','ytick.color':'#35464d'})
    fig=plt.figure(figsize=(9.4,8.1),dpi=145,facecolor='white')
    fig.text(.08,.945,'Что дал выбор защиты после +0,25R',fontsize=19,weight='bold',color='#15374a')
    dates=list(seal['evaluation_dates'])
    rehearsal=seal['screening']=='rehearsal'
    period='Репетиция на феврале' if rehearsal else 'Замороженная проверка на марте и апреле'
    fig.text(.08,.90,f'{period}  ·  {len(dates)} сессий  ·  фьючерс GC, USD на унцию',color='#52616a')
    fig.text(.08,.825,'Один счёт, цель 0,50 ширины диапазона',fontsize=14,weight='bold',color='#18394b')
    fig.text(.08,.788,'Накопленная разница к HARD на сопоставимых исходах. Каждый день имеет свой набор известных сделок.',
        fontsize=9.3,color='#50616a')
    ax=fig.add_axes([.12,.50,.80,.24])
    ax.grid(axis='y',color='#e4e9eb',lw=.65)
    ax.axhline(0,color='#9aa4a8',lw=.85)
    n=len(dates)
    existing=[r for r in choices if r in seal['roles']]
    for j,r in enumerate(existing):
        v=account[account.role.eq(r)].set_index('date').reindex(dates)
        if v.delta.isna().any():raise ValueError('Incomplete session grid')
        curve=np.r_[0.,v.delta.cumsum()]
        ax.plot(np.arange(n+1),curve,color=colors[r],lw=[2.45,1.8,1.35][j],ls=['-','--','-.'][j],
                label=names[r]+'  '+decimal(curve[-1],2,True))
    ticks=np.unique(np.round(np.linspace(1,n,min(n,6))).astype(int))
    ax.set_xticks(ticks,[pd.Timestamp(dates[i-1]).strftime('%d.%m') for i in ticks])
    ax.set_xlim(0,n+.15)
    ax.set_ylabel('Δ USD/oz')
    ax.legend(loc='upper center',bbox_to_anchor=(.50,-.23),ncol=3,frameon=False,fontsize=8.4,columnspacing=1.7)
    fig.text(.08,.361,'Та же защита на всех достигших порога позициях',fontsize=14,weight='bold',color='#18394b')
    fig.text(.08,.324,'Средняя по сессиям разница к HARD на один gate. Соседние масштабы и цели могут делить одну и ту же сделку.',
        fontsize=9.3,color='#50616a')
    ax=fig.add_axes([.33,.125,.42,.155])
    ax.axvline(0,color='#8b979d',ls='--',lw=1)
    records=[]
    for i,r in enumerate(existing):
        v=intervals[(intervals.role==r+'_vs_hard')&(intervals.metric=='net')].iloc[0]
        ax.plot([v.ci025,v.ci975],[i,i],lw=3,color=colors[r],solid_capstyle='round')
        ax.scatter([v.day_equal],[i],s=40,color=colors[r],zorder=3)
        records.append(v)
    ax.set_yticks(np.arange(len(existing)),[names[r] for r in existing])
    ax.set_ylim(len(existing)-.45,-.55)
    ax.tick_params(axis='y',length=0,pad=10)
    ax.set_xlabel('Δ USD/oz за gate')
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    for i,v in enumerate(records):
        ax.text(1.045,i,f'{decimal(v.day_equal,3,True)}  [{decimal(v.ci025,3,True)}, {decimal(v.ci975,3,True)}]',
                transform=ax.get_yaxis_transform(),va='center',fontsize=8.8,color='#3e4e57')
    fig.text(.08,.035,'Интервалы 95% по торговым сессиям. Пропуски данных перечислены отдельно в журнале сделок.',
             fontsize=9,color='#52616a')
    path=folder/'paired_account_ru.png'
    fig.savefig(path,facecolor='white')
    plt.close(fig)
    return path


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    print(render(p.parse_args().output))
