"""Compare out-of-sample route discrimination with matched incremental dollar payoffs."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .gru_initial import ROOT


def run():
    f=pd.read_csv(ROOT/'target_intervals.csv').query("period=='late'")
    gains=pd.read_csv(ROOT/'gated_cohorts.csv').query("group=='high'").set_index('period')
    scratches=pd.read_csv(ROOT/'scratch_accounts.csv').query("arm=='low_scratch'").set_index('period')
    cases=('two_g_pro','two_g_con','two_g_first','four_usd_pro','four_usd_first')
    labels=['Своя сторона достигла 2g','Обратная сторона достигла 2g','Своя первой достигла 2g','Своя сторона достигла $4','Своя первой достигла $4']
    fig,(a,b)=plt.subplots(2,1,figsize=(9.3,7.6),gridspec_kw={'height_ratios':[1.65,1.]},layout='constrained')
    y=np.arange(5)[::-1]
    for mode,off,c,label in [('full',.10,'#244963','Фаза, сторона, g, спред и ATR'),('scale',-.10,'#c28340','Только размер g')]:
        d=f[f.view.eq(mode)].set_index('target').loc[list(cases)];a.errorbar(d.auc,y+off,xerr=[d.auc-d.lower,d.upper-d.auc],fmt='o',ms=5,c=c,capsize=3,lw=1.4,label=label)
    a.axvline(.5,c='#828a90',ls='--',lw=1);a.set_yticks(y,labels);a.grid(axis='x',alpha=.18);a.set_xlim(.40,.82);a.set_ylim(-.45,4.45)
    a.legend(loc='lower right',fontsize=9);a.set_xlabel('AUC на поздних датах · 95% интервал по блокам недель')
    a.set_title('Какое движение различают признаки в момент входа',loc='left',fontsize=13,fontweight='bold')
    k=np.arange(2)
    for i,(p,c,label) in enumerate([('all','#36647d','Вся история'),('late','#ca8248','Июнь–сентябрь')]):
        val=[gains.loc[p,'take_delta']/gains.loc[p,'take_n'],scratches.loc[p,'delta']/scratches.loc[p,'if_low_n']]
        bars=b.barh(k+(i-.5)*.28,val,height=.25,color=c,label=label)
        for bar,v in zip(bars,val):
            b.text(v+(.09 if v>=0 else -.09),bar.get_y()+.125,f'{v:+.2f}'.replace('.',','),va='center',ha='left' if v>=0 else 'right',fontsize=9)
    b.axvline(0,c='#687178',lw=.9);b.set_xlim(-3.25,2.05);b.set_yticks(k,['Прогноз ≥70%\nЗафиксировать на +2g','Прогноз ≤45%\nВыйти сразу после входа']);b.grid(axis='x',alpha=.18)
    b.legend(loc='upper left',fontsize=9);b.set_xlabel('Прибавка к исходной GRU, USD/oz на сопоставимую позицию')
    b.set_title('Сколько стоило действие по прогнозу',loc='left',fontsize=13,fontweight='bold')
    fig.suptitle('Достижение цели, первый проход и деньги',fontsize=18,fontweight='bold')
    fig.savefig(ROOT/'reach_and_value.png',dpi=142);plt.close(fig)


if __name__=='__main__':run()
