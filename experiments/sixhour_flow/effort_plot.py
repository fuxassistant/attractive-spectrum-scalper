"""Physical movement, prediction gain after volume and uncertainty of direction."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .effort_data import EFFORT


def run():
    shape=pd.read_csv(EFFORT/'regimes.csv').query("scope=='all' and cost in ['high','low']");loss=pd.read_csv(EFFORT/'paired_weeks.csv').query("cadence=='day'")
    fig,ax=plt.subplots(1,3,figsize=(13.6,5.4),layout='constrained');colors=['#376d7f','#b98250'];x=np.arange(2);splits=['test','sep']
    for i,band in enumerate(('low','high')):
        g=shape[shape.cost==band].set_index('split').loc[splits];v=g.median_swing
        ax[0].bar(x+(i-.5)*.34,v,.32,color=colors[i],label=['Малый расход','Большой расход'][i]);
        for k,h in enumerate(v):ax[0].text(x[k]+(i-.5)*.34,h+.045,f'{h:.2f}',ha='center',fontsize=8)
    ax[0].set_xticks(x,['Лето','Сентябрь']);ax[0].set_ylim(0,2.95);ax[0].set_ylabel('Медиана будущего размаха за 30 с, USD/oz');ax[0].legend(loc='upper center',ncol=2,fontsize=8);ax[0].set_title('Контракты на долларовый кирпич',fontsize=11,loc='left')
    chart=[('price','volume','Объём и принты'),('price','impact_sqrt','Ход / √объёма'),('price','per_actual_brick_plain','Контракты / кирпич'),('volume','vol_per_brick','То же сверх объёма'),('volume','vol_per_contract','Ход и путь / объём\nсверх объёма')]
    for j,(target,mul,unit,title) in enumerate([('swing',1000,'Снижение ошибки × 1000','Прогноз размаха'),('sign',10000,'Снижение Brier × 10000','Прогноз первой стороны')],start=1):
        axis=ax[j]
        for i,s in enumerate(splits):
            g=loss[(loss.target==target)&(loss.split==s)].set_index(['reference','tier']);rows=g.loc[[(ref,tier) for ref,tier,_ in chart]];x=rows.mean_week.to_numpy()*mul
            lo=rows.lo.to_numpy()*mul;hi=rows.hi.to_numpy()*mul;yy=np.arange(len(chart))+(i-.5)*.2
            axis.errorbar(x,yy,xerr=[np.maximum(0,x-lo),np.maximum(0,hi-x)],fmt='o',capsize=3,ms=4,color=colors[i],label=['Лето','Сентябрь'][i])
        axis.axvline(0,color='#545454',lw=.7);axis.set_yticks(np.arange(len(chart)),[v[2] for v in chart],fontsize=8);axis.invert_yaxis();axis.set_xlabel(unit)
        axis.set_title(title,fontsize=11,loc='left')
        if j==1:axis.legend(loc='lower right',fontsize=8)
    for a in ax:a.grid(axis='both',alpha=.12)
    fig.savefig(EFFORT/'volume_and_motion.png',dpi=145);plt.close(fig)


if __name__=='__main__':run()
