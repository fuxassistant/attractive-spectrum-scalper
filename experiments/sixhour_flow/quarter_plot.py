"""Show the predeclared quarter-range approach against its weekly, delay and sign controls."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .quarter_build import QUARTER


def run():
    a=pd.read_csv(QUARTER/'accounts.csv');w=pd.read_csv(QUARTER/'weeks.csv');r=pd.read_parquet(QUARTER/'sign_draws.parquet')
    base=(a.kind=='edge')&(a.clock=='phase_end')&(a.bank=='real')&(a.policy=='approach');wb=(w.kind=='edge')&(w.clock=='phase_end')&(w.bank=='real')&(w.policy=='approach')&(w.coverage=='matched100')
    fig=plt.figure(figsize=(12.4,8.2),layout='constrained');grid=fig.add_gridspec(2,2,height_ratios=[1.15,1]);top=fig.add_subplot(grid[0,:]);ax=fig.add_subplot(grid[1,0]);bx=fig.add_subplot(grid[1,1]);colors=['#406f83','#bd885d']
    plot=w[wb&w.split.isin(['test','sep'])].copy();plot['key']=plot.split+'/'+plot.week.astype(str);cols=list(dict.fromkeys(plot.sort_values(['week','split'],ascending=[True,False]).key));x=np.arange(len(cols));
    for i,(source,label) in enumerate([('sampled','Экстремум по секундам'),('native','Экстремум каждой котировки')]):
        z=plot[plot.source==source].set_index('key').reindex(cols);dx=(i-.5)*.35;known=z.net.notna()
        top.bar(x[known]+dx,z.loc[known,'net'],width=.33,color=colors[i],label=label);top.scatter(x[~known]+dx,np.zeros(sum(~known)),marker='x',color=colors[i])
    labels=[pd.Timestamp(k.split('/')[1]).strftime('%d.%m')+('†' if k.startswith('sep/2026-08-31') else '') for k in cols];top.set_xticks(x,labels,rotation=45,ha='right',fontsize=8)
    top.set_ylabel('USD на унцию за неделю');top.set_title('Ставка по стороне первого подхода, цель и защита в четверть предыдущего диапазона',loc='left',fontsize=12);top.legend(fontsize=8)
    top.set_xlabel('Неделя с 14 сентября отсутствует в исходных данных. × — неполное исполнение. † — сентябрьская часть пограничной недели.')
    splits=['train','cal','test','sep'];labels=['До апреля','Апр.–май','Лето','Сентябрь'];x=np.arange(4)
    row=a[base&(a.source=='sampled')&(a.coverage=='matched100')].set_index('split').loc[splits];zz=r[(r.kind=='edge')&(r.clock=='phase_end')&(r.source=='sampled')&(r.design=='phase_sign_permutation')]
    ax.boxplot([zz.loc[zz.split==s,'median'] for s in splits],positions=x,widths=.50,showfliers=False,patch_artist=True,boxprops={'facecolor':'#d0dde0'},medianprops={'color':'#315665'})
    ax.scatter(x,row.median_week,marker='D',color='#9b5e3a',zorder=4,label='Фактическое направление');ax.set_xticks(x,labels);ax.legend(fontsize=8);ax.set_ylabel('Медиана недели, USD/oz');ax.set_title('256 перестановок стороны внутри фазы',loc='left',fontsize=11)
    lat=a[base&(a.source=='sampled')&(a.coverage=='all_latencies')];
    for i,s in enumerate(['test','sep']):
        z=lat[lat.split==s].set_index('latency').loc[[0,100,350]];bx.plot([0,100,350],z.median_week,marker='o',color=colors[i],label=['Лето','Сентябрь'][i]);
    bx.set_xlabel('Задержка каждой заявки, мс');bx.set_xticks([0,100,350]);bx.set_ylabel('Медиана недели, USD/oz');bx.legend(fontsize=8);bx.set_title('Общее покрытие для трёх задержек',loc='left',fontsize=11)
    for yy in (top,ax,bx):yy.axhline(0,color='#555',lw=.7);yy.grid(axis='y',alpha=.14)
    fig.savefig(QUARTER/'quarter_robustness.png',dpi=140);plt.close(fig)


if __name__=='__main__':run()
