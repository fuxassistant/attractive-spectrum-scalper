"""Aggregate first-contact geometry, uncertainty, source differences and native results."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .features import OUT


def run():
    counts=pd.read_csv(OUT/'first_wave_counts.csv').query("kind=='edge' and bank=='real' and scale==50 and state in ['compressed','expanded']")
    activity=pd.read_csv(OUT/'first_scaled_physical.csv').query("bank=='real' and split=='test' and state=='all'")
    levels=pd.read_parquet(OUT/'native_first'/'source_comparison.parquet').query("kind=='edge' and split_native=='test'")
    accounts=pd.read_csv(OUT/'first_wave_accounts.csv').query("arm=='real'")
    fig,axes=plt.subplots(2,2,figsize=(12.8,8.6),layout='constrained');colors=['#386f80','#bc8756'];x=np.arange(2)
    ax=axes[0,0]
    for i,state in enumerate(('compressed','expanded')):
        g=counts[counts.state==state].set_index('split').loc[['test','sep']];p=g.pass_rate.to_numpy();n=g.known.to_numpy();z=1.96
        center=(p+z*z/(2*n))/(1+z*z/n);half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
        ax.errorbar(x+(i-.5)*.16,100*p,yerr=100*np.array([p-center+half,center+half-p]),fmt='o',capsize=4,color=colors[i],label=['Откаты сжались','Откаты выросли'][i]);
        for j in range(2):ax.annotate(f'{g.n_pass.iat[j]}/{n[j]}',(x[j]+(i-.5)*.16,100*(center[j]+half[j])),xytext=(0,5),textcoords='offset points',ha='center',fontsize=8)
    ax.set_ylim(0,106);ax.set_xticks(x,['Июнь – 1 сент.','2–25 сент.']);ax.set_ylabel('Доля проходов от первого касания, %');ax.legend(fontsize=8,loc='lower right')
    ax.set_title('Проход у границы и два прежних отката',fontsize=12,loc='left')
    ax=axes[0,1];x=np.arange(3);names=['usd2','recent_range','range_quarter']
    for i,clock in enumerate(('renko','phase_end')):
        g=activity[activity.clock==clock].set_index('size').loc[names];v=100*g.p_timer
        ax.bar(x+(i-.5)*.34,v,.31,color=colors[i],label=['12 групп Renko или 30 минут','До окончания текущей фазы'][i]);
        for j,y in enumerate(v):ax.text(x[j]+(i-.5)*.34,y+.6,f'{y:.1f}',ha='center',fontsize=8)
    ax.set_xticks(x,['2 USD','Местная единица','Четверть диапазона']);ax.set_ylabel('Ни один барьер не достигнут, %');ax.set_ylim(0,max(10,activity.p_timer.max()*115));ax.legend(fontsize=8)
    ax.set_title('Сколько испытаний осталось без исхода летом',fontsize=12,loc='left')
    ax=axes[1,0];x=np.arange(4);shows=['pass_all','reflect_all','r50_both_rules_rule','both_day']
    for i,split in enumerate(('test','sep')):
        g=accounts[(accounts.split==split)&accounts.model.isin(shows)].set_index('model').loc[shows];y=g.median_week
        ax.bar(x+(i-.5)*.34,y,.31,color=colors[i],label=['Летние 14 недель','Сентябрь, 1–2 недели'][i]);
        for j,h in enumerate(y):ax.text(x[j]+(i-.5)*.34,h+(.3 if h>=0 else -.3),f'{h:.1f}',ha='center',va='bottom' if h>=0 else 'top',fontsize=8)
    ax.set_xticks(x,['Проход','Отражение','По сжатию','Дневная модель']);ax.axhline(0,color='#555',lw=.7);ax.legend(fontsize=8);ax.set_ylim(-12.5,13);ax.set_ylabel('Медиана известной недели, USD/oz')
    ax.set_title('Рыночные входы со спредом и задержкой',fontsize=12,loc='left')
    ax=axes[1,1];edges=[0.,.10,.25,.5,1.,2.,np.inf];magn=levels['shift'].to_numpy();bucket=np.searchsorted(edges[1:-1],magn+1e-8);cnt=np.bincount(bucket,minlength=6)/len(magn)*100
    ax.bar(np.arange(6),cnt,color='#6a8f7e',width=.7);ax.set_xticks(np.arange(6),['<0.10','0.10–0.25','0.25–0.50','0.50–1','1–2','≥2']);ax.set_xlabel('Расхождение, USD/oz');ax.set_ylabel('Доля зарегистрированных отметок, %')
    ax.set_title('Экстремум каждой котировки и секундной сетки',fontsize=12,loc='left')
    for a in axes.flat:a.grid(axis='y',alpha=.15)
    fig.savefig(OUT/'first_wave_summary.png',dpi=140);plt.close(fig)


if __name__=='__main__':run()
