"""Visualize distinct denominators: future price order and the cash value of acting."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .gru_stop_state import ROOT


def run():
    s=pd.read_parquet(ROOT/'states.parquet');s=s[s.close.notna()&s.hold.notna()].copy();s['gain']=s.close-s.hold
    labels={-1:'Первым ещё −g',1:'Первым ещё +g',0:'Обе границы не достигнуты'};colors={-1:'#a86950',1:'#387d75',0:'#68758b'}
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10.2,4.8),gridspec_kw={'width_ratios':[1.55,1]},layout='constrained')
    for key in [-1,1,0]:
        z=s[s.future_first_g.eq(key)].gain.to_numpy();x=np.sort(z);ax.step(x,np.arange(1,len(z)+1)/len(z),where='post',c=colors[key],lw=1.8,label=f'{labels[key]} · n={len(z)}');
    ax.set_xlim(-30,30);ax.set_ylim(0,1.01);ax.axvline(0,c='#222',lw=.8);ax.set_ylabel('Накопленная доля случаев');ax.set_xlabel('Прибавка CLOSE к HOLD, USD/oz');ax.grid(alpha=.18);ax.legend(fontsize=8,loc='lower right')
    x=np.arange(3);keys=[-1,1,0];values=[s.loc[s.future_first_g.eq(k),'gain'].mean() for k in keys];bx.bar(x,values,color=[colors[k] for k in keys],width=.62);bx.axhline(0,c='#222',lw=.8);bx.set_xticks(x,['Ещё −g','Ещё +g','Ни одна']);bx.set_ylabel('Средняя прибавка CLOSE, USD/oz');bx.grid(axis='y',alpha=.18)
    for i,k in enumerate(keys):
        a=s[s.future_first_g.eq(k)].gain;v=values[i];bx.text(i,v+(.22 if v>0 else -.22),f'{v:+.2f}\nлучше в {a.gt(1e-8).mean():.0%}',ha='center',va='bottom' if v>0 else 'top',fontsize=8)
    bx.set_ylim(min(values)-1.6,max(values)+1.6);fig.suptitle('Что стало известно после защитного сигнала GRU',x=.06,ha='left',fontweight='bold',fontsize=15)
    fig.savefig(ROOT/'future_path_vs_cash.png',dpi=135);plt.close(fig)


if __name__=='__main__':run()
