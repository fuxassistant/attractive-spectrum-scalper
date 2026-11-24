"""Annual calibration and matched loss/cash differences for the two frozen secondary rules."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();root=a.run
    s=pd.read_csv(root/'score'/'risk_scores.csv').query('year>0 and family=="full"')
    v=pd.read_csv(root/'score'/'paired_differences.csv').query('year>0 and reference=="uniform" and policy=="full"')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors=['#167c7a','#a85727'];fig,axs=plt.subplots(1,3,figsize=(13.4,4.6),layout='constrained')
    ax=axs[0];ax.plot(s.year,100*s.observed,'o-',lw=2.3,label='Наблюдалось',c='#35495c');ax.plot(s.year,100*s.predicted,'s--',lw=1.9,label='Замороженный прогноз',c=colors[0]);ax.legend(frameon=False,fontsize=9,loc='upper left');ax.set(title='Частота крупных убытков',ylabel='Процент всех известных входов у стенки')
    for ax,k,title,unit in ((axs[1],'deep_losses_prevented','Предотвращено крупных потерь','Число сделок'),(axs[2],'cash','Изменение чистого итога','USD/oz')):
        for i in (0,1):
            z=v[v.phase==i];q=z[k].to_numpy();lo=z[k+'_lo'].to_numpy();hi=z[k+'_hi'].to_numpy()
            ax.errorbar(z.year+(i-.5)*.085,q,yerr=np.stack([q-lo,hi-q]),fmt='o' if i==0 else 's',capsize=3,c=colors[i],label=f'Счёт {"A" if i==0 else "B"}')
        ax.axhline(0,color='#868d93',lw=1,ls='--');ax.set(title=title,ylabel=unit)
    axs[1].legend(frameon=False,fontsize=9,loc='lower center',ncols=2)
    for ax in axs:ax.set_xticks([2023,2024,2025]);ax.grid(alpha=.18);ax.set_axisbelow(True)
    fig.suptitle('XAUUSD M1  ·  Прямой прогноз убытка при одном пропуске из пяти',fontweight='bold',fontsize=16)
    fig.supxlabel('Правые панели показывают отличие от случайного пропуска на тех же входах. Вертикальные интервалы получены по торговым дням.',fontsize=9)
    fig.savefig(root/'secondary_tail.png',dpi=160,facecolor='white');plt.close(fig)


if __name__=='__main__':main()
