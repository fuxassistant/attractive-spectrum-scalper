"""Standalone scientific figure; no generated illustrations of market evidence."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .study import read


def run(root):
    root=Path(root);s=read(root/'study_v2/summary.json');audit=read(root/'source_audit_v1/receipt.json');delta=read(root/'sensitivity_v1/summary.json')
    out=root/'visual_review';out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(2,2,figsize=(14,9),layout='constrained');fig.suptitle('POI: исходные котировки, память места и калибровка измерителя',fontsize=17)
    counts={str(k):sum(d['bbo_entry_spread_ticks']['histogram'].get(str(k),0) for d in audit['days']) for k in range(1,6)}
    bars=ax[0,0].bar(range(1,6),counts.values(),color=['#557c87']*3+['#a77d43']*2)
    ax[0,0].bar_label(bars);ax[0,0].set(xticks=range(1,6),xlabel='Спред фактического входа, тики ($0,10/oz)',ylabel='Количество входов',title='472 BBO-входа: отрицательных спредов нет')
    models=s['results'][0]['models'];labels=['Частоты','Геометрия','+ Своя память','+ Чужая память']
    values=[models[k]['nll'] for k in ['frequency','geometry','own','foreign']]
    bars=ax[0,1].bar(labels,values,color=['#9ba8a9','#557c87','#ad775a','#789c88'])
    ax[0,1].bar_label(bars,fmt='%.4f',padding=4);ax[0,1].set(ylim=(.99,1.13),ylabel='Log loss (меньше лучше)',title='Один исследованный проверочный день')
    scales=[10,20,40]
    def reached(r,k):
        v=r['stats'][str(k)];return ((v['labels'].get('UP_FIRST',0)+v['labels'].get('DOWN_FIRST',0))/v['contacts'])
    real=[reached(s['results'][0],k) for k in scales];null=np.array([[reached(r,k) for k in scales] for r in s['results'][1:]])
    x=np.array(scales)/10
    ax[1,0].fill_between(x,null.min(axis=0),null.max(axis=0),color='#b6c8c4',alpha=.6,label='Размах 19 N1, не доверительный интервал')
    ax[1,0].plot(x,np.median(null,axis=0),'o--',color='#557c87',label='Медиана N1')
    ax[1,0].plot(x,real,'o-',color='#ab7551',label='Реальный путь');ax[1,0].legend(fontsize=9)
    ax[1,0].set(xticks=x,ylim=(0,1.05),xlabel='Симметричная граница, $/oz',ylabel='Доля контактов с достижением за 120 с',title='Разные пути создают разные контакты')
    for sign,color in [(-1,'#557c87'),(1,'#ad775a')]:
        rows=sorted([g for g in delta['groups'] if g['recipe']=='linear' and (g['orientation']==sign or g['delta_R']==0)],key=lambda g:g['delta_R'])
        ax[1,1].plot([g['delta_R'] for g in rows],[g['power'] for g in rows],'o-',color=color,label=f'Знак {sign:+d}')
    ax[1,1].axhline(.8,color='#777',ls=':',label='Заданный порог мощности 80%');ax[1,1].legend(fontsize=9)
    ax[1,1].set(ylim=(-.02,1.08),xlabel='δ, доля R (ожидаемый ход = δ · R за 120 с)',ylabel='Частота обнаружения в 100 повторах',title='Искусственный наблюдаемый сигнал; R=$2/oz')
    fig.savefig(out/'calibration.png',dpi=170);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);run(p.parse_args().root)
