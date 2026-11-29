"""Make a fixed-format visual and verify the signed calendars and control counts."""
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .width_cost import COST,CIRCLES,DEST,DRAWS


def run():
    scores=pd.read_csv(DEST/'scores.csv');null=pd.read_csv(DEST/'matched.csv');wk=pd.read_csv(DEST/'weeks.csv');risk=pd.read_csv(DEST/'native_risk.csv');
    assert len(scores)==320 and len(null)==108 and (null.draws==DRAWS).all();assert set(null.circles)=={4,8,16}
    for keys,g in scores.groupby(['venue','era','inputs','calendar']):
        q=g.set_index('circles').sort_index();assert np.all(np.diff(q.orders)<=0)
        for r in q.itertuples():
            w=wk[(wk.venue==keys[0])&(wk.era==keys[1])&(wk.inputs==keys[2])&(wk.calendar==keys[3])&(wk.circles==r.Index)]
            known=w[(w['size']==5)&w.net.notna()];assert len(known)==r.five_known and np.isclose(known.net.median(),r.five_median,equal_nan=True)
            assert known.orders.eq(0).sum()==r.five_no_trades and (known.net>1e-8).sum()==r.five_positive
    primary=scores.query("inputs=='operational' and calendar=='all_weekdays'");past={'2013_18':'2013–2018','2019_21':'2019–2021','2022_24':'2022–2024','late_2025':'2025 – март 2026'}
    fig,axes=plt.subplots(3,1,figsize=(10,9.2),layout='constrained',height_ratios=(1,1,1.1));colors=('#155175','#24886b','#d07a30','#773c88');x=np.arange(4)
    for (era,name),color in zip(past.items(),colors):
        q=primary[(primary.venue=='M1_range')&(primary.era==era)].sort_values('circles')
        axes[0].plot(x,q.five_median,marker='o',lw=2,color=color,label=name);axes[1].plot(x,q.orders_per_date,marker='o',lw=2,color=color)
    axes[0].set_title('A. Spot M1, медиана полностью видимой пятидневной недели',loc='left');axes[0].set_ylabel('USD / унция');axes[0].legend(ncols=4,fontsize=9,loc='lower right')
    axes[1].set_title('Б. Spot M1, сколько ордеров допускает фильтр',loc='left');axes[1].set_ylabel('Ордеров / будний день');axes[1].set_ylim(bottom=-.07)
    gc=primary[primary.venue=='GC_sampled'];ax=axes[2]
    for era,label,color in [('spring','Апрель – май','#24886b'),('summer','Июнь – 1 сентября','#155175'),('september','2–25 сентября','#af503a')]:
        q=gc[gc.era.eq(era)].sort_values('circles');ax.plot(x,q.five_median,marker='o',lw=2,color=color,label=f'{label} ({q.five_known.iat[0]} нед.)');ax.annotate(f'{q.five_median.iat[-1]:+.2f}',(3,q.five_median.iat[-1]),xytext=(7,0),textcoords='offset points',fontsize=9,color=color)
    ax.set_title('В. Исходная карта GC, медиана полностью видимой пятидневной недели',loc='left');ax.set_ylabel('USD / унция');ax.legend(ncols=3,fontsize=9,loc='lower left',bbox_to_anchor=(0.,.25))
    for a in axes:
        a.spines[['top','right']].set_visible(False);a.grid(axis='y',alpha=.2);a.set_xlim(-.10,3.28);a.axhline(0,color='0.5',lw=.7);a.set_xticks(x,['Исходный','4 × 0.45','8 × 0.45','16 × 0.45'])
    fig.suptitle('Сколько расходов покрывает четверть предыдущего диапазона',fontsize=16);fig.savefig(DEST/'width_and_frequency.png',dpi=150);plt.close(fig)
    group=risk[(risk.source=='sampled')&(risk.split=='test')].set_index('circles');assert group.at[0,'orders']==94 and group.at[16,'orders']==84
    files=['phase_inputs.parquet','scores.csv','weeks.csv','matched.csv','annual.csv','native_risk.csv','width_and_frequency.png'];sha={k:hashlib.sha256((DEST/k).read_bytes()).hexdigest() for k in files}
    (DEST/'verification.json').write_text(json.dumps(dict(score_rows=len(scores),matched_rows=len(null),cost=COST,thresholds=list(CIRCLES),permutations=DRAWS,sha256=sha),indent=2),encoding='utf8')


if __name__=='__main__':run()
