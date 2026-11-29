"""Show the difference between ranking a deep GC limit's fill and its financial advantage."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .passive import DEST,DAYS
from .paths import BASE


def run():
    dest=DEST/'learning';p=pd.read_parquet(dest/'forecasts.parquet').query("cadence=='frozen' and variant=='flow_book' and method=='1.0_15'")
    train=pd.read_parquet(BASE/'predictions.parquet').query("model=='geometry' and split=='train'").prob
    p=p[p.prob.ge(train.quantile(.25))];dates=json.loads((DEST/'protocol.json').read_text())['all_dates']
    z=pd.concat([pd.read_parquet(DAYS/(d+'.parquet'),columns=['id','depth','ttl','status','pnl','market']) for d in dates])
    f=p.merge(z.query('ttl==15 and depth==1')[['id','status','pnl','market']],on='id',validate='one_to_one')
    f['fill_rate']=f.status.eq('filled').astype(float);f['delta']=f.pnl-f.market
    edges=[0,.1,.2,.35,.5,1.];f['bucket']=pd.cut(f.fill_probability,edges,right=False,include_lowest=True)
    labels=['<10%','10–20%','20–35%','35–50%','≥50%'];out=[];rng=np.random.default_rng(291129)
    for (split,bin_no),v in f.groupby(['split',f.bucket.cat.codes]):
        week=pd.to_datetime(v.day).dt.to_period('W-SUN');known=v[v.delta.notna()]
        sums=known.delta.groupby(week[known.index]).agg(['sum','count']);n=len(sums)
        lo=hi=np.nan
        if n>=4:
            j=rng.integers(n,size=(4000,n));means=sums['sum'].to_numpy()[j].sum(axis=1)/sums['count'].to_numpy()[j].sum(axis=1);lo,hi=np.quantile(means,[.025,.975])
        out.append(dict(split=split,bin_no=bin_no,label=labels[bin_no],n=len(v),weeks=n,expected_fill=v.fill_probability.mean(),
             actual_fill=v.fill_rate.mean(),known_money=len(known),expected_increment=known.decomposed.mean(),actual_increment=known.delta.mean(),lo=lo,hi=hi))
    table=pd.DataFrame(out);table.to_csv(dest/'fill_vs_money.csv',index=False);g=table[table.split.eq('test')].set_index('bin_no').reindex(range(5));ix=np.arange(5)
    fig,(ax,cx)=plt.subplots(2,1,figsize=(8.7,6.6),sharex=True,gridspec_kw={'height_ratios':[1,1]})
    ax.bar(ix-.17,g.expected_fill*100,.32,label='Средний прогноз',color='#b4ccd4');ax.bar(ix+.17,g.actual_fill*100,.32,label='Фактически исполнено',color='#266c77')
    for i,r in g.iterrows():
        if pd.notna(r.n):ax.text(i,max(r.expected_fill,r.actual_fill)*100+2,f'n={int(r.n)}',ha='center',fontsize=8)
    ax.set_ylim(0,max(85,100*g.actual_fill.max()+14));ax.set_ylabel('Доля приказов, %');ax.legend(fontsize=9);ax.set_title('Успеет ли лимит исполниться за 15 секунд?',loc='left')
    cx.axhline(0,c='#555',lw=.8);cx.scatter(ix,g.actual_increment,c='#254f63',s=48,label='Фактическая добавка')
    for i,r in g.dropna(subset=['lo','hi']).iterrows():cx.vlines(i,r.lo,r.hi,color='#7398a8',lw=2)
    cx.plot(ix,g.expected_increment,marker='s',c='#ac7144',lw=1.2,label='Прогноз добавки к рынку')
    cx.set_xticks(ix,labels);cx.set_xlabel('Прогноз вероятности исполнения перед отправкой');cx.set_ylabel('USD/oz на исходный сигнал')
    cx.set_title('Сколько даст лимит сверх немедленного рыночного входа?',loc='left');cx.legend(fontsize=8)
    for a in (ax,cx):a.grid(axis='y',alpha=.2)
    fig.suptitle('Лимит на 1 USD глубже · июнь — 1 сентября · GC',fontsize=14,x=.53)
    fig.text(.10,.01,'Границы для денег — ресэмплирование недель. Одна строка на сигнал до ограничения капитала.',fontsize=8,color='#45525a')
    fig.tight_layout(rect=[0,.03,1,.96]);fig.savefig(dest/'fill_vs_money.png',dpi=145,bbox_inches='tight');plt.close(fig)


if __name__=='__main__':run()
