"""Concentration, payoff tails, drawdown and POI distance relative to recent variation."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .gru_management import ROOT,ARMS
from .gru_management_scores import weekly


def drawdown(cash):
    curve=np.r_[0.,np.cumsum(cash)];return (np.maximum.accumulate(curve)-curve).max()


def run():
    f=pd.read_parquet(ROOT/'paths.parquet');d=pd.read_csv(ROOT/'daily.csv').set_index('day');stats=[];tails=[];level=[]
    for label,g1,d1 in [('all',f,d),('late',f[f.day>='2026-06-01'],d[d.index>='2026-06-01'])]:
        supported=d1.dropna();g=g1[g1.day.isin(supported.index)]
        for arm in d.columns:
            v=supported[arm];wins=v[v>1e-8];loss=v[v<-1e-8];week=weekly(d1).dropna()[arm];subset=g if arm in ARMS else None
            stats.append(dict(period=label,arm=arm,common_days=len(v),common_weeks=len(week),cash=v.sum(),median_week=week.median(),
              positive_weeks=(week>1e-8).sum(),positive_days=len(wins),negative_days=len(loss),inactive=(v.abs()<1e-8).sum(),
              day_p10=v.quantile(.10),day_p90=v.quantile(.90),worst_day=v.min(),best_day=v.max(),best3_sum=v.nlargest(3).sum(),
              net_without_best3=v.sum()-v.nlargest(3).sum(),day_close_drawdown=drawdown(v),
              trade_close_drawdown=drawdown(subset[arm]) if subset is not None else np.nan,trade_count=len(subset) if subset is not None else np.nan))
        for arm in ARMS:
            for bucket,mask in [('loss',g.parent.lt(-1e-8)),('flat',g.parent.abs().lt(1e-8)),('positive_lt_2g',g.parent.gt(1e-8)&g.parent.lt(2*g.scale)),
                                 ('positive_2g_4g',g.parent.ge(2*g.scale)&g.parent.lt(4*g.scale)),('positive_4g_plus',g.parent.ge(4*g.scale))]:
                z=g[mask];dlt=z[arm]-z.parent
                tails.append(dict(period=label,arm=arm,parent_outcome=bucket,count=len(z),parent_cash=z.parent.sum(),policy_cash=z[arm].sum(),
                         paired_diff=dlt.sum(),changed=(dlt.abs()>1e-8).sum()))
        r=g.copy();r['distance_g']=r.poi_dist/r.scale;r['distance_bin']=pd.cut(r.distance_g,[-np.inf,.5,1.,2.,np.inf],labels=['<0.5g','0.5-1g','1-2g','>2g'])
        for kind,z in r.groupby('distance_bin',observed=True):
            level.append(dict(period=label,band=kind,count=len(z),activated=z.poi_be_active.ge(0).sum(),median_distance=z.poi_dist.median(),
                    median_scale=z.scale.median(),poi_be_cash=z.poi_be.sum(),parent_cash=z.parent.sum(),
                    mean_be_diff=(z.poi_be-z.parent).mean(),mean_trail_diff=(z.poi_trail-z.parent).mean(),mean_vol_diff=(z.vol-z.parent).mean()))
    pd.DataFrame(stats).to_csv(ROOT/'concentration.csv',index=False);pd.DataFrame(tails).to_csv(ROOT/'tails.csv',index=False);pd.DataFrame(level).to_csv(ROOT/'distance.csv',index=False)
    w=weekly(d).dropna();x=np.arange(len(w));late=np.array([str(ix.start_time.date())>='2026-06-01' for ix in w.index])
    fig,(ax,bx)=plt.subplots(2,1,figsize=(10.3,6.8),gridspec_kw={'height_ratios':[1.25,1.]},layout='constrained')
    for arm,c,label in [('parent','#2e5269','Штатный выход'),('vol','#bc7548','Трейлинг по волатильности')]:
        ax.plot(x,w[arm],marker='o',ms=3.6,lw=1.3,color=c,label=f'{label} · медиана {w[arm].median():+.1f}');ax.axhline(w[arm].median(),c=c,lw=.6,ls='--')
    ax.axhline(0,c='#888',lw=.7);ax.grid(axis='y',alpha=.2);ax.legend(fontsize=9);ax.set_ylabel('USD / унция за неделю');ax.set_title('GC · совпадающие полностью наблюдаемые недели',loc='left',fontweight='bold')
    diff=w.vol-w.parent;bx.bar(x,diff,color=np.where(diff>0,'#417e70','#ab6c58'));bx.axhline(0,c='#555',lw=.7);bx.set_title('Добавка трейлинга к исходным сделкам',loc='left')
    if late.any():
        for panel in (ax,bx):panel.axvspan(np.flatnonzero(late)[0]-.5,len(w)-.5,color='#999',alpha=.07)
    for panel in (ax,bx):panel.set_xlim(-.6,len(w)-.4);panel.set_xticks(x[::3],[ix.start_time.strftime('%d.%m') for ix in w.index[::3]])
    bx.set_ylabel('Разница, USD / унция');bx.set_xlabel('Понедельник архивной недели · интервалы между точками могут включать пропуски');fig.savefig(ROOT/'common_weeks.png',dpi=125);plt.close(fig)


if __name__=='__main__':run()
