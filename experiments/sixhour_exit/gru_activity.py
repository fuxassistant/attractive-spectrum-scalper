"""Count real opportunities to enter and subsequently to protect, including inactive dates."""
import numpy as np
import pandas as pd
from .gru_stop_runtime import ROOT,CANON,BASE


def run():
    f=pd.read_parquet(BASE/'paths.parquet');s=pd.read_parquet(CANON/'states.parquet');r=pd.read_parquet(ROOT/'features.parquet');s=s.merge(r[['entry','current_phase']],on='entry',validate='one_to_one');cal=pd.read_csv(BASE/'calendar.csv').set_index('day')
    stats=[];mechanics=[];phases=[]
    for period,lo,hi in [('all','0000','9999'),('apr_may','2026-04-01','2026-05-31'),('late','2026-06-01','9999')]:
        z=f[f.day.between(lo,hi)].copy();e=s[s.day.between(lo,hi)].copy();dates=cal.index[(cal.index>=lo)&(cal.index<=hi)]
        for mode,a in [('open',z),('stop',e)]:
            count=a.groupby('day').size().reindex(dates,fill_value=0);stats.append(dict(period=period,stage=mode,calendar=len(dates),events=len(a),days_active=count.gt(0).sum(),
                 days_two_or_more=count.ge(2).sum(),days_three_or_more=count.ge(3).sum(),mean=count.mean(),median=count.median(),p10=count.quantile(.1),p90=count.quantile(.9),maximum=count.max()))
        st=np.select([z.vol_reason.lt(0)|z.parent.isna(),z.scale.isna(),z.vol_reason.eq(1),z.vol_active.ge(0)],['unresolved','scale_unavailable','early','active_without_exit'],default='never_activated')
        for name,g in z.groupby(st):
            known=g[g.vol.notna()&g.parent.notna()];mechanics.append(dict(period=period,stage=name,n=len(g),both_known=len(known),native_parent_cash=known.parent.sum(),native_vol_cash=known.vol.sum(),
                 winning_parent=known.parent.gt(1e-8).sum(),median_parent=known.parent.median(),p10_parent=known.parent.quantile(.1),p90_parent=known.parent.quantile(.9),
                 median_g=known.scale.median(),median_holding_minutes=((known.parent_exit-known.entry)/60e9).median()))
        for phase,g in [('all',e),*list(e.groupby('current_phase'))]:
            sl=g.close-g.mark_g*g.scale;known=g[g.hold.notna()];d=known.hold-known.close
            phases.append(dict(period=period,phase=phase,n=len(g),paired=len(known),median_age_min=np.expm1(g.age).median()/60,
                 median_rest_min=((known.hold_end-known.now)/60e9).median(),p90_rest_min=((known.hold_end-known.now)/60e9).quantile(.90),
                 median_quote_mark=(g.mark_g*g.scale).median(),median_slip=sl.median(),p05_slip=sl.quantile(.05),p95_slip=sl.quantile(.95),
                 mean_hold_add=d.mean(),median_hold_add=d.median(),hold_better=d.gt(1e-8).mean()))
    pd.DataFrame(stats).to_csv(BASE/'activity.csv',index=False);pd.DataFrame(mechanics).to_csv(BASE/'activation_cost.csv',index=False);pd.DataFrame(phases).to_csv(ROOT/'phase_at_stop.csv',index=False)


if __name__=='__main__':run()
