"""Concentration of the marginal cash from modifying observations on the same stop state."""
import numpy as np
import pandas as pd
from .gru_stop_runtime import ROOT,CANON,BASE
from .gru_management_scores import weekly,sum_complete
from .diagnostics import conf


def run():
    f=pd.read_parquet(BASE/'paths.parquet').set_index('entry');s=pd.read_parquet(CANON/'states.parquet').set_index('entry');cal=pd.read_csv(BASE/'calendar.csv').set_index('day')
    p=pd.concat([pd.read_parquet(CANON/'forecasts.parquet'),pd.read_parquet(ROOT/'forecasts.parquet'),pd.read_parquet(ROOT/'mosaic/forecasts.parquet')],ignore_index=True)
    p=p[p.cadence.eq('daily')];choice=p.pivot(index='entry',columns='view',values='ev').gt(1e-8).reindex(s.index,fill_value=False);choice['hold']=False
    cash=pd.DataFrame(index=f.index);cash['day']=f.day
    for name in choice:
        z=f.vol.copy();z.loc[s.index]=s.close.where(choice[name],s.hold);cash[name]=z
    daily=cash.groupby('day').agg(sum_complete).reindex(cal.index);daily.loc[~daily.index.isin(f.day)]=0.;daily=daily.where(cal.parent_known,np.nan);g=s.close-s.hold;stats=[];records=[]
    for period,lo,hi in [('all','0000','9999'),('apr_may','2026-04-01','2026-05-31'),('late','2026-06-01','9999')]:
        d=daily[(daily.index>=lo)&(daily.index<=hi)].dropna();all_days=daily[(daily.index>=lo)&(daily.index<=hi)];w=weekly(all_days).dropna()
        for current,comp in [('full','hold'),('clock','full'),('trend_bricks','clock'),('real_map','trend_bricks'),('real_sequence','real_map'),('real_sequence','full'),('real_sequence','shift_sequence'),('real_sequence','hold')]:
            dv=d[current]-d[comp];ww=w[current]-w[comp];lower,upper=conf(ww);ids=s.index[s.day.isin(d.index)&g.notna()];old=choice.loc[ids,comp];new=choice.loc[ids,current]
            add=new&~old;skip=old&~new;added=g.loc[add[add].index];avoided=-g.loc[skip[skip].index];assert np.isclose(added.sum()+avoided.sum(),dv.sum(),atol=1e-6)
            stats.append(dict(period=period,view=current,compare=comp,days=len(d),weeks=len(w),known_states=len(ids),both_close=(new&old).sum(),unchanged=(new==old).sum(),
                 extra_close=add.sum(),extra_close_cash=added.sum(),avoided_close=skip.sum(),avoided_close_cash=avoided.sum(),common_increment=dv.sum(),
                 paired_median_week=ww.median(),pair_lo=lower,pair_hi=upper,positive_days=dv.gt(1e-8).sum(),negative_days=dv.lt(-1e-8).sum(),
                 best_day=dv.max(),best_3=dv.nlargest(3).sum(),without_best3=dv.sum()-dv.nlargest(3).sum(),without_worst3=dv.sum()-dv.nsmallest(3).sum()))
            records.append(pd.DataFrame(dict(day=d.index,period=period,view=current,compare=comp,increment=dv.to_numpy())))
    pd.DataFrame(stats).to_csv(ROOT/'additions.csv',index=False);pd.concat(records).to_csv(ROOT/'daily_additions.csv',index=False)


if __name__=='__main__':run()
