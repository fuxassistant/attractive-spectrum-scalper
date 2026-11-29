"""Compare timing of accepted-zone and elapsed-time policies on the identical parent book."""
import numpy as np
import pandas as pd
from .migration import DEST
from .migration_scores import book
from .scores import account
from .diagnostics import conf


def run():
    real=pd.read_parquet(DEST/'paths.parquet').query("scenario=='native100'")
    control=pd.read_parquet(DEST/'time_control.parquet').query("scenario=='native100'")
    base=real[real.split=='train'].prob;scores=[];weekly=[]
    for quantile in (.25,.75):
        for split,z in real[real.prob>=base.quantile(quantile)].groupby('split'):
            f=account(book(z,'old')).set_index('id');c=control.set_index('id').loc[f.index]
            assert np.allclose(f.old,c.old,equal_nan=True)
            weeks=pd.to_datetime(f.day).dt.to_period('W-SUN').astype(str)
            for name,m in [('all',np.ones(len(f),bool)),('both_published',f.published.ge(0)&c.published.ge(0)),
                           ('same_second',f.published.ge(0)&f.published.eq(c.published)),
                           ('real_later',f.published.ge(0)&c.published.ge(0)&f.published.gt(c.published))]:
                for arm in ['close','either','reverse','runner']:
                    d=(f[arm]-c[arm]).where(m,0.);complete=d.groupby(weeks).count()==d.groupby(weeks).size()
                    values=d.groupby(weeks).sum(min_count=1).where(complete).dropna()
                    lo,hi=conf(values)
                    scores.append(dict(quantile=quantile,split=split,matched=name,arm=arm,rows=len(f),n=int(np.asarray(m).sum()),
                        known_n=int(d[m].count()),mean_delta=d[m].mean(),weeks=len(values),weekly_delta_median=values.median(),
                        lo=lo,hi=hi,weekly_delta_sum=values.sum(min_count=1)))
                    weekly.append(values.rename('increment').reset_index().assign(quantile=quantile,split=split,matched=name,arm=arm))
    pd.DataFrame(scores).to_csv(DEST/'time_comparison.csv',index=False)
    pd.concat(weekly).to_csv(DEST/'time_comparison_weeks.csv',index=False)


if __name__=='__main__':run()
