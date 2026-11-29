"""Honor the original acquired contract; make an optional zero-delay exit decision at its fill."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from experiments.small_take_player.inputs import book
from .gru_initial import BASE,ROOT,NS,LAT
from .gru_management_scores import weekly,sum_complete


def prices(pair):
    day,f=pair;q=book(day);t=q.available_ns.to_numpy();b=q.bid_nano.to_numpy()/1e9;a=q.ask_nano.to_numpy()/1e9
    ok=q.valid.to_numpy()&(a>b)&(b>0)&q.bid_size.gt(0).to_numpy()&q.ask_size.gt(0).to_numpy()
    ep=q.epoch.to_numpy();reset=np.r_[True,(np.diff(t)>15*NS)|(ep[:-1]!=ep[1:])|(ok[:-1]!=ok[1:])];seg=np.where(ok,np.cumsum(reset),-1);out=[]
    for r in f.itertuples():
        i=t.searchsorted(r.entry,'right')-1;j=t.searchsorted(r.entry+LAT,'right')-1
        good=j>=i>=0 and seg[i]>=0 and seg[i]==seg[j] and t[-1]>=r.entry+LAT and r.entry+LAT-t[j]<=15*NS
        if good:
            assert np.isclose(r.entry_px,a[i] if r.side==1 else b[i]);cash=r.side*((b[j] if r.side==1 else a[j])-r.entry_px)
        else:cash=np.nan
        out.append(dict(day=day,entry=r.entry,scratch=cash))
    return out


def run():
    f=pd.read_parquet(BASE/'paths.parquet');dest=ROOT/'scratch_fills.parquet'
    if not dest.exists():
        with ThreadPoolExecutor(2) as pool:s=pd.DataFrame([r for v in pool.map(prices,f.groupby('day')) for r in v]);s.to_parquet(dest,index=False)
    s=pd.read_parquet(dest);p=pd.read_parquet(ROOT/'entry_forecasts.parquet').query("view=='entry' and cadence=='daily'")
    x=f[['day','entry','parent']].merge(s,on=['day','entry'],validate='one_to_one').merge(p[['entry','p_reach','n_train']],on='entry',validate='one_to_one')
    x['take_low']=x.p_reach.le(.45)&x.n_train.ge(80);x['low_scratch']=x.scratch.where(x.take_low,x.parent);cal=pd.read_csv(BASE/'calendar.csv').set_index('day')
    d=x.groupby('day')[['parent','scratch','low_scratch']].agg(sum_complete).reindex(cal.index);d.loc[~d.index.isin(x.day)]=0.;d=d.where(cal.parent_known,np.nan);out=[]
    for name,lo,hi in [('all','0000','9999'),('apr_may','2026-04-01','2026-05-31'),('late','2026-06-01','9999')]:
        v=d[(d.index>=lo)&(d.index<=hi)];common=v.dropna();w=weekly(v).dropna();cuts=x[x.day.isin(common.index)&x.take_low]
        for arm in d:out.append(dict(period=name,arm=arm,days=len(common),weeks=len(w),cash=common[arm].sum(),median_week=w[arm].median(),paired_median=(w[arm]-w.parent).median(),
             delta=(common[arm]-common.parent).sum(),if_low_n=len(cuts),if_low_days=cuts.day.nunique(),low_initial_cost=cuts.scratch.sum(),low_parent=cuts.parent.sum()))
    pd.DataFrame(out).to_csv(ROOT/'scratch_accounts.csv',index=False)


if __name__=='__main__':run()
