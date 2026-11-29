"""Compare resolved repeat approaches with first approaches in comparable past-observed states."""
import numpy as np
import pandas as pd
from .gru_stop_state import ROOT


def interval(g):
    if g.week.nunique()<4:return np.nan,np.nan
    by=g.groupby('week')[['weight','weighted']].sum().sort_index();rng=np.random.default_rng(29326);n=len(by)
    start=rng.integers(n,size=(2999,(n+1)//2));ix=((start[:,:,None]+np.arange(2))%n).reshape(len(start),-1)[:,:n]
    samples=by.weighted.to_numpy()[ix].sum(axis=1)/by.weight.to_numpy()[ix].sum(axis=1)
    return np.quantile(samples,[.025,.975])


def run():
    raw=pd.read_parquet(ROOT/'states.parquet');valid=raw[raw.poi_known.eq(1)&raw.close.notna()&raw.hold.notna()&raw.future_first_g.ne(-2)].copy()
    valid['age_minutes']=np.expm1(valid.age)/60.;valid['g']=np.exp(valid.log_g);valid['spread']=np.exp(valid.log_spread)
    valid['age_bin']=pd.cut(valid.age_minutes,[-np.inf,10,30,60,np.inf],labels=False);valid['g_bin']=pd.cut(valid.g,[-np.inf,2.,4.,np.inf],labels=False)
    valid['week']=pd.to_datetime(valid.day).dt.to_period('W-SUN').astype(str);valid['heavy']=valid.spaced_retests.ge(2)
    valid['risk']=valid.future_first_g.eq(-1);valid['gain']=valid.close-valid.hold;valid['better']=valid.gain.gt(1e-8)
    rows=[];diffs=[]
    for period,days in [('all',valid),('apr_may',valid[valid.day.between('2026-04-01','2026-05-31')]),('late',valid[valid.day>='2026-06-01'])]:
        # Repeat and first visits are compared within the same side, session, age and observed volatility.
        df=days[days.spaced_retests.ne(1)].copy();groups=['side','phase','age_bin','g_bin'];cell=df.groupby(groups,observed=True)
        for outcome in ['risk','better','gain']:
            impacts=[];pairs=0
            for key,z in cell:
                repeated=z[z.heavy];first=z[~z.heavy]
                if min(len(repeated),len(first))<2:continue
                n=min(len(repeated),len(first));pairs+=n
                for p,sign in [(repeated,1),(first,-1)]:
                    w=n/len(p);a=p[['week']].copy();a['weight']=.5*w;a['weighted']=w*sign*p[outcome].to_numpy();impacts.append(a)
            if not impacts:continue
            total=pd.concat(impacts);lo,hi=interval(total);raw_gap=df.loc[df.heavy,outcome].mean()-df.loc[~df.heavy,outcome].mean()
            rows.append(dict(period=period,outcome=outcome,repeat=int(df.heavy.sum()),first=int((~df.heavy).sum()),equiv_pairs=pairs,
                raw_difference=raw_gap,matched_difference=total.weighted.sum()/total.weight.sum(),ci_lo=lo,ci_hi=hi,matched_weeks=total.week.nunique()))
    pd.DataFrame(rows).to_csv(ROOT/'retest_matched.csv',index=False)


if __name__=='__main__':run()
