"""Secondary paired target audit: mobility, one crossing, two crossings before frozen range break."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import roc_auc_score
from .context import GROUPS
from .evaluate import OUT, CAL, TEST

def run():
    a=pd.read_parquet(OUT/"anchors.parquet").query("eligible").copy()
    groups={"geometry":GROUPS["geometry"],"exact":GROUPS["geometry"]+GROUPS["vwap"],
            "rich":sum(GROUPS.values(),[])}
    train=a.date<CAL
    test=a.date.isin(TEST)
    rows=[]
    for m in [1,2]:
        event=a.traversals.ge(m)
        known=event|a.break_side.ne(0)|a.observed_seconds.eq(540)
        if m==2:
            assert np.array_equal(known,a.activity.notna())
        for name,cols in groups.items():
            x=a[cols].to_numpy('float32')
            use=train & known
            model=ExtraTreesRegressor(n_estimators=16,max_depth=5,min_samples_leaf=max(6,int(use.sum()/30)),
                                      random_state=229,n_jobs=2).fit(x[use],event[use])
            pred=model.predict(x)
            high=pred>=np.quantile(pred[train],.65)
            for key,period in [("aug_test",test),("aug27",a.date.eq(TEST[0])),("aug28",a.date.eq(TEST[1]))]:
                z=known&period
                unresolved=period&~known
                hit=(z&event).sum()
                rows.append(dict(target=m,model=name,cohort=key,eligible=period.sum(),known=z.sum(),censored=unresolved.sum(),
                    hits=hit,observed_rate=event[z].mean(),lower_rate=hit/period.sum(),
                    upper_rate=(hit+unresolved.sum())/period.sum(),high_n=(z&high).sum(),high_rate=event[z&high].mean(),
                    auc=roc_auc_score(event[z],pred[z]) if event[z].nunique()>1 else np.nan))
    pd.DataFrame(rows).to_csv(OUT/"activity_sensitivity.csv",index=False)
    # Single-variable descriptive cuts fixed by training medians; show every bin, not winners.
    strata=[]
    for field in ("width_ticks","spread_over_width","efficiency_60s","vwap_exact_300s_volume_rate","fft_mid_change_32s_entropy"):
        available=a[field+"__known"].astype(bool) if field+"__known" in a else a[field].notna()
        cut=float(a.loc[train & available,field].median())
        for level,match in [("below",a[field]<cut),("above_or_equal",a[field]>=cut)]:
            for count in [1,2]:
                selected=test&available&match
                event=a.traversals.ge(count)
                known=event|a.break_side.ne(0)|a.observed_seconds.eq(540)
                ok=selected&known
                n=selected.sum()
                h=(event&selected).sum()
                miss=(selected&~known).sum()
                strata.append(dict(field=field,cut=cut,level=level,traversals=count,n=n,known=ok.sum(),hits=h,
                    observed_rate=h/max(1,ok.sum()),bound_low=h/max(1,n),bound_high=(h+miss)/max(1,n)))
    pd.DataFrame(strata).to_csv(OUT/"activity_strata.csv",index=False)
if __name__=="__main__":
    run()

