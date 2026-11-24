"""Activity decomposed into executable excursions, return to a wall and direction at contact."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score,brier_score_loss
from . import engine,context
from .engine import OUT

TARGETS=("any_payable","inward_payable","outward_payable","two_sided_payable","center_before_stop")
def mark(bid,ask,good,side,width,lo,hi,fee):
    # Price decision is made on t, reference fill on t+1, later liquidation BBO t+2..t+61.
    if len(good)<2 or not good[1]:
        return [np.nan]*5
    long,short=ask[1],bid[1]
    up=down=False
    reached=np.nan
    mid=(lo+hi)/2
    stop=lo-.12*width if side==1 else hi+.12*width
    complete=len(good)==62
    for j in range(2,len(good)):
        if not good[j]:
            complete=False
            break
        up |= bid[j]-long>=fee+.1-1e-8
        down |= short-ask[j]>=fee+.1-1e-8
        price=bid[j] if side==1 else ask[j]
        if np.isnan(reached) and side*(price-mid)>=0:
            reached=1.
        elif np.isnan(reached) and side*(price-stop)<=0:
            reached=0.
    def status(v):
        return 1. if v else (0. if complete else np.nan)
    return [status(up or down),status(up if side==1 else down),status(down if side==1 else up),
            status(up and down),float(0 if np.isnan(reached) and complete else reached)]


def run():
    d=pd.read_parquet(OUT/"contact_values.parquet")
    labels=np.full((len(d),len(TARGETS)),np.nan)
    for date,g in d.groupby("date"):
        path=(context.ROOT if date>="2026-08-01" else OUT/"feb_days")/date
        day=context.load_day(path.resolve())
        t=day["t_ns"]
        for r in g.itertuples():
            birth=t.searchsorted(r.anchor_ns-engine.SECOND)
            i=t.searchsorted(t[birth]+r.delay*engine.SECOND)
            stop=min(len(t),i+62)
            valid=(day["quote_valid"][i:stop] & (day["epoch"][i:stop]==day["epoch"][i]) &
                   ((t[i:stop]-t[i])==np.arange(stop-i)*engine.SECOND))
            labels[r.Index]=mark(day["bid"][i:stop],day["ask"][i:stop],valid,r.side,r.width,day["B"][birth],day["C"][birth],engine.FEE)
    rows=[]
    for name,features in [("geometry",context.GROUPS["geometry"]),("rich",context.FEATURES)]:
        x=d[["side","delay","width","room","expense",*features]]
        for k,target in enumerate(TARGETS):
            y=labels[:,k]
            train=d.date.between("2026-08-20","2026-08-25") & np.isfinite(y)
            m=ExtraTreesClassifier(n_estimators=16,min_samples_leaf=12,max_depth=5,random_state=941)
            m.fit(x[train],y[train])
            if len(m.classes_)<2: continue
            score=m.predict_proba(x)[:,1]
            gate=np.quantile(score[d.date=="2026-08-26"],.70)
            for period,mask in [("aug",d.date>="2026-08-27"),("feb",d.date<"2026-03")]:
                known=mask&np.isfinite(y)
                high=known&(score>=gate)
                rows.append(dict(period=period,model=name,target=target,eligible=mask.sum(),known=known.sum(),
                   unknown=(mask&~known).sum(),base_rate=y[known].mean(),high_count=high.sum(),
                   high_rate=y[high].mean() if high.any() else np.nan,
                   auc=roc_auc_score(y[known],score[known]) if np.unique(y[known]).size>1 else np.nan))
    pd.DataFrame(rows).to_csv(OUT/"mobility.csv",index=False)

if __name__=="__main__": run()
