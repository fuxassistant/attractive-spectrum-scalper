"""Bridge only quiet receive intervals as an explicit sensitivity for historical risk scales."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from experiments.small_take_player.inputs import book
from .gru_gap_sensitivity import quotes,bounds
from .gru_horizon import ROOT,BASE,CAND
from .gru_management import protect
from .gru_management_scores import weekly,sum_complete
from .diagnostics import conf


def one(pair):
    day,z=pair;q=book(day);out=[]
    for tol in (60,300):
        data=quotes(q,tol)
        for _,r in z.iterrows():
            rec=dict(day=day,entry=r.entry,tolerance=tol)
            for arm in CAND:
                if np.isfinite(r[arm]):rec[arm]=r[arm];continue
                barrier=r[arm+'_distance'];gap=r[arm+'_width'];rec[arm]=protect(data,r.entry,r.parent_signal,r.parent_exit,r.side,r.entry_px,barrier,gap)[0]
            out.append(rec)
    return out


def run():
    h=pd.read_parquet(ROOT/'paths.parquet');f=pd.read_parquet(BASE/'paths.parquet',columns=['entry','entry_px','parent_signal']);h=h.merge(f,on='entry',validate='one_to_one')
    missing=h[list(CAND)].isna().any(axis=1);cal=pd.read_csv(BASE/'calendar.csv').set_index('day');summary=[]
    with ThreadPoolExecutor(2) as pool:adjust=pd.DataFrame([r for group in pool.map(one,h[missing].groupby('day')) for r in group])
    for tol in (15,60,300):
        g=h[['day','entry','parent',*CAND]].copy().set_index('entry')
        if tol>15:
            r=adjust[adjust.tolerance.eq(tol)].set_index('entry');g.loc[r.index,list(CAND)]=r[list(CAND)]
        d=g.groupby('day').agg(sum_complete).reindex(cal.index);d.loc[~d.index.isin(h.day)]=0.;d=d.where(cal.parent_known,np.nan)
        for label,days in [('all',d),('late',d[d.index>='2026-06-01'])]:
            w=weekly(days);common=w.dropna();known=days.dropna();
            for arm in ['parent',*CAND]:
                delta=w[arm]-w.parent;lo,hi=conf(delta.dropna());lb,ub=bounds(w[arm])
                v=days[arm]-days.parent
                summary.append(dict(period=label,tolerance=tol,arm=arm,own_days=days[arm].count(),own_weeks=w[arm].count(),total_weeks=len(w),
                    own_med=w[arm].median(),unknown_lower=lb,unknown_upper=ub,common_days=len(known),common_weeks=len(common),common_cash=known[arm].sum(),
                    common_day_diff=(known[arm]-known.parent).sum(),common_median=common[arm].median(),common_parent_median=common.parent.median(),
                    daily_pair_diff=v.sum(),weekly_paired_diff=delta.median(),week_ci_lo=lo,week_ci_hi=hi))
    adjust.to_parquet(ROOT/'gap_paths.parquet',index=False);pd.DataFrame(summary).to_csv(ROOT/'gap_bounds.csv',index=False)
    (ROOT/'gap_verification.json').write_text(json.dumps(dict(replayed_unique=int(missing.sum()),replayed_dates=h[missing].day.nunique(),
          known_strict_paths_fixed=True,training_spreads_and_volatility_kept_at_strict_baseline=True,do_not_bridge_native_epoch_or_invalid=True),indent=2))


if __name__=='__main__':run()
