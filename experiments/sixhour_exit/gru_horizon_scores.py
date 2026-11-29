"""Evaluate the predeclared longer-horizon protection family on the same shadow entries."""
import json
import numpy as np
import pandas as pd
from .gru_horizon import ROOT,BASE,CAND
from .gru_management_scores import sum_complete,weekly
from .gru_management_detail import drawdown
from .diagnostics import conf


def run():
    h=pd.read_parquet(ROOT/'paths.parquet');base=pd.read_parquet(BASE/'paths.parquet');
    h=h.merge(base[['entry','vol','poi_trail']],on='entry',validate='one_to_one');arms=['parent','vol','poi_trail',*CAND]
    cal=pd.read_csv(BASE/'calendar.csv').set_index('day');d=h.groupby('day')[arms].agg(sum_complete).reindex(cal.index)
    d.loc[~d.index.isin(h.day)]=0.;d=d.where(cal.parent_known,np.nan);assert np.allclose(d.parent[cal.parent_known],cal.native_parent[cal.parent_known],atol=1e-6);d.to_csv(ROOT/'daily.csv')
    scores=[];wk=[];effects=[]
    for period,lo,hi in [('all','0000','9999'),('early','0000','2026-03-31'),('apr_may','2026-04-01','2026-05-31'),
                         ('apr_on','2026-04-01','9999'),('late','2026-06-01','9999'),('jun_sep1','2026-06-01','2026-09-01'),('sep_after','2026-09-02','9999')]:
        ds=d[(d.index>=lo)&(d.index<=hi)];w=weekly(ds);common=w.dropna();days=ds.dropna()
        tmp=w.copy();tmp['period']=period;wk.append(tmp.reset_index(names='week'));g=h[h.day.between(lo,hi)]
        for a in arms:
            diff=w[a]-w.parent;complete=diff.dropna();low,high=conf(complete);n=len(w);v=w[a];
            inscope=g.day.isin(days.index);chg=g[a]-g.parent
            scores.append(dict(period=period,arm=a,dates=len(ds),own_days=ds[a].count(),weeks=n,own_weeks=v.count(),
                own_median=v.median(),own_sum=ds[a].sum(),common_days=len(days),common_weeks=len(common),common_median=common[a].median(),common_sum=days[a].sum(),
                common_wins=(common[a]>1e-8).sum(),positive_days=(days[a]>1e-8).sum(),negative_days=(days[a]<-1e-8).sum(),
                worst_day=days[a].min(),common_drawdown=drawdown(days[a].to_numpy()),common_without3=days[a].sum()-days[a].nlargest(3).sum(),
                paired_median=complete.median(),pair_ci_lo=low,pair_ci_hi=high,unknown_med_lo=v.fillna(-np.inf).median(),unknown_med_hi=v.fillna(np.inf).median(),
                common_pair_sum=chg[inscope].sum(),common_pair_week=(common[a]-common.parent).median()))
            if a not in CAND:continue
            z=g[g[a].notna()&g.parent.notna()];r=z[z[a+'_reason'].eq(1)]
            charge=r[a]-r.parent;valid_param=z[a+'_distance'].notna();active=z[a+'_active'].ge(0);closed=z[a+'_reason'].eq(1)
            effects.append(dict(period=period,arm=a,opens=len(g),pairs=len(z),with_scale=int(valid_param.sum()),activated=int(active.sum()),early=int(closed.sum()),
                 median_threshold=z.loc[valid_param,a+'_distance'].median(),median_width=z.loc[valid_param,a+'_width'].median(),
                 saved=int((charge>1e-8).sum()),damaged=int((charge<-1e-8).sum()),gross_saved=charge[charge>0].sum(),gross_lost=charge[charge<0].sum(),net_increment=charge.sum()))
    pd.DataFrame(scores).to_csv(ROOT/'scores.csv',index=False);pd.DataFrame(effects).to_csv(ROOT/'effects.csv',index=False);pd.concat(wk).to_csv(ROOT/'weeks.csv',index=False)
    m=pd.read_parquet(ROOT/'calibration.parquet');assert (m.latest<m.cutoff).all();assert (h.far_pub<=h.entry).all() and (h.far_shift_pub<=h.entry).all()
    (ROOT/'verification.json').write_text(json.dumps(dict(clocks=len(cal),opens=len(h),history_rows=len(m),cutoff_errors=0,landmark_availability_errors=0,
        parent_endpoint_matches_every_known_day=True,full_path_histories=int(h.parent_draw.notna().sum())),indent=2))


if __name__=='__main__':run()
