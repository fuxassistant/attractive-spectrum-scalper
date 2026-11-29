"""Compare independent Renko exit clocks on exactly the same nonoverlapping real entries."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;RUN=HERE.parent
sys.path.insert(0,str(RUN/'small_models'))
from assess import evaluate,admit


def main():
    d=pd.read_parquet(RUN/'small_bricks/meta.parquet',columns=['origin_id','date','symbol','signal_ns','priority','side','entry_ns',
                        'scale','exit_ns','fold_id'])
    native=pd.read_parquet(HERE/'labels.parquet')
    d=d.merge(native,on='origin_id',validate='one_to_one')
    with np.load(RUN/'small_bricks/arrays.npz') as a:
        np.testing.assert_array_equal(a['origin_id'],d.origin_id)
        for src,dest in [('cash_follow','follow_0'),('cash_invert','opp_0')]:d[dest]=a[src].ravel()
    d=d.rename(columns={'exit_ns':'exit_0'})
    keys=['date','symbol','signal_ns','side']
    old=pd.read_parquet(RUN.parent/'gc_session_trend_20261124/data/opportunities.parquet',columns=[*keys,'scale','exit_ns','follow','short','long'])
    parity={}
    for c in [2,5]:
        comp=old[old.scale.eq(c)].copy()
        comp['inv']=np.where(comp.side>0,comp.short,comp.long)
        comp=comp[[*keys,'exit_ns','follow','inv']].drop_duplicates()
        assert not comp.duplicated(keys).any()
        m=d.merge(comp,on=keys,validate='many_to_one')
        assert len(m)>100
        np.testing.assert_array_equal(m[f'exit_{c}'],m.exit_ns)
        np.testing.assert_allclose(m[f'follow_{c}'],m.follow,equal_nan=True,atol=1e-6)
        np.testing.assert_allclose(m[f'opp_{c}'],m.inv,equal_nan=True,atol=1e-6)
        parity[str(c)]=len(m)
    p=pd.read_parquet(RUN/'small_models/trained/lstm_fast/predictions.parquet',columns=['origin_id','p_follow'])
    g=d[d.fold_id.ge(0)].merge(p,on='origin_id',validate='one_to_one').sort_values(['signal_ns','priority','origin_id'])
    signal=g.signal_ns.to_numpy()
    ends=g[['exit_0','exit_2','exit_5']].to_numpy()
    reservation=np.where(ends<0,signal[:,None]+901*10**9,ends).max(1)
    picked=admit(signal,reservation,np.ones(len(g),np.int8));s=g[picked].copy()
    known=s[['follow_0','follow_2','follow_5']].notna().all(1)
    k=s[known];results=[]
    for name,act in [('follow',np.ones(len(k))),('always_invert',-np.ones(len(k))),('frozen_fast',np.where(k.p_follow>=.5,1,-1))]:
        original=np.where(act==1,k.follow_0,k.opp_0)
        for c in [0,2,5]:
            f=k[f'follow_{c}'];i=k[f'opp_{c}'];cash=np.where(act==1,f,i)
            gross=act*(f-i)/2;cost=-(f+i)/2
            weekly=pd.Series(cash-original,index=k.index).groupby(k.fold_id).sum().reindex(range(44),fill_value=0)
            lo,hi=evaluate.ci(weekly)
            assert np.isclose(cash.sum(),gross.sum()-cost.sum())
            results.append(dict(model=name,exit_re=c,slots=len(s),known=len(k),unknown=len(s)-len(k),
                net=cash.sum(),gross=gross.sum(),spread=cost.sum(),abs_mid=gross.abs().mean(),break_even=.5*(1+cost.sum()/gross.abs().sum()),
                hold_median_s=((k[f'exit_{c}']-k.entry_ns)/10**9).median(),delta=weekly.sum(),lo=lo,hi=hi,
                previously_profitable_delta=(cash-original)[original>0].sum(),previously_losing_delta=(cash-original)[original<0].sum()))
    pd.DataFrame(results).to_csv(HERE/'matched_entries.csv',index=False)
    (HERE/'overlap_verification.json').write_text(json.dumps(dict(identical_coarse_cross_archive_fills=parity,
        outer=len(g),reservations=len(s),known_all_three=len(k)),indent=2))
    print(pd.DataFrame(results).query("model=='follow'")[['slots','known','exit_re','net','hold_median_s','break_even']].round(3).to_string(index=False))


if __name__=='__main__':main()
