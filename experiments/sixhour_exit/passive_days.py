"""Measure whether a positive total survives removing the largest one or three daily gains."""
import json
import numpy as np
import pandas as pd
from .passive import DEST


def run():
    daily=pd.read_csv(DEST/'full/daily.csv');base=daily[daily['quantile'].eq(.25)&daily.split.ne('train')].copy()
    base=base[((base.depth==-1)|(base.depth.eq(0)&base.ttl.eq(15))|(base.depth.eq(.5)&base.ttl.eq(15)))]
    base['policy']=np.select([base.depth.eq(-1),base.depth.eq(0)],['market','best_15s'],default='half_dollar_15s')
    tape=base[['day','split']].drop_duplicates();tape['day']=tape.day.astype(str)
    rows=pd.read_parquet(DEST/'learning/orders.parquet').query("quantile==.25 and target=='decomposed' and gate=='zero' and allow_wait==False")
    additions=[]
    for variant,cadence in [('geometry','frozen'),('geometry','daily'),('flow_book','weekly')]:
        x=rows[rows.variant.eq(variant)&rows.cadence.eq(cadence)]
        sums=x.groupby(['split','day'],as_index=False).agg(net=('pnl','sum'),unknown=('pnl',lambda v:v.isna().sum()),
                 fills=('status',lambda v:v.eq('filled').sum()))
        h=tape.merge(sums,on=['split','day'],how='left').fillna(dict(net=0,unknown=0,fills=0));h.net=h.net.where(h.unknown.eq(0))
        additions.append(h.assign(policy=variant+'_'+cadence))
    both=pd.concat([base[['day','split','net','unknown','fills','policy']],*additions],ignore_index=True);out=[]
    for (split,policy),g in both.groupby(['split','policy']):
        v=g.dropna(subset='net').sort_values('net',ascending=False);cash=v.net;great=cash.gt(1e-8);bad=cash.lt(-1e-8)
        out.append(dict(split=split,policy=policy,dates=len(g),known=len(v),positive_days=int(great.sum()),negative_days=int(bad.sum()),flat_days=int((~great&~bad).sum()),
            median_day=cash.median(),sum_known=cash.sum(),top_day=cash.iloc[0],best_date=v.day.iloc[0],worst_day=cash.iloc[-1],worst_date=v.day.iloc[-1],
            sum_without_best=cash.iloc[1:].sum(),sum_without_best_three=cash.iloc[3:].sum(),gross_winners=cash[great].sum(),
            share_winners_top_three=cash.head(3).clip(lower=0).sum()/cash[great].sum() if great.any() else np.nan))
    pd.DataFrame(out).to_csv(DEST/'learning/day_concentration.csv',index=False)


if __name__=='__main__':run()
