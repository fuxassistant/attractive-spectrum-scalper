"""Decompose cash differences at the already frozen veto choices on common blocks."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .build import sha256,write_json
from .spot_trend_review import interval


def main():
    ap=argparse.ArgumentParser();ap.add_argument("work",type=Path);a=ap.parse_args();run=a.work/"direct_loss"
    parts=[]
    for year in range(2018,2023):
        pred=pd.read_parquet(run/str(year)/"predictions.parquet")
        ge=pd.read_parquet(a.work/str(year)/"states.parquet",columns=["minute","tilted","lookback","side","drift_half_w","width","cycles"])
        parts.append(pred.merge(ge,on="minute",how="left",validate="1:1"))
    f=pd.concat(parts,ignore_index=True);common=f.complete_block&f.groupby(["year","block"]).ok.transform("sum").eq(5)
    groups=[]
    for attr,cls in (("geometry",np.where(f.tilted,"sloped","horizontal")),("lookback",f.lookback),
              ("signed_slope",np.select([f.drift_half_w*f.side>.25,f.drift_half_w*f.side<-.25],["in_trade_direction","against_trade_direction"],default="flat_or_weak")),
              ("mature_cycles",np.minimum(f.cycles,2).astype(int))):
        for key,g in f.groupby(cls):
            clear=g.strong_class<3;known=g.strong_class<4;event=g.strong_class==1;actual=g[g.ok]
            tail=actual.net<=-np.maximum(1.,1.5*actual.risk)
            groups.append(dict(axis=attr,level=key,near=len(g),known=int(known.sum()),confirmed=int(event.sum()),mean_width=g.width.mean(),
                observed_escape=event[known].mean(),predicted_escape=g.strong_full_p1[known].mean(),
                path_auc=roc_auc_score(event[clear],g.strong_full_p1[clear]) if event[clear].nunique()==2 else np.nan,
                known_trade=len(actual),mean_net=actual.net.mean(),tail_rate=tail.mean(),
                loss_model_tail_auc=roc_auc_score(tail,actual.direct_full_p) if tail.nunique()==2 else np.nan))
    pd.DataFrame(groups).to_csv(run/"geometry_groups.csv",index=False)
    f=f[common].copy();rows=[];money=[]
    for phase,g in f.groupby("phase"):
        net=g.net.to_numpy();day=g.day.to_numpy(int);threshold=np.maximum(1.,1.5*g.risk.to_numpy());tail=net<=-threshold
        cap={"direct_full":g.direct_full_veto,"direct_geometry":g.direct_geometry_veto,"strong_full":g.strong_full_veto}
        for family,veto in cap.items():
            dw=.2-veto.to_numpy(float)
            for k,val in {"positive_net_collected":np.maximum(net,0),"absolute_negative_net_avoided":np.minimum(net,0),
                          "winning_count":(net>0),"large_winning_count":net>=threshold,"large_losing_count":tail}.items():
                pt,lo,hi=interval(dw*val,day)
                rows.append(dict(phase=phase,policy=family,measure=k,gain_vs_random=pt,lower=lo,upper=hi))
            for k,val in (("cash",dw*net),("tail_avoided",-dw*tail)):
                ds=pd.Series(val,index=day).groupby(level=0).sum();weeks=(day+3)//7
                pt,lo,hi=interval(val,weeks)
                money.append(dict(phase=phase,policy=family,measure=k,whole_effect=pt,week_cluster_lo=lo,week_cluster_hi=hi,
                     without_two_best_days=np.sort(ds.to_numpy())[:-2].sum(),days=len(ds),weeks=len(np.unique(weeks))))
    pd.DataFrame(rows).to_csv(run/"economic_attribution.csv",index=False)
    pd.DataFrame(money).to_csv(run/"week_and_day_sensitivity.csv",index=False)
    write_json(run/"attribution.json",dict(inputs=[sha256(run/str(y)/"predictions.parquet") for y in range(2018,2023)],
               code_sha256=sha256(Path(__file__)),scope="Unchanged actual test predictions; attribution at fixed turnover in comparable complete blocks."))


if __name__=="__main__":main()
