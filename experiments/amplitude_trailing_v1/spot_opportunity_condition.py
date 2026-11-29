"""Does the favorable-opportunity teacher still discriminate once an entry can occur?"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .build import write_json,sha256
from .spot_learn import read_year


def auc(label,score,weight=None):
    return float(roc_auc_score(label,score,sample_weight=weight)) if len(np.unique(label))==2 else np.nan


def main():
    ap=argparse.ArgumentParser();ap.add_argument("tapes",type=Path);ap.add_argument("teacher",type=Path);a=ap.parse_args()
    out=a.teacher/"availability_audit";out.mkdir(exist_ok=False);rows=[];strata=[]
    for yr in range(2018,2023):
        m,x,y,_=read_year(a.tapes,yr,"fit");f=pd.read_parquet(a.teacher/str(yr)/"predictions.parquet");f=f[f.known].copy()
        where=np.searchsorted(m,f.minute);g=f.geometry.to_numpy()
        count=(y[:,:,:,0]==1).sum(axis=2)
        f["fills"]=count[where,g];f["day"]=f.minute//1440
        f["weight"]=1/f.groupby("minute").geometry.transform("count")
        f["wband"]=pd.cut(f.width,[0,.5,1.,2.,4.,np.inf],labels=False)
        f["fband"]=np.where(f.fills<=2,0,np.where(f.fills<=6,1,np.where(f.fills<=12,2,3)))
        for family in ("risk_width","risk_clock","full"):
            scores=f[family+"_any_favorable"];keep=f.fills>0;z=f[keep]
            pair_total=0;pair_auc=0.
            for (geo,width,b),sub in z.groupby(["geometry","wband","fband"],sort=False):
                yes=int(sub.any_favorable.sum());no=len(sub)-yes
                if not (yes and no):continue
                local=auc(sub.any_favorable,sub[family+"_any_favorable"])
                pairs=yes*no;pair_total+=pairs;pair_auc+=pairs*local
                strata.append(dict(year=yr,model=family,geometry=geo,width_band=width,filled_arm_band=b,
                                    n=len(sub),positives=yes,auc=local,pairs=pairs))
            daily_values=[]
            for _,part in z.groupby("day"):
                v=auc(part.any_favorable,part[family+"_any_favorable"],part.weight)
                if np.isfinite(v):daily_values.append(v)
            rng=np.random.default_rng(4432)
            means=rng.choice(daily_values,(750,len(daily_values)),replace=True).mean(1)
            rows.append(dict(year=yr,model=family,known_geometries=len(f),geometries_with_fill=int(keep.sum()),
              favorable_geometries=int(f.any_favorable.sum()),auc_all=auc(f.any_favorable,scores,f.weight),
              auc_for_any_fill_using_favorable_score=auc(keep,scores,f.weight),
              auc_given_fill=auc(z.any_favorable,scores[keep],z.weight),
              auc_within_geometry_width_fill_count=pair_auc/pair_total,conditional_comparable_pairs=pair_total,
              avg_day_auc_given_fill=np.mean(daily_values),bootstrap_day_lo=np.quantile(means,.025),bootstrap_day_hi=np.quantile(means,.975)))
    pd.DataFrame(rows).to_csv(out/"yearly.csv",index=False);pd.DataFrame(strata).to_parquet(out/"strata.parquet",index=False)
    write_json(out/"receipt.json",dict(status="PRE_2023_DIAGNOSTIC",code_sha256=sha256(Path(__file__)),
         teacher_sha256=sha256(a.teacher/"complete.json"),description="Re-score frozen OOF favorable probabilities among known geometries with at least one actual filled arm, then only compare positive-negative geometry pairs within the same geometry index, fixed width band and eventual filled-arm-count band. Realized fill is an audit stratum only."))


if __name__=="__main__":main()
