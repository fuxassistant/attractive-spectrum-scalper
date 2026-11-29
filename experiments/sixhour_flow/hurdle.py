"""Factor an executable expected payout into barrier activity, direction and cash per exit."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scipy.stats import spearmanr
from .event_models import read,TIERS
from .models import encode,forecasts,partition
from .event_eval import scored,expand
from .features import OUT


def run():
    f=read()
    split=f.date.map(partition)
    hold=split!="train"
    d=f[hold].copy()
    d["split"]=split[hold]
    days=sorted(d.date.unique())
    ac=[];wks=[];detail=[]
    for tier in ("geometry","full"):
        x=encode(f,TIERS[tier])
        curves={}
        for side in ("with","against"):
            y=f["y_"+side+"_fixed_100_cash"].to_numpy()
            st=f["y_"+side+"_fixed_100_status"].to_numpy()
            u=f.unit.to_numpy()
            active=np.where(st>=0,(st!=0).astype(float),np.nan)
            positive=np.where((st==1)|(st==2),(st==1).astype(float),np.nan)
            targets={"act":active,"sign":positive,"take":np.where(st==1,np.clip(y/u,-12,12),np.nan),
                     "stop":np.where(st==2,np.clip(y/u,-12,12),np.nan),
                     "time":np.where(st==0,np.clip(y/u,-12,12),np.nan)}
            pred={}
            for tag,val in targets.items():
                p=forecasts(x,f,val)
                if tag in ("act","sign"):p=np.clip(p,0,1)
                pred[tag]=p
                for j,fit in enumerate(("frozen","day","week")):
                    for part in ("cal","test","sep"):
                        ix=(split==part).to_numpy()&np.isfinite(val)
                        loss=(val[ix]-p[ix,j])**2 if tag in ("act","sign") else np.abs(val[ix]-p[ix,j])
                        rho=spearmanr(val[ix],p[ix,j]).statistic
                        detail.append(dict(tier=tier,side=side,component=tag,fit=fit,split=part,n=ix.sum(),
                                           loss=loss.mean(),mean=val[ix].mean(),rank=rho))
            internal=pred["sign"]*pred["take"]+(1-pred["sign"])*pred["stop"]
            curves[side]=(pred["act"]*internal+(1-pred["act"])*pred["time"])*u[:,None]
        for ix,fit in enumerate(("frozen","day","week")):
            a=curves["with"][hold,ix]
            b=curves["against"][hold,ix]
            side=a>=b;rank=np.maximum(a,b)
            for lat in (100,350):
                daily,tr=scored(d,side,"fixed",lat,rank,days)
                rows,weekly=expand(daily,tr,dict(model=tier,fit=fit,arm="fixed",lat=lat,control="hurdle"))
                ac.extend(rows);wks.extend(weekly)
    pd.DataFrame(ac).to_csv(OUT/"hurdle_accounts.csv",index=False)
    pd.concat(wks).to_csv(OUT/"hurdle_weeks.csv",index=False)
    pd.DataFrame(detail).to_csv(OUT/"hurdle_components.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(1):
        run()
