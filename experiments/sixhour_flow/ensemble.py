"""Test whether agreement across independently seeded sequence heads survives costs."""
import numpy as np
import pandas as pd
from .features import OUT
from .event_models import read
from .event_eval import scored,expand
from .models import partition


def run():
    f=read()
    f["split"]=f.date.map(partition)
    f=f[f.split!="train"].reset_index(drop=True)
    days=sorted(f.date.unique())
    files={p.stem.removeprefix("legseq_"):pd.read_parquet(p).set_index("uid").loc[f.uid] for p in OUT.glob("legseq_*_*.parquet")}
    ridge=pd.read_parquet(OUT/"event_ridge.parquet").set_index("uid").loc[f.uid]
    stats=[];weekly=[]
    for name,members in (("ordered",["ordered_2911","ordered_4931"]),("pooled",["pooled_2911","pooled_4931"]),
                         ("four",["ordered_2911","ordered_4931","pooled_2911","pooled_4931"]),
                         ("four_ridge",["ordered_2911","ordered_4931","pooled_2911","pooled_4931","ridge"])):
        for fit in ("frozen","week"):
            for arm in ("fixed","runner"):
                proposals=[]
                for m in members:
                    if m=="ridge":
                        v=ridge[[f"full_with_{arm}_{fit}",f"full_against_{arm}_{fit}"]].to_numpy()
                    else:
                        v=files[m][[f"with_{arm}_{fit}",f"against_{arm}_{fit}"]].to_numpy()
                    proposals.append(v)
                stack=np.stack(proposals,axis=0)
                mu=stack.mean(axis=0)
                for mode in ("mean","dispersion","unanimous"):
                    score=mu-stack.std(axis=0) if mode=="dispersion" else mu
                    withside=score[:,0]>=score[:,1]
                    rank=score.max(axis=1)
                    if mode=="unanimous":
                        each=stack[:,:,0]>=stack[:,:,1]
                        same=(each==withside).all(axis=0)&(stack.max(axis=2)>0).all(axis=0)
                        rank=np.where(same,rank,-np.inf)
                    d,tr=scored(f,withside,arm,100,rank,days)
                    rr,ww=expand(d,tr,dict(model=name,fit=fit,arm=arm,lat=100,control=mode))
                    stats.extend(rr);weekly.extend(ww)
    pd.DataFrame(stats).to_csv(OUT/"ensemble_accounts.csv",index=False)
    pd.concat(weekly).to_csv(OUT/"ensemble_weeks.csv",index=False)


if __name__=="__main__":
    run()
