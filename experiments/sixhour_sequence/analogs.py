"""Find matched past cases and locally correct frozen direction and cash expectations."""
import json

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
import torch
from threadpoolctl import threadpool_limits

from .dataset import OUT
from .mirror_eval import estimate_cash
from .paths_model import streams
from .train import Normalizer,geometry
from .transfer import bundle_model
from .visual import cases


N=16
LIMIT=2
N_RANDOM=25
YCOL=["toward4","away4","toward8","away8","first","visit"]


def distance(x,tr):
    norm=Normalizer(x,tr)
    x=norm.transform(x)
    vary=np.std(x[tr],axis=0)>.005
    x=x[:,vary]
    return np.sqrt(cdist(x,x,metric="sqeuclidean")/x.shape[1]).astype(np.float32)


@torch.inference_mode()
def frozen_hidden(f):
    paths=pd.read_parquet(OUT/"paths.parquet")
    ix=paths.set_index("id").index.get_indexer(f.id)
    if (ix<0).any():raise ValueError("Missing event inputs")
    X={name:val[ix] for name,val in streams(paths).items()}
    models,data=bundle_model(OUT/"gru.pt",f,X)
    raw=[]
    for model in models:
        parts=[]
        for i in range(0,len(f),256):
            batch=data.batch(np.arange(i,min(len(f),i+256)))
            geo,snap,renko,clock,nr,nc=batch
            joined=torch.cat([geo,snap,model.renko_lane(renko,nr),model.clock_lane(clock,nc)],dim=1)
            hidden=model.head[:-1](joined)
            parts.append(hidden.numpy())
        raw.append(np.concatenate(parts))
    return np.column_stack(raw)


def coordinates(f,tr):
    dg=distance(geometry(f),tr)
    dl=distance(frozen_hidden(f),tr)
    return {"geometry":dg,"latent":dl,"mix":np.sqrt((dg**2+dl**2)/2)}


def baseline(f,tr):
    g=geometry(f);x=Normalizer(g,tr).transform(g)
    y=f[["pnl4","away_pnl4","pnl8","away_pnl8"]].to_numpy()
    cash=estimate_cash(x,y,tr,60)
    first=f.physical_first.map({"toward":1.,"away":0.}).to_numpy()
    visit=f.kind_inf.eq(1).astype(float).where(f.kind_inf.ge(0)).to_numpy()
    out=[cash]
    for target in [first,visit]:
        obs=tr[np.isfinite(target[tr])]
        model=LogisticRegression(C=.12,max_iter=400).fit(x[obs],target[obs])
        out.append(model.predict_proba(x)[:,1,None])
    return np.column_stack((y,first,visit)),np.column_stack(out)


def neighbors(pool,rank,daycode):
    sequence=pool[np.argsort(rank,kind="stable")]
    days={};chosen=[]
    for j in sequence:
        d=daycode[j];count=days.get(d,0)
        if count>=LIMIT:continue
        days[d]=count+1;chosen.append(j)
        if len(chosen)==N:break
    return np.asarray(chosen,dtype=int)


def contexts(f):
    dates,day=pd.factorize(f.day,sort=True)
    week=pd.to_datetime(f.day).dt.to_period("W-SUN")
    non=~f.split.eq("train")
    starts=f[non].groupby(week[non]).agg(signal=("signal","min"),day=("day","min"))
    week_i=np.array([day.get_loc(d) if d in day else -1 for d in starts.day])
    week_start=dict(zip(starts.index,zip(week_i,starts.signal.to_numpy())))
    first=f.groupby("day").signal.min().reindex(day).to_numpy()
    tr=~non.to_numpy()
    frozen_day=dates[non.to_numpy()].min()
    frozen_time=int(f[non].signal.min())
    return dates,week,week_start,first,frozen_day,frozen_time


def run():
    torch.set_num_threads(2)
    f=pd.read_parquet(OUT/"mirror_paths.parquet").merge(pd.read_parquet(OUT/"mirror_first.parquet"),on="id",validate="one_to_one")
    assert f.day.is_monotonic_increasing
    tr=np.flatnonzero(f.split.eq("train"));live=np.flatnonzero(~f.split.eq("train"))
    y,base=baseline(f,tr);errors=y-base
    dist=coordinates(f,tr)
    day,week,week_start,first_signal,frozen_day,frozen_time=contexts(f)
    complete=np.isfinite(y[:,:4]).all(1)&f.physical_first.ne("unknown").to_numpy()&f.kind_inf.ge(0).to_numpy()&f.away_kind_inf.ge(0).to_numpy()
    available=(f.deadline+100_000_000).to_numpy()
    cell_goal=np.digitize(f.remain,[2.5,4.])
    cell_hours=np.digitize(f.minutes,[30.,90.])
    def history(daymark,stamp,online=False):
        return np.flatnonzero(complete&(day>=daymark-35)&(day<=daymark if online else day<daymark)&(available<stamp))
    # Outlying-neighborhood cutoff learned on earlier train decisions, using each one's previous days only.
    training={key:[] for key in dist}
    for i in tr[day[tr]>=max(35,day[tr].max()-59)]:
        pool=history(day[i],first_signal[day[i]])
        for key,D in dist.items():
            ref=neighbors(pool,D[i,pool],day)
            if len(ref)==N:training[key].append(D[i,ref].mean())
    cutoff={key:float(np.quantile(v,.95)) for key,v in training.items()}
    debug=set(cases().id)
    rows=[];examples=[]
    for freq in ["frozen35","weekly35","daily35","online35"]:
        for i in live:
            if freq=="frozen35":daymark,stamp=frozen_day,frozen_time
            elif freq=="weekly35":daymark,stamp=week_start[week.iat[i]]
            elif freq=="daily35":daymark,stamp=day[i],first_signal[day[i]]
            else:daymark,stamp=day[i],int(f.signal.iat[i])
            pool=history(daymark,stamp,online=freq=="online35")
            if not len(pool):raise ValueError("No mature calibration support")
            key=f.id.iat[i];base_row=dict(id=key,day=f.day.iat[i],split=f.split.iat[i],freq=freq)
            rankings={name:D[i,pool] for name,D in dist.items()}
            rng=np.random.default_rng(44123+i)
            coarse=(cell_goal[pool]!=cell_goal[i]).astype(int)+(cell_hours[pool]!=cell_hours[i]).astype(int)
            rankings["coarse_cell"]=coarse+rng.uniform(0,.25,len(pool))
            for draw in range(N_RANDOM):rankings["random_"+str(draw)]=rng.random(len(pool))
            geometry_supported=False
            for name,order in rankings.items():
                nb=neighbors(pool,order,day)
                if len(nb)!=N:raise ValueError("Insufficient training support")
                mean_distance=float(dist[name][i,nb].mean()) if name in dist else np.nan
                if name=="geometry":geometry_supported=mean_distance<=cutoff[name]
                supported=(mean_distance<=cutoff[name] if name in dist else geometry_supported)
                residual=errors[nb]
                known=np.isfinite(residual).sum(axis=0)
                correction=np.nansum(residual,axis=0)/(N+known)
                forecast=base[i]+correction
                forecast[-2:]=np.clip(forecast[-2:],0,1)
                nb_days=len(set(day[nb]))
                rec=dict(**base_row,source=name,supported=supported,distance=mean_distance,
                         neighbors=len(nb),distinct_days=nb_days,latest_available=int(available[nb].max()),cutoff_ns=int(stamp),
                         same_clock=np.mean(f.clock.to_numpy()[nb]==f.clock.iat[i]),same_kind=np.mean(f.kind.to_numpy()[nb]==f.kind.iat[i]),
                         gap_goal=float(np.mean(np.abs(f.remain.to_numpy()[nb]-f.remain.iat[i]))),
                         gap_minutes=float(np.mean(np.abs(f.minutes.to_numpy()[nb]-f.minutes.iat[i]))))
                for j,col in enumerate(YCOL):rec["q_"+col]=forecast[j];rec["base_"+col]=base[i,j]
                rows.append(rec)
                if freq=="online35" and key.removesuffix("_1") in debug and name in dist:
                    for rank,j in enumerate(nb,1):
                        examples.append(dict(query=key,source=name,rank=rank,neighbor=f.id.iat[j],
                            query_date=f.day.iat[i],neighbor_date=f.day.iat[j],query_kind=f.kind.iat[i],past_kind=f.kind.iat[j],
                            query_clock=f.clock.iat[i],past_clock=f.clock.iat[j],query_remain=f.remain.iat[i],past_remain=f.remain.iat[j],
                            query_minutes=f.minutes.iat[i],past_minutes=f.minutes.iat[j],past_toward4=f.pnl4.iat[j],
                            past_away4=f.away_pnl4.iat[j],distance=dist[name][i,j],published=int(available[j]),signal=int(f.signal.iat[i])))
        print(freq,flush=True)
    pd.DataFrame(rows).to_parquet(OUT/"analog_predictions.parquet",index=False)
    pd.DataFrame(examples).to_csv(OUT/"analog_four_examples.csv",index=False)
    (OUT/"analog_thresholds.json").write_text(json.dumps(dict(n=N,max_per_day=LIMIT,training_cases={k:len(v) for k,v in training.items()},
        threshold=cutoff,random_draws=N_RANDOM),indent=2),encoding="utf8")


if __name__=="__main__":
    with threadpool_limits(limits=2):run()
