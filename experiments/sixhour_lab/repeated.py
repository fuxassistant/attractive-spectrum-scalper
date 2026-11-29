"""Causal history of prior tests of the same published price area."""
import numpy as np
import pandas as pd
from .weekly import OUT

ARMS=("fade","push","fade4","push4")


def shadow_stream(frame):
    """One nonoverlapping matched pair at a time in an indicated stream."""
    settled=[]
    busy=-1
    for r in frame.itertuples():
        if r.ns<busy:
            continue
        if not (np.isfinite(r.fade) and np.isfinite(r.push)):
            # A missing feed interval blocks this hypothetical account for the day.
            break
        busy=max(r.fade_end,r.push_end)
        settled.append((busy,r.fade-r.push,.5*(r.fade+r.push)))
    times=np.array([r[0] for r in settled],dtype=np.int64)
    pay=np.array([r[1:] for r in settled],dtype=float).reshape(-1,2)
    return times,pay


def shadow_features(g,prefix):
    g=g.sort_values(["ns","id"])
    edges,pay=shadow_stream(g)
    # Read strictly before each decision, avoiding input from the current timestamp.
    sums=np.vstack([np.zeros(2),np.cumsum(pay,axis=0)])
    stamps=g.ns.to_numpy()
    hi=edges.searchsorted(stamps,side="left")
    out=pd.DataFrame(index=g.index)
    for label,seconds in (("fast",1800),("session",6*3600)):
        lo=edges.searchsorted(stamps-seconds*10**9)
        count=hi-lo
        net=(sums[hi]-sums[lo])/(5.+count[:,None])
        out[prefix+label+"_side"]=net[:,0]
        out[prefix+label+"_value"]=net[:,1]
        out[prefix+label+"_support"]=np.log1p(count)
    return out


def build():
    f=pd.read_parquet(OUT.parent/"session_poi_profile/episodes.parquet").sort_values(["ns","id"]).reset_index(drop=True)
    f["center_key"]=(2*f.center).round().astype(int)
    f["signed_drift_5"]=f.side*f.move5
    f["signed_drift_30"]=f.side*f.move30
    f["local_ordinal"]=np.log1p(f.n)
    f["overshoot_change"]=f.previous_peak-f.older_peak
    for m in (5,30):
        f[f"signed_eff_{m}"]=f.side*f[f"move{m}"]/f[f"range{m}"].clip(lower=.1)
    for keys,pref in ((["day","stage"],"market_"),(["day","stage","center_key"],"place_")):
        z=pd.concat([shadow_features(g,pref) for _,g in f.groupby(keys,sort=False)]).sort_index()
        f=f.join(z)
    # Elapsed since distinct prior same-stage test, reset at day boundary.
    keys=["day","center_key","stage"]
    unique=f[keys+["ns"]].drop_duplicates().sort_values("ns")
    unique["last_interval"]=unique.groupby(keys).ns.diff()/1e9
    unique["older_interval"]=unique.groupby(keys).last_interval.shift()
    f=f.merge(unique,on=keys+["ns"],validate="many_to_one",sort=False)
    f["cadence_ratio"]=np.log((1+f.last_interval)/(1+f.older_interval))
    f["duration_since"]=np.log1p(f.last_interval)
    f.to_parquet(OUT/"repeated.parquet",index=False)


if __name__=="__main__":
    build()
