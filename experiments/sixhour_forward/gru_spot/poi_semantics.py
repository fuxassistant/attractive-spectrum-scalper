"""Independent one-entity-at-a-time reconstruction of the complete three-card POI memory."""
from collections import defaultdict

import numpy as np
import pandas as pd
from numba import njit

from experiments.sixhour_lab.legacy import SCRATCH
from experiments.sixhour_lab.legacy_gc import upstream
from .day_feature import OUT,MIN,compare
from .market import commands
from ..spot_minutes import CSV


@njit
def entity_history(t,hi,lo,c,look,stops,slots,low,high,requests,atr):
    answer=np.full((len(requests),11),np.nan)
    active=False
    initialized=False
    previous_band=-2
    previous_slot=-2
    frozen_l=frozen_h=extreme_l=extreme_h=np.nan
    mark=-1;entry=0;j=0
    recent=np.full(4,np.nan);older=np.full(4,np.nan)
    for n in range(len(slots)):
        if j>=len(requests):break
        if slots[n]!=previous_slot+1:active=False
        if not active:initialized=False
        previous_slot=slots[n]
        for i in range(look[n],min(stops[n],requests[-1]+1)):
            if i and t[i]-t[i-1]!=MIN:
                active=False
                initialized=False
            side=-1 if c[i]<low[n] else 1 if c[i]>high[n] else 0
            if initialized and active:
                extreme_l=min(extreme_l,lo[i]);extreme_h=max(extreme_h,hi[i])
                exit_side=-1 if c[i]<frozen_l else 1 if c[i]>frozen_h else 0
                if exit_side:
                    older=recent.copy()
                    excursion=extreme_h-frozen_h if exit_side>0 else frozen_l-extreme_l
                    recent=np.array([entry,exit_side,excursion,(t[i]-mark)/MIN],dtype=np.float64)
                    active=False
            elif initialized and previous_band!=0 and side==0:
                active=True;mark=t[i];entry=previous_band
                frozen_l=low[n];frozen_h=high[n];extreme_l=lo[i];extreme_h=hi[i]
            initialized=True
            previous_band=side
            if j<len(requests) and requests[j]==i:
                a=atr[j]
                answer[j,0]=int(active)
                if active:
                    answer[j,1]=(t[i]-mark)/MIN
                    answer[j,2]=(c[i]-(frozen_l+frozen_h)*.5)/a
                answer[j,3]=recent[1];answer[j,4]=recent[2]/a;answer[j,5]=recent[3]
                answer[j,6]=older[1];answer[j,7]=older[2]/a;answer[j,8]=older[3]
                answer[j,9]=recent[0];answer[j,10]=older[0]
                j+=1
    assert j==len(requests)
    return answer


def run():
    data=upstream();cmd=commands("enriched_adaptive");ids=np.searchsorted(data.time,cmd.available_ms.to_numpy())
    T=np.asarray(data.time[ids]);C=np.asarray(data.close[ids]);A=np.asarray(data.atr[ids])
    maps=SCRATCH/"market_repr_v1"
    slots=pd.read_parquet(maps/"map_index.parquet").sort_values("available_ms").available_ms.to_numpy()
    z=pd.read_parquet(maps/"poi_versions.parquet").sort_values(["available_ms","zone_version_id"])
    z["slot"]=np.searchsorted(slots,z.available_ms)
    components=pd.read_parquet(maps/"poi_components.parquet")
    if "source_rows" not in components:components["source_rows"]=1
    comp=components.groupby(["zone_version_id","source_mask"])[["touch_minutes","dwell_minutes","source_rows"]].sum()
    lineage=pd.read_parquet(maps/"poi_lineage.parquet")
    descendants=set(lineage.loc[lineage.continuation,"child_version_id"])
    which=(np.searchsorted(slots,T,"right")-1).astype(np.int64)
    x=np.full((len(T),3,20),np.nan)
    entity_requests=defaultdict(list)
    for n in np.unique(which):
        prices=z[z.slot.eq(n)]
        levels=prices[["low","high"]].to_numpy();lower,upper=levels.T
        for r in np.flatnonzero(which==n):
            pos=C[r]
            below=np.flatnonzero(upper<pos);above=np.flatnonzero(lower>pos);cur=np.flatnonzero((lower<=pos)&(upper>=pos))
            choices=(below[np.argmax(upper[below])] if len(below) else -1,above[np.argmin(lower[above])] if len(above) else -1,
                cur[np.argmin(upper[cur]-lower[cur])] if len(cur) else -1)
            for role,k in enumerate(choices):
                if k<0:continue
                zone=prices.iloc[k];version=int(zone.zone_version_id);mask=int(zone.source_mask)
                x[r,role,0]=((pos-upper[k]) if role==0 else (lower[k]-pos) if role==1 else 0.)/A[r]
                x[r,role,1]=(upper[k]-lower[k])/A[r]
                x[r,role,2]=int(mask&1>0);x[r,role,3]=int(mask&2>0);x[r,role,8]=int(version in descendants)
                for j,part in enumerate((1,2)):
                    if (version,part) in comp.index:
                        agg=comp.loc[(version,part)]
                        x[r,role,4+j]=agg.touch_minutes/max(1,agg.source_rows)
                        x[r,role,6+j]=agg.dwell_minutes/max(1,agg.source_rows)
                entity_requests[int(zone.entity_id)].append((T[r]-MIN,r,role))
    earliest=int(z.loc[z.entity_id.isin(entity_requests),"available_ms"].min())
    firstmonth=pd.to_datetime(earliest-24*60*MIN,unit="ms",utc=True).strftime("%Y-%m")
    lastmonth=pd.to_datetime(T.max(),unit="ms",utc=True).strftime("%Y-%m")
    source=pd.concat([pd.read_parquet(path,columns=["timestamp_ms","high","low","close"])
        for path in sorted((maps/"lines").glob("*.parquet")) if firstmonth<=path.stem<=lastmonth],ignore_index=True)
    t=source.timestamp_ms.to_numpy();hi=source.high.to_numpy();lo=source.low.to_numpy();c=source.close.to_numpy()
    check=t.searchsorted(T-MIN)
    np.testing.assert_array_equal(t[check]+MIN,T);np.testing.assert_allclose(c[check],C,atol=1e-8,rtol=0)
    for entity,qs in entity_requests.items():
        versions=z[z.entity_id.eq(entity)].sort_values("slot")
        assert versions.slot.is_unique
        ix=np.array(versions.slot,dtype=np.int64)
        begin=np.searchsorted(t,slots[ix]-MIN)
        ends=np.full(len(ix),len(t),np.int64)
        inside=ix+1<len(slots)
        ends[inside]=np.searchsorted(t,slots[ix[inside]+1]-MIN)
        req=np.array(sorted(qs),np.int64)
        req[:,0]=np.searchsorted(t,req[:,0])
        assert np.all(np.diff(req[:,0])>0)
        values=entity_history(t,hi,lo,c,begin,ends,ix,versions.low.to_numpy(),versions.high.to_numpy(),
            req[:,0],A[req[:,1]])
        x[req[:,1],req[:,2],9:]=values
    names=data.manifest["feature_names"]
    start=names.index("poi_below_distance_atr")
    fields=names[start:start+60];assert fields[-1]=="memory_current_previous_entry_side"
    results=[compare(name,data.X[ids,start+i],x[:,i//20,i%20]) for i,name in enumerate(fields)]
    for name,value in (("week_map_present",which>=0),("week_map_age_minutes",(T-slots[which])/MIN)):
        results.append(compare(name,data.X[ids,names.index(name)],value))
    pd.DataFrame(results).to_csv(OUT/"all_poi_checks.csv",index=False)
    pd.DataFrame(dict(entity=list(entity_requests),seen=[len(v) for v in entity_requests.values()])).to_csv(OUT/"tested_entities.csv",index=False)


if __name__=="__main__":run()
