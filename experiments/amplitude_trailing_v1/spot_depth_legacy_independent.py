"""Independently reconstruct archived spot books under both possible atomic quote update orders."""
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit

from .spot_depth_independent import NS,ROOT,LEGACY,OUT,save
from .verify import _sha


@njit(cache=True)
def rebuild(t,ids,bids,asks,size,dels,bins,ordern):
    uid_n=ids.max()+1
    position=np.zeros(uid_n,np.int32);qty=np.zeros(uid_n,np.int64);born=np.zeros(uid_n,np.int64)
    live=np.zeros((2,bins+2),np.int64)
    stats=np.zeros(10,np.int64)
    out=np.empty((len(t),7),np.int64)
    best_bid=0;best_ask=bins+1;count=0;aged=0;gap=-1;epoch=0;prev_good=False;seed=False;i=row=0
    while i<len(t):
        j=i+1;now=t[i]
        while j<len(t) and t[j]==now:j+=1
        if i==0 or now-t[i-1]>5*NS:gap=now;aged=count;prev_good=False
        fresh_b=fresh_a=removals=0;conflicts=0
        for first in (True,False):
            incoming=(first and ordern==0) or (not first and ordern==1)
            for k in range(i,j):
                if incoming==dels[k]:continue
                uid=ids[k];old=position[uid]
                if old:
                    if born[uid]<gap:aged-=1
                    if old>0:live[0,old]-=qty[uid]
                    else:live[1,-old]-=qty[uid]
                    count-=1
                    position[uid]=0
                if dels[k]:
                    removals+=1
                    if not old:stats[0]+=1
                    if old and born[uid]==now:conflicts+=1
                elif size[k]>0 and (bids[k]>0)!=(asks[k]>0):
                    if bids[k]>0:
                        signed=bids[k];best_bid=max(best_bid,signed);fresh_b+=1;live[0,signed]+=size[k]
                    else:
                        signed=-asks[k];best_ask=min(best_ask,-signed);fresh_a+=1;live[1,-signed]+=size[k]
                    count+=1;position[uid]=signed;born[uid]=now;qty[uid]=size[k]
        stats[4]=max(stats[4],count);stats[5]+=conflicts;stats[6]+=int(conflicts>0)
        if not seed and removals==0 and fresh_b>=2 and fresh_a>=2:seed=True
        while best_bid>0 and live[0,best_bid]==0:best_bid-=1
        while best_ask<=bins and live[1,best_ask]==0:best_ask+=1
        bb=best_bid;aa=best_ask if best_ask<=bins else 0
        crossed=bb>0 and aa>0 and bb>=aa
        stats[1]+=int(crossed);stats[2]+=int(aged>0);stats[3]+=int(not seed)
        good=seed and aa>bb>0 and aged==0
        if good and not prev_good:epoch+=1
        out[row,0]=now;out[row,1]=bb;out[row,2]=aa
        out[row,3]=live[0,bb];out[row,4]=live[1,aa]
        out[row,5]=epoch if good else -1;out[row,6]=row
        row+=1;i=j;prev_good=good
    return out[:row],stats


def legacy():
    src=ROOT/"spot_depth_legacy_v3"; audit=pd.read_csv(src/"source_audit.csv")
    records=[]
    for row in audit.itertuples():
        file=LEGACY/row.source;fr=pd.read_parquet(file,columns=["type","timestamp","quote_id","bid","ask","size"])
        if _sha(file)!=row.raw_sha:raise ValueError("Source bytes changed")
        deleted=fr.type.eq("deleted").to_numpy()
        t=fr.timestamp.astype("int64").to_numpy();uid,nsids=pd.factorize(fr.quote_id,sort=False)
        back=int(np.sum(np.diff(t)<0));dupe=int(fr.quote_id[~deleted].duplicated().sum())
        result=dict(date=row.date,admitted=bool(row.admissible),rows=len(fr),source=row.source,source_sha=row.raw_sha,
                    backward_rows=back,repeated_new_ids=dupe,native_reason=row.reason if isinstance(row.reason,str) else None)
        if back or dupe:
            if row.admissible:raise ValueError("Admitted noncanonical legacy day")
        else:
            b=fr.bid.to_numpy(np.int64);a=fr.ask.to_numpy(np.int64);v=fr["size"].to_numpy(np.int64)
            lattice=np.unique(np.r_[np.unique(b[b>0]),np.unique(a[a>0])])
            mapb=np.where(b>0,np.searchsorted(lattice,b)+1,0).astype(np.int32)
            mapa=np.where(a>0,np.searchsorted(lattice,a)+1,0).astype(np.int32)
            canonical,s0=rebuild(t,uid,mapb,mapa,v,deleted,len(lattice),0)
            other,s1=rebuild(t,uid,mapb,mapa,v,deleted,len(lattice),1)
            start=pd.Timestamp(row.date,tz="UTC").value;win=(canonical[:,0]>=start)&(canonical[:,0]<start+86400*NS)
            hh=canonical[win];rev=other[win]
            result.update(receipt_packets=len(hh),overlap_ids=int(s0[5]),overlap_packets=int(s0[6]),
                          new_delete_peak_ids=int(s0[4]),delete_new_peak_ids=int(s1[4]),
                          new_delete_unknown_delete=int(s0[0]),new_delete_crossed_full=int(s0[1]),
                          aged_after_gap_packets=int(s0[2]),unseeded_packets=int(s0[3]),
                          new_delete_valid=int(np.sum(hh[:,5]>=0)),delete_new_valid=int(np.sum(rev[:,5]>=0)),
                          altered_best_prices=int(np.any(hh[:,1:3]!=rev[:,1:3],axis=1).sum()),
                          altered_best_prices_or_qty=int(np.any(hh[:,1:5]!=rev[:,1:5],axis=1).sum()),
                          validity_changed=int(np.sum((hh[:,5]>=0)!=(rev[:,5]>=0))))
            if row.admissible:
                saved=pd.read_parquet(src/(row.date+".parquet")).to_numpy(np.int64)
                lookup=np.r_[np.int64(0),lattice]
                hh[:,1]=lookup[hh[:,1]];hh[:,2]=lookup[hh[:,2]]
                if not np.array_equal(saved,hh):raise ValueError(("Legacy source book disagrees",row.date))
            elif np.isfinite(row.ratio) and not np.isclose(row.ratio,np.mean(hh[:,5]>=0)):
                raise ValueError(("Legacy exclusion fraction differs",row.date))
        records.append(result);save("legacy_progress.json",records)
        print("legacy",row.date,result.get("overlap_packets"),result.get("altered_best_prices"),flush=True)
    save("legacy_sources.json",dict(status="PASS",source=_sha(Path(__file__)),dates=records))


if __name__=="__main__":
    legacy()
