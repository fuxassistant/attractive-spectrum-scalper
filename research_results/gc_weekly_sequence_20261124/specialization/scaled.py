from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit

HERE=Path(__file__).resolve().parent
LAB=HERE.parents[1]
sys.path.insert(0,str(LAB/"gc_renko100_20261123/data"))
import build as archive
NS=10**9


@njit(cache=True)
def find_first(t,mid,entry,threshold):
    out=np.full((3,2),np.nan)
    if entry>t[-1]:return out
    j=np.searchsorted(t,entry,side="right")-1
    upto=np.searchsorted(t,entry+1800*NS,side="right")
    hit=-1;side=0
    for k in range(j+1,upto):
        diff=mid[k]-mid[j]
        if abs(diff)>=threshold:
            hit=t[k];side=1 if diff>0 else -1
            break
    for n,m in enumerate((5,15,30)):
        end=entry+m*60*NS
        if hit>=0 and hit<=end:out[n,0]=1.;out[n,1]=side
        elif end<=t[-1]:out[n,0]=0.
    return out


def day(args,cat):
    day,rows=args
    low,high=archive.session_hours.session_bounds_ns(day)
    out=[]
    for utc,reg in rows.groupby("utc_date"):
        table=pq.read_table(Path(cat[utc][0]["market"])/"quotes.parquet",columns=archive.QCOL,
                            filters=[("available_ns",">=",low),("available_ns","<",high)])
        q={c:table[c].to_numpy() for c in archive.QCOL}
        u=np.r_[np.diff(q["available_ns"])!=0,True];q={c:v[u] for c,v in q.items()}
        segments={q["available_ns"][l]:(l,r) for l,r in archive.runs(q)}
        for start,g in reg.groupby("segment_start"):
            l,r=segments[start];t=q["available_ns"][l:r];mid=(q["bid_nano"][l:r]+q["ask_nano"][l:r])//2
            for row in g.itertuples():
                targets=find_first(t,mid,row.entry_ns,int(2*row.scale*NS))
                y=np.where(np.isfinite(targets[:,1]),(targets[:,1]*row.side+1)/2,np.nan)
                out.append((row.origin_id,*targets[:,0],*y))
    return out


def main():
    m=pd.read_parquet(HERE.parent/"data/meta.parquet")
    cat=archive.replay.source_catalog()
    out=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,items in enumerate(pool.map(lambda g:day(g,cat),m.groupby("date"))):
            out+=items
            if i%75==0: print(i+1,len(out),flush=True)
    cols=["origin_id","reach5","reach15","reach30","dir5","dir15","dir30"]
    d=pd.DataFrame(out,columns=cols).set_index("origin_id").loc[m.origin_id].reset_index()
    a=np.load(HERE.parent/"data/arrays.npz")
    same=m.scale.eq(2)
    np.testing.assert_allclose(d.loc[same,cols[1:4]],a["y_reach"][same],equal_nan=True)
    np.testing.assert_allclose(d.loc[same,cols[4:]],a["y_dir"][same],equal_nan=True)
    tmp=HERE/"scaled.tmp.parquet"; d.to_parquet(tmp,index=False);tmp.replace(HERE/"scaled.parquet")
    print(len(d),"all Re200 labels exactly match the $4 control",flush=True)


if __name__=="__main__":main()
