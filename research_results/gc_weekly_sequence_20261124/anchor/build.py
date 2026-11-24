"""Recompute both coordinate origins from native BBO on exactly the same time support."""
from pathlib import Path
import importlib.util
import json
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from numba import njit

HERE=Path(__file__).resolve().parent; RUN=HERE.parent; ARCH=RUN.parent
spec=importlib.util.spec_from_file_location("gc_prior_native",ARCH/"gc_renko100_20261123/data/build.py")
native=importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
NS=10**9


@njit
def first(mid,clock,start,end,anchor):
    for j in range(start,end):
        move=mid[j]-anchor
        if move>=4*NS: return 1,clock[j]
        if move<=-4*NS:return -1,clock[j]
    return 0,-1


@njit
def by_day(clock,mid,signal,entry,end,sgn):
    n=len(signal); first_side=np.zeros((n,3),np.int64); maturity=np.full((n,3),-1,np.int64)
    for i in range(n):
        a=np.searchsorted(clock,signal[i],side="right")-1
        b=np.searchsorted(clock,entry[i],side="right")-1
        deadline=entry[i]+900*NS
        stop=np.searchsorted(clock,min(deadline,end[i]),side="right")
        for h in range(3):
            if h<2 and entry[i]>end[i]:
                continue
            anchor=mid[b] if h==0 else mid[a]
            begin=a+1 if h==2 else b+1
            # On both post-fill versions, the active book at the exact filled clock
            # belongs to the common path. The fill-centered arm starts with zero.
            live=sgn[i]*(mid[b]-anchor) if h<2 else 0
            if abs(live)>=4*NS:
                side=1 if live>0 else -1
                at=entry[i]
            else:
                direction,at=first(mid,clock,begin,stop,anchor)
                side=sgn[i]*direction
            first_side[i,h]=side
            if at>=0: maturity[i,h]=at
            elif deadline<=end[i]: maturity[i,h]=deadline
    return first_side,maturity


def main():
    paths=pd.read_parquet(ARCH/"gc_break_risk_20261124/data/paths.parquet")
    meta=pd.read_parquet(RUN/"data/meta.parquet",columns=["origin_id","fold_id","mid"])
    d=meta.merge(paths,on="origin_id",validate="one_to_one",sort=False)
    catalog=native.replay.source_catalog(); observed=[]
    for utc,g in d.groupby("utc_date",sort=True):
        book=pq.read_table(Path(catalog[utc][0]["market"])/"quotes.parquet",columns=native.QCOL,use_threads=False)
        t,bid,ask,epoch,valid=[book[k].to_numpy() for k in native.QCOL]
        distinct=np.r_[np.diff(t)!=0,True]
        t=t[distinct];mid=((bid[distinct]+ask[distinct])//2)
        ia=t.searchsorted(g.signal_ns,side="right")-1; ib=t.searchsorted(g.entry_ns,side="right")-1
        assert np.array_equal(t[ia],g.signal_ns)
        np.testing.assert_allclose(mid[ia]/NS,g.mid,rtol=0,atol=1e-8)
        filled=g.entry_ns.le(g.support_end_ns)
        np.testing.assert_allclose(mid[ib[filled]]/NS,g.loc[filled,"entry_mid"],rtol=0,atol=1e-8)
        direction,maturity=by_day(t,mid,*[g[c].to_numpy(np.int64) for c in ["signal_ns","entry_ns","support_end_ns","side"]])
        row=g[["origin_id","fold_id","scale","signal_ns","entry_ns","flip_ns","support_end_ns"]].copy()
        for j,key in enumerate(["fill","signal_postfill","signal_full"]):
            hit=direction[:,j]!=0; known=maturity[:,j]>=0; fav=direction[:,j]>0
            row[key+"_direction"]=np.where(hit,fav.astype(float),np.nan)
            row[key+"_reach"]=np.where(known,hit.astype(float),np.nan)
            row[key+"_maturity_ns"]=maturity[:,j]
            flip=g.flip_ns.to_numpy();br=(flip>0)&(flip<g.entry_ns.to_numpy()+900*NS)
            htime=maturity[:,j]
            earlier=hit&(~br|(htime<flip));tie=hit&br&(htime==flip);flip_first=br&(~hit|(flip<htime))
            k=np.select([earlier&fav,earlier&~fav,flip_first,tie&fav,tie&~fav,~hit&~br&known],
                        [0,1,2,3,4,5],default=-1).astype(np.int8)
            row[key+"_race"]=k
            row[key+"_race_ns"]=np.select([earlier|tie,flip_first,k==5],[htime,flip,htime],default=-1).astype(np.int64)
        observed.append(row)
        if len(observed)%50==0:print("native days",len(observed),flush=True)
    out=pd.concat(observed).sort_index()
    np.testing.assert_array_equal(out.origin_id,meta.origin_id)
    original=np.load(RUN/"data/arrays.npz")
    np.testing.assert_array_equal(out.fill_direction,original["y_dir"][:,1])
    np.testing.assert_array_equal(out.fill_reach,original["y_reach"][:,1])
    old=pd.read_parquet(RUN/"data/race_labels.parquet")
    np.testing.assert_array_equal(out.fill_race,old.race_class)
    np.testing.assert_array_equal(out.fill_race_ns,old.race_maturity_ns)
    np.testing.assert_array_equal(out.fill_maturity_ns,d.maturity_15_ns)
    out.to_parquet(HERE/"labels.parquet",index=False)
    counts=[]
    outer=out[out.fold_id>=0]
    for base,g in [("all",outer),*outer.groupby("scale")]:
        for a,b in [("fill","signal_postfill"),("signal_postfill","signal_full"),("fill","signal_full")]:
            y=g[a+"_direction"];v=g[b+"_direction"]; common=y.notna() & v.notna()
            ka=g[a+"_race"];kb=g[b+"_race"]; both=ka.ge(0)&kb.ge(0)
            counts.append(dict(base=base,from_label=a,to_label=b,n=len(g),both_direction=common.sum(),
                    switched_directions=(y[common]!=v[common]).sum(),from_up=int((y[common]==1).sum()),to_up=int((v[common]==1).sum()),
                    changed_reachability=(g[a+"_reach"].fillna(-1)!=g[b+"_reach"].fillna(-1)).sum(),
                    both_race=both.sum(),race_changes=(ka[both]!=kb[both]).sum(),
                    hits_at_fill=((g[b+"_maturity_ns"]==g.entry_ns)&v.notna()).sum(),
                    hits_before_fill=((g[b+"_maturity_ns"]<g.entry_ns)&v.notna()).sum()))
    pd.DataFrame(counts).to_csv(HERE/"agreement.csv",index=False)
    (HERE/"verification.json").write_text(json.dumps(dict(physical_days=len(observed),rows=len(out),
            exact_old_direction=True,exact_old_reach=True,exact_old_race=True,exact_both_maturities=True),indent=2),encoding="utf-8")
    print(pd.DataFrame(counts).to_string(index=False))


if __name__=="__main__": main()
