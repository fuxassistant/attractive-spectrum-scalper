"""One later choice after a published two-dollar pass or retreat at a frozen POI."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.poi_contact_decision import data

NS = data.NS
GROUPS={**data.FEATURE_GROUPS,"context":data.FEATURE_GROUPS["context"]+
        ["reaction_sign","since_contact_s","contact_mark","contact_spread"]}
DEST=data.OUT/"reaction"
STATUS=["reaction","jump_at_contact","mandatory_before_reaction","no_reaction_5m","censored_before_reaction"]


@njit(cache=True,nogil=True)
def locate(t,b,a,entry,side,level,j):
    """Index j is the first eligible midpoint touch with mandatory barriers still live."""
    if side*(b[j]+a[j]-2*level)>=4*NS:
        return 1,-1,0
    i=np.searchsorted(t,entry,"right")-1
    paid=a[i] if side==1 else b[i]
    liq=b if side==1 else a
    window=t[j]+300*NS
    timer=entry+900*NS
    for k in range(j+1,len(t)):
        if t[k]>window or t[k]>=timer:
            break
        mark=side*(liq[k]-paid)
        if mark>=8*NS or mark<=-4*NS:
            return 2,-1,0
        progress=side*(b[k]+a[k]-2*level)
        if abs(progress)>=4*NS:
            return 0,k,1 if progress>0 else -1
    if timer<=window and timer<=t[-1]:
        return 2,-1,0
    if window<=t[-1]:
        return 3,-1,0
    return 4,-1,0


def verify_reference(o,t,b,a,status,decision,sign):
    level=round(o.level*NS)
    c=t.searchsorted(o.decision_ns,"left")
    progress=o.side*(b[c:]+a[c:]-2*level)
    window=o.decision_ns+300*NS
    end=min(o.entry_ns+900*NS,o.hold_trigger_ns) if o.hold_trigger_ns>=0 else o.entry_ns+900*NS
    known=(t[c:]>o.decision_ns)&(t[c:]<end)&(t[c:]<=window)
    hits=np.flatnonzero(known & (np.abs(progress)>=4*NS))
    if progress[0]>=4*NS:
        desired=1,-1,0
    elif len(hits):
        h=hits[0]
        desired=0,int(t[c+h]),int(np.sign(progress[h]))
    elif end<=window and end<=t[-1]:
        desired=2,-1,0
    else:
        desired=(3 if window<=t[-1] else 4),-1,0
    assert (status,decision,sign)==desired


def per_day(pair,catalog,events):
    day,rows=pair
    out=[]
    checks=0
    for group,raw,rb,ra in data.paths.quote_segments(day,rows,catalog):
        changed=np.r_[True,(np.diff(rb)!=0)|(np.diff(ra)!=0)]
        changed[-1]=True
        t,b,a=raw[changed],rb[changed],ra[changed]
        checked_states=set()
        for o in group.itertuples():
            j=t.searchsorted(o.decision_ns)
            assert t[j]==o.decision_ns
            side=int(o.side)
            level=round(o.level*NS)
            s,k,sign=locate(t,b,a,o.entry_ns,side,level,j)
            decision=int(t[k]) if k>=0 else -1
            fill=-1
            cash=np.nan
            feat=[np.nan]*13
            if k>=0:
                assert decision>o.decision_ns and (o.hold_trigger_ns<0 or decision<o.hold_trigger_ns)
                feat=list(data.state_features(t,b,a,o.entry_ns,side,k))
                for scale in (2,5):
                    clock=events.get((day,o.symbol,o.segment_start,scale))
                    cnt=0 if clock is None else clock.searchsorted(decision,"right")-clock.searchsorted(o.entry_ns,"right")
                    feat.append(cnt)
                if decision+data.LATENCY<=t[-1]:
                    fill=decision+data.LATENCY
                    ix=t.searchsorted(fill,"right")-1
                    cash=b[ix]/NS-o.entry_ask if side==1 else o.entry_bid-a[ix]/NS
                    cash=round(cash,8)
            if s not in checked_states or o.origin_id%193==0:
                verify_reference(o,raw,rb,ra,s,decision,sign)
                if k>=0:
                    jj=raw.searchsorted(o.decision_ns)
                    prefix=raw.searchsorted(decision,"right")
                    u,v,w=locate(raw[:prefix],rb[:prefix],ra[:prefix],o.entry_ns,side,level,jj)
                    assert u==0 and raw[v]==decision and w==sign
                    np.testing.assert_allclose(data.state_features(raw[:prefix],rb[:prefix],ra[:prefix],o.entry_ns,side,v),
                                               feat[:11],atol=1e-12,rtol=0)
                    if fill>=0:
                        ee=raw.searchsorted(o.entry_ns,"right")-1
                        ve=raw.searchsorted(fill,"right")-1
                        charge=(rb[ve]-ra[ee])/NS if side==1 else (rb[ee]-ra[ve])/NS
                        assert abs(cash-charge)<1e-9
                checked_states.add(s)
                checks+=1
            out.append([o.origin_id,STATUS[s],decision,sign if k>=0 else np.nan,fill,cash,*feat])
    return out,checks


def build(name):
    forward=name=="forward"
    src=data.OUT/(name+".parquet")
    d=pd.read_parquet(src)
    candidates=d[d.eligible]
    folder=data.ATLAS/"forward" if forward else data.ATLAS
    all_events=pd.read_parquet(folder/"map_events.parquet",columns=["date","symbol","segment_start","scale","available_ns"])
    events={key:np.sort(group.available_ns.to_numpy()) for key,group in
            all_events[all_events.scale.isin([2,5])].groupby(["date","symbol","segment_start","scale"])}
    catalog=data.catalog_for(forward)
    blocks=[]
    checked=0
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,(rows,n) in enumerate(pool.map(lambda pair:per_day(pair,catalog,events),candidates.groupby("date"))):
            checked+=n
            blocks+=rows
            if i%60==0:
                print(name,i+1,"sessions",len(blocks),flush=True)
    features=GROUPS["position"]+GROUPS["path"]
    values=pd.DataFrame(blocks,columns=["origin_id","next_status","decision_ns","reaction_sign","close_exit_ns","close_cash",*features])
    assert len(values)==len(candidates)
    d.rename(columns={"status":"contact_status","decision_ns":"contact_ns","mark":"contact_mark",
                      "spread":"contact_spread","level_age_s":"contact_level_age"},inplace=True)
    d.drop(columns=["eligible","close_exit_ns","close_cash",*[c for c in features if c in d]],inplace=True)
    d=d.merge(values,on="origin_id",how="left",validate="one_to_one")
    # Preserve integer nanoseconds through nullable joins. Float64 casts corrupt the event clock.
    for col in ["decision_ns","close_exit_ns"]:
        exact=values.set_index("origin_id")[col].reindex(d.origin_id,fill_value=-1)
        d[col]=exact.to_numpy(dtype="int64")
    d["status"]=d.next_status.fillna(d.contact_status)
    d.drop(columns=["next_status"],inplace=True)
    d["eligible"]=d.decision_ns.ge(0)
    d["since_contact_s"]=((d.decision_ns-d.contact_ns)/NS).where(d.eligible)
    d["level_age_s"]=d.contact_level_age+d.since_contact_s
    assert d.eligible.equals(d.status.eq("reaction"))
    assert (d.loc[d.eligible,"since_contact_s"].between(0,300,inclusive="right")).all()
    assert d.close_exit_ns.ge(0).equals(d.close_cash.notna())
    paired=d.eligible & d.hold_cash.notna()
    assert d.loc[paired,"close_cash"].notna().all()
    dest=DEST/(name+".parquet")
    tmp=dest.with_suffix(".partial")
    d.to_parquet(tmp,index=False)
    tmp.replace(dest)
    oot=d[d.fold_id.ge(0)]
    return dict(rows=len(d),input_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                output_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),raw_checked=checked,
                eligible=int(d.eligible.sum()),paired_known=int(paired.sum()),
                test_states=oot.status.value_counts().to_dict(),test_sign=oot.reaction_sign.value_counts().to_dict())


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    (DEST/"features.json").write_text(json.dumps(GROUPS,indent=2))
    receipt={name:build(name) for name in ["forward","origins"]}
    (DEST/"data_receipt.json").write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt,indent=2),flush=True)


if __name__=="__main__":
    main()
