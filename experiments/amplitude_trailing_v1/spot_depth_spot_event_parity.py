"""Clock-weighted and price-update-weighted checks of the two recorded feeds, without trade labels."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import spot_depth_spot_parity as source
from .build import sha256,write_json


def collapse_mismatches(clock,length,unequal):
    """Join successive unequal intervals while continuous selected clock time is known."""
    rows=np.flatnonzero(unequal&(length>0))
    if not len(rows):return np.empty(0,dtype="int64")
    start=clock[rows];end=start+length[rows]
    groups=np.r_[0,np.flatnonzero(start[1:]!=end[:-1])+1,len(rows)]
    return end[groups[1:]-1]-start[groups[:-1]]


def run():
    dest=source.OUT;parent=json.loads((dest/"complete.json").read_text())
    hashes,events=source.loads()
    if hashes!=parent["inputs"]:raise ValueError("Recorded spot/depth source changed")
    direct,regq,_,_=source.direct(events);depth,regd,_,_=source.depth(events)
    counts=[];durations=[];examples=[];catchup=[]
    for date in source.DATES:
        start=pd.Timestamp(date,tz="UTC").value//10**6;end=start+86400000
        sq=direct[direct.recv.between(start,end-1)];sd=depth[depth.recv.between(start,end-1)]
        left=max(sq.recv.min(),sd.recv.min());right=min(sq.recv.max(),sd.recv.max())+1
        extra=events.time.to_list()+[b for l,r in regq+regd for b in (l,r+1)]
        ticks=np.unique(np.r_[sq.recv.to_numpy(),sd.recv.to_numpy(),extra,left,right])
        ticks=ticks[(ticks>=left)&(ticks<=right)];g=ticks[:-1]
        q=source.asof(direct,g);d=source.asof(depth,g);age=source.publication_age(d,q,g)
        good=source.suspend(g,regq+regd,events)&source.direct_epoch(q,g,events)&q.valid.to_numpy()&d.valid.to_numpy()
        fresh=good&(age.max(1)<1000)
        max_length=np.maximum(0,1000-age.max(1))
        length=np.where(fresh,np.minimum(np.diff(ticks),max_length),0)
        spot_change=np.r_[False,np.diff(q.bid.to_numpy())!=0]|np.r_[False,np.diff(q.ask.to_numpy())!=0]
        depth_change=np.r_[False,np.diff(d.bid.to_numpy())!=0]|np.r_[False,np.diff(d.ask.to_numpy())!=0]
        spot_change&=q.recv.to_numpy()==g;depth_change&=d.recv.to_numpy()==g
        gap=np.maximum(abs(q.bid-d.bid),abs(q.ask-d.ask)).to_numpy()
        for role,sel in (("either_price_change",spot_change|depth_change),("spot_price_change",spot_change),
                ("depth_price_change",depth_change),("joint_change_same_ms",spot_change&depth_change),
                ("spot_change_only_this_ms",spot_change&~depth_change),("depth_change_only_this_ms",depth_change&~spot_change)):
            mask=sel&fresh
            row=source.metrics(d,q,mask)
            counts.append(dict(date=date,source_event=role,events=row.pop("seconds"),**row))
        for leading,first,second,front,other in (("direct_spot",spot_change,depth_change,q,d),
                                                  ("positive_depth",depth_change,spot_change,d,q)):
            initiators=np.flatnonzero(fresh & first & ~second & (gap>0))
            next_one=np.flatnonzero(first);next_other=np.flatnonzero(second)
            first_after=np.searchsorted(next_one,initiators,"right")
            other_after=np.searchsorted(next_other,initiators,"right")
            fnext=np.r_[next_one,len(g)][first_after]
            onext=np.r_[next_other,len(g)-1][other_after]
            observed=(other_after<len(next_other))&(onext<fnext)&fresh[onext]
            observed&=(front.epoch.to_numpy()[initiators]==front.epoch.to_numpy()[onext])
            observed&=(other.epoch.to_numpy()[initiators]==other.epoch.to_numpy()[onext])
            observed&=(front.bid.to_numpy()[initiators]==other.bid.to_numpy()[onext])
            observed&=(front.ask.to_numpy()[initiators]==other.ask.to_numpy()[onext])
            delay=g[onext]-g[initiators]
            catchup.append(dict(date=date,leading_publication=leading,unequal_single_source_changes=len(initiators),
                     **{f"next_other_matches_by_{span}ms":int(np.sum(observed&(delay<=span))) for span in (1,2,5,20,50,100)}))
        unequal=gap>0
        runs=collapse_mismatches(g,length,unequal)
        durations.append(dict(date=date,observed_ms=int(length.sum()),mismatched_ms=int(length[unequal].sum()),
                exact_both_time_fraction=float(length[~unequal].sum()/length.sum()),
                more_than_cent_ms=int(length[gap>1000].sum()),more_than_10c_ms=int(length[gap>10000].sum()),
                mismatch_intervals=len(runs),q50_ms=float(np.median(runs)),q90_ms=float(np.quantile(runs,.90)),
                q99_ms=float(np.quantile(runs,.99)),longest_ms=int(runs.max())))
        # Largest simultaneous price discrepancy in a positive-duration fresh interval, with actual recorded clocks.
        ranked=np.argsort(np.where(length>0,gap,-1))[::-1];used=set()
        for ix in ranked:
            if g[ix]//60000 in used:continue
            used.add(g[ix]//60000)
            examples.append(dict(date=date,available_utc=pd.Timestamp(g[ix],unit="ms",tz="UTC"),span_ms=int(length[ix]),
                               spot_bid=q.bid.iat[ix]/source.UNIT,spot_ask=q.ask.iat[ix]/source.UNIT,
                               depth_bid=d.bid.iat[ix]/source.UNIT,depth_ask=d.ask.iat[ix]/source.UNIT,
                               spot_bid_age_ms=age[ix,0],spot_ask_age_ms=age[ix,1],
                               depth_bid_age_ms=age[ix,2],depth_ask_age_ms=age[ix,3]))
            if len(used)==3:break
    names={"native_event_timing.csv":counts,"native_time_coverage.csv":durations,"disagreement_examples.csv":examples,
           "next_publication_agreement.csv":catchup}
    for name,rows in names.items():pd.DataFrame(rows).to_csv(dest/name,index=False)
    write_json(dest/"native_complete.json",dict(source=sha256(Path(__file__)),seconds_contract=sha256(dest/"complete.json"),
                 outputs={name:sha256(dest/name) for name in names}))


if __name__=="__main__":
    run()
