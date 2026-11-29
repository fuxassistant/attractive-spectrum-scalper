"""Observed zone arrivals, sustained break/rejection and subsequent POI publications."""
import numpy as np
from numba import njit

from .prepare import NS


@njit(cache=True)
def interactions(mid, seg, center, first):
    records = []
    armed = 0
    entry = -1
    streak = 0
    last_state = 0
    for i in range(first,len(mid)):
        if seg[i]<0 or (i>0 and seg[i]!=seg[i-1]):
            armed,entry,streak,last_state = 0,-1,0,0
        if seg[i]<0:
            continue
        d = mid[i]-center
        if entry<0:
            if d<=-1.5:
                armed = 1
            elif d>=1.5:
                armed = -1
            elif armed and abs(d)<=.5:
                entry = i
            elif armed*d>.5:
                # A sampled jump over the entire band is not an observed encounter.
                armed = 0
            continue
        state = 1 if d*armed>=1 else -1 if d*armed<=-1 else 0
        streak = streak+1 if state==last_state and state else int(state!=0)
        last_state = state
        if streak>=30 or i-entry>=600:
            if streak>=30:
                records.append((entry,i,armed,state))
            armed = 1 if d<=-1.5 else -1 if d>=1.5 else 0
            entry,streak,last_state = -1,0,0
    arr = np.empty((len(records),4),np.int64)
    for i,row in enumerate(records):
        arr[i,0],arr[i,1],arr[i,2],arr[i,3] = row
    return arr


def children(t,born,centers,scales,origins,confirmed,cut,center,side,confirmed_retests=None):
    """Only levels first evidenced on the outgoing side in this post-event window."""
    lo,hi = t.searchsorted([confirmed,cut],side="right")
    distance = (centers[lo:hi]-center)*side
    take = (born[lo:hi]>confirmed)&(distance>.5)&(distance<=20)
    prices = centers[lo:hi][take]
    scales = scales[lo:hi][take]
    kinds = origins[lo:hi][take]
    unique = np.unique(prices)
    confluent = sum(len(np.unique(scales[prices==px]))>=2 for px in unique)
    novel = np.setdiff1d(unique,centers[:lo]) if len(unique) else unique
    is_new = np.isin(prices,novel)
    quality = dict(newq_confluent=sum(len(np.unique(scales[prices==px]))>=2 for px in novel),
                   newq_max_scale=scales[is_new].max() if len(novel) else 0,
                   newq_origins=len(np.unique(prices[is_new&(kinds==1)])),
                   newq_stops=len(np.unique(prices[is_new&(kinds==0)])),
                   newq_extent=distance[take][is_new].max() if len(novel) else 0.)
    if confirmed_retests is not None:
        held,broken = 0,0
        for px in novel:
            first_pub = t[lo:hi][take][prices==px][0]
            reactions = confirmed_retests(px,first_pub,cut)
            held += int(np.any(reactions[:,3]==-1))
            broken += int(np.any(reactions[:,3]==1))
        quality.update(newq_held=held,newq_broken=broken)
    return dict(levels=len(unique),new_levels=len(novel),reconfirmed=len(unique)-len(novel),
                confluent=confluent,max_scale=scales.max() if len(scales) else 0,
                origins=len(np.unique(prices[kinds==1])),stops=len(np.unique(prices[kinds==0])),
                extent=distance[take].max() if take.any() else 0.,**quality)


class ZoneMap:
    def __init__(self, seconds, zones):
        self.time = seconds.t.to_numpy()
        self.mid = (seconds.bid.to_numpy()+seconds.ask.to_numpy())/2
        self.seg = seconds.seg.to_numpy()
        self.z = zones.sort_values("t",kind="stable")
        self.zt = self.z.t.to_numpy()
        self.born = self.z.born.to_numpy()
        self.prices = self.z.center.to_numpy()
        self.sc = self.z.sc.to_numpy()
        self.kinds = self.z.origin.to_numpy()
        self.ptr = 0
        self.known = {}
        self.histories = {}
        self.segment_ends = np.r_[np.flatnonzero(np.diff(self.seg)!=0),len(self.seg)-1]

    def advance(self, when):
        end = self.zt.searchsorted(when,side="right")
        if end<self.ptr:
            raise ValueError("Zone map queried out of order")
        for j in range(self.ptr,end):
            px = self.prices[j]
            rec = self.known.setdefault(px,dict(first=self.zt[j],count=0,max_scale=0,last=0))
            rec["count"] += 1
            rec["max_scale"] = max(rec["max_scale"],self.sc[j])
            rec["last"] = self.zt[j]
        self.ptr = end

    def locations(self,mid,minimum):
        near = [px for px,r in self.known.items() if abs(px-mid)<=.5 and
                (r["count"]>=2 or r["max_scale"]>=200)]
        if not near:
            return None,{}
        center = min(near,key=lambda p:(abs(p-mid),-self.known[p]["max_scale"],-self.known[p]["count"],p))
        targets = {}
        for side in (-1,1):
            options = [p for p,r in self.known.items() if r["max_scale"]>=200 and (p-mid)*side-.5>=minimum]
            if options:
                targets[side] = min(options,key=lambda p:abs(p-mid))
        return center,targets

    def snapshot(self,px,i):
        r = self.known[px]
        if px not in self.histories:
            first = self.time.searchsorted(r["first"],side="left")
            self.histories[px] = interactions(self.mid,self.seg,px,first)
        hist = self.histories[px]
        history = hist[:hist[:,1].searchsorted(i,side="right")]
        now = self.time[i]
        values = dict(count=r["count"],max_scale=r["max_scale"],age=(now-r["first"])/NS,
                      last_pub_age=(now-r["last"])/NS)
        for name,kind in (("break",1),("reject",-1)):
            past = history[history[:,3]==kind]
            values[f"{name}_n"] = len(past)
            if not len(past):
                continue
            entry,resolved,approach,_ = past[-1]
            direction = approach*kind
            confirm = self.time[resolved]
            seg_end = self.segment_ends[self.segment_ends.searchsorted(resolved)]
            end = min(i,seg_end,self.time.searchsorted(confirm+900*NS,side="right")-1)
            # Measure the outgoing excursion through the first return to the band.
            phase = (self.mid[resolved:end+1]-px)*direction
            ret = np.flatnonzero(phase<=.5)
            if len(ret):
                end = resolved+ret[0]
            extent = np.max((self.mid[entry:end+1]-px)*direction)-.5
            chain = children(self.zt,self.born,self.prices,self.sc,self.kinds,
                             confirm,self.time[end],px,direction,self.confirmed_retests)
            post = dict(age=(now-confirm)/NS,extent=extent,side=direction,
                        held_s=(self.time[end]-confirm)/NS,**{"child_"+k:v for k,v in chain.items()})
            values.update({f"{name}_{k}":v for k,v in post.items()})
        return values

    def confirmed_retests(self,px,start,cut):
        lo = self.time.searchsorted(start)
        hi = self.time.searchsorted(cut,side="right")
        return interactions(self.mid[lo:hi],self.seg[lo:hi],px,0)
