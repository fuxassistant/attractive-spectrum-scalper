"""Causal market patches and labels derived only from paths after the forecast origin."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from experiments.poi_route_risk.prepare import CACHE, NS


OUT = Path("research_results/poi_range_ssl")
VISITS = Path("research_results/poi_selfcrit_90/visits.parquet")
HORIZONS = (1, 5, 15, 30, 60, 90)
DISTANCES = np.array([.5, 1., 2., 4., 8.])
OFFSETS = np.r_[-DISTANCES[::-1], DISTANCES]
EVENTS = ("expansion", "large_move", "compression", "rotation")
# Smaller than the smallest half-tick on this grid. An exact threshold touch
# can differ by ~1e-12 USD when two native prices have first been divided to floats.
PRICE_EPS = 1.e-8
CONTEXT = ["x_risk","side","x_minutes_from_london","x_spread","x_range60","x_range300",
           "x_move60","x_move300","x_eff60","x_eff300","x_near60","x_volume300",
           "x_vwap_gap60","x_vwap_gap300","x_vwap_sd300","x_vwap_slope300",
           "x_r50_direction","x_r100_direction","x_r200_direction","x_r500_direction",
           "x_b_break_n","x_b_reject_n","x_b_break_age_min","x_b_reject_age_min",
           "x_b_break_penetration","x_b_reject_penetration","x_prior_close_offset"]
CHANNELS = ["open_rel","high_rel","low_rel","close_rel","path","spread","gap_vwap60",
            "gap_vwap300","slope_vwap300","gap_vwap1800","sd300","log_volume300",
            "log_scale","sin_london_clock","cos_london_clock"]


@njit(cache=True)
def race(path, lower, upper, dwell, length):
    nup, ndn = 0, 0
    for j in range(min(length,len(path))):
        nup = nup+1 if path[j]>=upper-PRICE_EPS else 0
        ndn = ndn+1 if path[j]<=lower+PRICE_EPS else 0
        if nup==dwell:
            return 2,j
        if ndn==dwell:
            return 0,j
    return (1 if len(path)>=length else -1), -1


@njit(cache=True)
def label_path(path, origin, low, high):
    """Absolute midpoint samples strictly after the origin, up to the first loss of support."""
    width = high-low
    scale = max(width,.5)
    targets = np.full((len(HORIZONS),3),-1,np.int8)
    for i,h in enumerate(HORIZONS):
        n = h*60
        if len(path)<n:
            continue
        sl = path[:n]
        targets[i,0] = np.searchsorted(OFFSETS,(sl[-1]-origin+PRICE_EPS)/scale,side="right")
        targets[i,1] = np.searchsorted(DISTANCES,(sl.max()-origin+PRICE_EPS)/scale,side="right")
        targets[i,2] = np.searchsorted(DISTANCES,(origin-sl.min()+PRICE_EPS)/scale,side="right")
    expansion, release_i = race(path,low-.25*scale,high+.25*scale,15,300)
    far = max(5.,2*scale)
    large, _ = race(path,origin-far,origin+far,60,5400)
    shrink = -1
    if len(path)>=300 and width>0:
        later = np.max(path[240:300])-np.min(path[240:300])
        shrink = 0 if later<=.75*width+PRICE_EPS else (2 if later>=1.5*width-PRICE_EPS else 1)
    # Both original edges strictly before any established expansion count as a rotation.
    before = min(300,len(path)) if release_i<0 else release_i
    rot = -1
    if before>0 and width>0:
        if path[:before].min()<=low+PRICE_EPS and path[:before].max()>=high-PRICE_EPS:
            rot = 1
        elif release_i>=0 or len(path)>=300:
            rot = 0
    return targets, np.array([expansion,large,shrink,rot],np.int8)


def visits():
    frame = pd.read_parquet(VISITS)
    frame = frame[frame.visit.eq(1) & ~frame.active_at_origin].copy()
    frame["distance_B"] = (frame.x_dist_return-1).abs()
    frame = frame.sort_values(["date","visit_ns","selected","distance_B","episode_id"],
                              ascending=[True,True,False,True,True])
    return frame.drop_duplicates(["date","visit_ns"]).reset_index(drop=True)


class Day:
    def __init__(self, frame):
        self.t = frame.t.to_numpy()
        self.seg = frame.seg.to_numpy()
        self.entry = frame.entry.to_numpy()
        self.mid = (frame.ask.to_numpy()+frame.bid.to_numpy())*.5
        self.spread = frame.ask.to_numpy()-frame.bid.to_numpy()
        self.vw60 = frame.vw60.to_numpy()
        self.vw300 = frame.vw300.to_numpy()
        self.vw1800 = frame.vw1800.to_numpy()
        self.sd = frame.sd300.to_numpy()
        self.volume = frame.volume300.to_numpy()
        self.ends = np.r_[np.flatnonzero(np.diff(self.seg))+1,len(frame)]

    def supported(self,i):
        return i>=899 and i<len(self.t) and self.seg[i]>=0 and self.seg[i-899]==self.seg[i] and self.entry[i]

    def window(self,i, london_hour):
        w = self.mid[i-899:i+1].reshape(30,30)
        end = np.arange(i-870,i+1,30)
        start = end-29
        mid = w[-1,-1]
        low, high = w[-2:].min(), w[-2:].max()
        scale=max(.5,high-low)
        angle=london_hour*2*np.pi/24
        seq = np.column_stack(((w[:,0]-mid)/scale,(w.max(1)-mid)/scale,(w.min(1)-mid)/scale,
                               (w[:,-1]-mid)/scale,np.abs(np.diff(w,axis=1)).sum(1)/scale,
                               self.spread[end]/scale,(w[:,-1]-self.vw60[end])/scale,
                               (w[:,-1]-self.vw300[end])/scale,(self.vw300[end]-self.vw300[start])/scale,
                               (w[:,-1]-self.vw1800[end])/scale,self.sd[end]/scale,
                               np.log1p(self.volume[end]),np.full(30,np.log(scale)),
                               np.full(30,np.sin(angle)),np.full(30,np.cos(angle))))
        return seq.astype(np.float32),float(low),float(high)

    def sample(self,i,london_hour):
        seq,low,high=self.window(i,london_hour)
        end = min(i+5401,self.ends[self.ends.searchsorted(i,"right")], len(self.t)-1)
        targets,events=label_path(self.mid[i+1:end],self.mid[i],low,high)
        return seq,low,high,targets,events


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    points = visits()
    sources = json.loads((CACHE.parent/"sources.json").read_text())
    sets = {role:([],[],[],[]) for role in ("pretrain","visits")}
    meta = []
    for src in sources:
        date=src["date"]
        day=Day(pd.read_parquet(CACHE/date/"seconds.parquet"))
        london = pd.Timestamp(date+" 08:00",tz="Europe/London").value
        if date<"2026-04-01":
            for i in np.flatnonzero(day.entry & (day.t%(180*NS)==0)):
                if not day.supported(i):
                    continue
                seq,_,_,y,_=day.sample(i,(day.t[i]-london)/(3600*NS))
                if y[0,0]>=0:
                    X,Y,_,days=sets["pretrain"]
                    X.append(seq); Y.append(y); days.append(date)
        for _,v in points.loc[points.date.eq(date)].iterrows():
            i=int(day.t.searchsorted(v.visit_ns,"right")-1)
            if not day.supported(i):
                continue
            assert day.t[i]==v.visit_ns, "Transition must be an observed second"
            seq,lo,hi,y,ev=day.sample(i,(day.t[i]-london)/(3600*NS))
            X,Y,E,D=sets["visits"]
            X.append(seq);Y.append(y);E.append(ev);D.append(date)
            names=["episode_id","date","split","visit_ns","selected","b_center",*CONTEXT]
            meta.append(dict(v[names],mid=day.mid[i],low=lo,high=hi,seg=day.seg[i],
                             width=hi-lo,scale=max(.5,hi-lo)))
    m=pd.DataFrame(meta)
    assert not m.duplicated(["date","visit_ns"]).any()
    m.to_parquet(OUT/"origins.parquet",index=False)
    for name,(x,y,e,d) in sets.items():
        np.savez_compressed(OUT/(name+".npz"),X=np.stack(x),levels=np.stack(y),events=np.asarray(e),
                            day=np.asarray(d))
        print(name,len(x),"observations;",len(set(d)),"dates")


if __name__=="__main__":
    main()
