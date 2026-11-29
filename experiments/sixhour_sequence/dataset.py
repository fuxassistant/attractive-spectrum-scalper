"""Decision-time geometry, native flow and two event sequences for a GC POI route."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT, NS, index_at
from experiments.poi_reversal_cost.contact import exit_contact
from experiments.poi_reversal_cost.replay import detect
from experiments.small_take_player.inputs import folder, is_sep
from experiments.poi_route_risk.prepare import build_clocks

ROOT=Path(__file__).resolve().parents[2]
RES=ROOT/"research_results"
OUT=RES/"sixhour_sequence"
NS5=5*60*NS
LENGTH=12
KINDS=["low","high","dwell","mixed"]
CLOCKS=["London","LBMA_AM","COMEX_legacy","NYSE","LBMA_PM","London_FX",
        "GC_settle_open","SGE_night_end","SGE_night_open"]
GEOM=["minutes","remain","side","n","elapsed","peak","eff","spread","prior_visits"]
SNAP=["flow30","volume30","volume300","flow300","range30","drift30","spread30",
      "flips","effvol30","vw60","vw300","vw1800","vwlon","sd300","sd1800",
      "nearest_ahead","nearest_behind","levels","level_ratio","lag_sec"]
TOKEN_BASE=["age","delta_time","relative_level","step","speed","print_count",
            "volume","imbalance","price_per_volume","past_visible"]


class TapeFeatures:
    def __init__(self,t,size,side):
        self.t=np.asarray(t)
        if np.any(np.diff(self.t)<0):
            raise ValueError("Publication order reversed on trade tape")
        self.volume=np.r_[0,np.cumsum(size,dtype=np.int64)]
        qty=np.where(side==66,size,np.where(side==65,-size,0))
        self.delta=np.r_[0,np.cumsum(qty,dtype=np.int64)]

    def flow(self,left,right):
        lo=self.t.searchsorted(left,"right")
        hi=self.t.searchsorted(right,"right")
        return hi-lo,self.volume[hi]-self.volume[lo],self.delta[hi]-self.delta[lo]


class MissingTape:
    def flow(self,left,right):
        return np.nan,np.nan,np.nan


def stream_view(times,prices,segments,meta,now,seg,center,side,length,flow):
    """Left-pad after scaling. No token or transition is allowed across a gap."""
    end=int(times.searchsorted(now,"right"))
    first=max(0,end-length,int(times.searchsorted(now-2*3600*NS,"left")))
    indices=np.arange(first,end)
    indices=indices[segments[indices]==seg] if seg>=0 else indices[:0]
    result=np.full((length,len(TOKEN_BASE)+meta.shape[1]),np.nan,dtype=np.float32)
    if not len(indices):
        return result,0
    pos=length-len(indices)
    for offset,k in enumerate(indices):
        stamp=times[k]
        age=(now-stamp)/NS
        step=dt=rate=imbalance=price_eff=volume=cnt=np.nan
        known=k>0 and segments[k-1]==seg and stamp-times[k-1]<=7200*NS
        if known:
            dt=(stamp-times[k-1])/NS
            step=side*(prices[k]-prices[k-1])
            cnt,volume,delta=flow.flow(times[k-1],stamp)
            rate=step/max(dt,.1)
            if volume:
                imbalance=side*delta/volume
                price_eff=100*step/volume
        result[pos+offset]=[np.log1p(age),np.log1p(dt),side*(prices[k]-center),step,rate,
                            np.log1p(cnt),np.log1p(volume),imbalance,price_eff,float(known),*meta[k]]
    return result,len(indices)


def clocks_stream(ep,seconds):
    # First approaches and departures of each announced zone; simultaneous origins use a stable id.
    a=ep[ep.n.eq(1)].sort_values(["ns","id"]).drop_duplicates("ns")
    stamps=a.ns.to_numpy()
    grid=seconds.t.to_numpy()
    idx=grid.searchsorted(stamps,"right")-1
    seg=np.where(idx>=0,seconds.seg.to_numpy()[np.maximum(idx,0)],-1)
    meta=np.column_stack([a.stage.eq("leave"),a.kind.eq("dwell"),a.kind.eq("high"),a.side,
                          np.log1p(a.remaining.clip(lower=0)),a.spread])
    return stamps,a.center.to_numpy(),seg,meta


def market_stream(zones):
    a=zones.loc[zones.sc>=100].sort_values(["t","sc","origin","center"])
    a=a.drop_duplicates("t",keep="last")
    meta=np.column_stack([a.sc/100,a.origin,a.di,np.log1p((a.t-a.born)/NS)])
    return a.t.to_numpy(),a.center.to_numpy(),a.seg.to_numpy(),meta


def local_grid(s,flow,marks,stamp,center,side,mid_now):
    t=s.t.to_numpy()
    j=int(t.searchsorted(stamp,"right")-1)
    if j<0 or s.seg.iat[j]<0 or stamp-t[j]>NS:
        return np.full(len(SNAP),np.nan),-1
    seg=s.seg.iat[j]
    _,v30,b30=flow.flow(stamp-30*NS,stamp)
    _,v300,b300=flow.flow(stamp-300*NS,stamp)
    m=(s.bid.iloc[max(0,j-30):j+1].to_numpy()+s.ask.iloc[max(0,j-30):j+1].to_numpy())/2
    spread=s.ask.iat[j]-s.bid.iat[j]
    width=net=change=flips=np.nan
    if j>=30 and s.seg.iat[j-30]==seg and np.all(np.isfinite(m)):
        width=np.ptp(m)
        net=side*(mid_now-m[0])
        change=spread-(s.ask.iat[j-30]-s.bid.iat[j-30])
        nz=np.diff(np.r_[m,mid_now]); nz=nz[nz!=0]
        flips=np.count_nonzero(nz[:-1]*nz[1:]<0)
    mt,px,ms,_=marks
    lo,hi=mt.searchsorted([stamp-1800*NS,stamp],side="right")
    nearby=np.unique(np.round(2*px[lo:hi][ms[lo:hi]==seg])/2)
    distances=side*(nearby-mid_now)
    ahead=distances[distances>0]
    behind=-distances[distances<0]
    ahead=np.min(ahead) if len(ahead) else np.nan
    behind=np.min(behind) if len(behind) else np.nan
    result=[side*b30/max(1,v30),np.log1p(v30),np.log1p(v300),side*b300/max(1,v300),
            width,net,change,flips,100*net/max(1,v30) if np.isfinite(v30) else np.nan,
            *[side*(mid_now-s[c].iat[j]) for c in ["vw60","vw300","vw1800","vwlon"]],
            s.sd300.iat[j],s.sd1800.iat[j],ahead,behind,np.log1p(len(nearby)),
            ahead/(ahead+behind) if np.isfinite(ahead+behind) else np.nan,(stamp-t[j])/NS]
    return np.asarray(result,dtype=np.float32),seg


class DayView:
    def __init__(self,day,episodes,data=None):
        path=folder(day)
        if (path/"seconds.parquet").is_file():
            self.s=pd.read_parquet(path/"seconds.parquet")
            self.marks=market_stream(pd.read_parquet(path/"zones.parquet"))
        else:
            # The July 3 holiday has executable quotes, and no print archive.
            raw,t,b,a,seg=data if data is not None else tape(day)
            grid=np.arange(pd.Timestamp(day,tz="UTC").value,
                           pd.Timestamp(day+" 17:00",tz="America/New_York").value+NS,NS)
            j=np.clip(t.searchsorted(grid,"right")-1,0,len(t)-1)
            k=np.clip(raw.searchsorted(grid,"right")-1,0,len(raw)-1)
            ok=(raw[k]<=grid)&(grid-raw[k]<=15*NS)&(seg[j]>=0)
            self.s=pd.DataFrame(dict(t=grid,seg=np.where(ok,seg[j],-1),
                                     bid=np.where(ok,b[j]/10,np.nan),ask=np.where(ok,a[j]/10,np.nan)))
            for col in ["vw60","vw300","vw1800","vwlon","sd300","sd1800"]: self.s[col]=np.nan
            _,zones=build_clocks(t,b.astype("int64")*(NS//10),a.astype("int64")*(NS//10),seg)
            self.marks=market_stream(zones)
        self.visits=clocks_stream(episodes,self.s)
        prints=(RES/"sixhour_forward/inputs/prints"/(day+".parquet") if is_sep(day)
                else ROOT/"data/derived/trades_v1"/(day+".parquet"))
        if is_sep(day) and not prints.is_file():
            raise FileNotFoundError("Native trade-side reconstruction pending: "+str(prints))
        if prints.is_file():
            v=pd.read_parquet(prints,columns=["ts_recv","size","side"])
            self.flow=TapeFeatures(v.ts_recv.to_numpy(),v["size"].to_numpy(),v.side.to_numpy())
        else:
            self.flow=MissingTape()

    def encode(self,stamp,center,side,mid):
        snap,seg=local_grid(self.s,self.flow,self.marks,stamp,center,side,mid)
        lanes=[]
        for stream in (self.marks,self.visits):
            t,px,sg,meta=stream
            x,n=stream_view(t,px,sg,meta,stamp,seg,center,side,LENGTH,self.flow)
            signfield=len(TOKEN_BASE)+(2 if stream is self.marks else 3)
            x[:,signfield]*=side
            lanes.append((x,n))
        return snap,lanes


def run_day(args):
    day,ep=args
    data=tape(day)
    raw,t,b,a,seg=data
    mid=(b+a)/20.
    view=DayView(day,ep,data)
    rows=[];snapshots=[];renko=[];clock=[]
    for r in ep[ep.stage=="leave"].itertuples():
        i=index_at(raw,t,seg,r.ns)
        end=t.searchsorted(r.deadline,"left")
        if i<0: continue
        z=r.side*(mid[i:end]-r.center)
        ix,peaks,elapsed,eff=detect(t[i:end],z,seg[i:end],0,len(z),r.ns,4.)
        if ix[2]<0: continue
        k=i+ix[2]; stamp=max(r.ns,t[k]); side=-r.side
        if stamp+LAT>=r.deadline: continue
        cap4,end4,kind4=exit_contact(data,stamp,r.deadline,side,r.center,4.)
        capinf,endinf,kindinf=exit_contact(data,stamp,r.deadline,side,r.center,np.inf)
        spread=(a[k]-b[k])/10.
        x,streams=view.encode(stamp,r.center,side,mid[k])
        snapshots.append(x);renko.append(streams[0][0]);clock.append(streams[1][0])
        rows.append(dict(id=r.origin+"_"+str(r.n),origin=r.origin,n=r.n,day=day,signal=stamp,
            deadline=r.deadline,symbol=r.symbol,split=r.split,kind=r.kind,clock=r.clock,side=side,
            minutes=(r.deadline-stamp)/(60*NS),remain=side*(r.center-mid[k])-.5,spread=spread,
            prior_visits=r.prior_visits,peak=peaks[2],elapsed=elapsed[2],eff=eff[2],ret=r.returned,
            pnl4=cap4,end4=end4,kind4=kind4,pnl_inf=capinf,end_inf=endinf,kind_inf=kindinf,
            nr=streams[0][1],nc=streams[1][1]))
    return rows,snapshots,renko,clock


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    ep=pd.read_parquet(RES/"session_poi_profile/episodes.parquet")
    mag=pd.read_parquet(RES/"session_poi_profile/magnitudes.parquet",columns=["id","returned"])
    ep=ep.merge(mag,on="id",validate="one_to_one")
    clock=pd.read_parquet(RES/"poi_return_trend/events.parquet",columns=["event_id","clock"])
    ep=ep.merge(clock,left_on="origin",right_on="event_id",validate="many_to_one")
    buckets=[[],[],[],[]]
    with ThreadPoolExecutor(2) as pool:
        for n,result in enumerate(pool.map(run_day,ep.groupby("day")),1):
            for bucket,items in zip(buckets,result):bucket.extend(items)
            if n%25==0: print(n,len(buckets[0]),flush=True)
    f=pd.DataFrame(buckets[0])
    f["ret"]=f.ret.where(f.ret>=0)
    assert f.id.is_unique
    f.to_parquet(OUT/"rows.parquet",index=False)
    np.savez_compressed(OUT/"streams.npz",snap=np.asarray(buckets[1]),renko=np.asarray(buckets[2]),clock=np.asarray(buckets[3]))
    first=f[f.n==1].set_index("origin")
    reference=pd.read_parquet(RES/"poi_reversal_cost/signals.parquet").query("bank=='clock' and mode=='turn2' and radius==4").set_index("id")
    assert set(first.index)==set(reference.index)
    np.testing.assert_array_equal(first.signal,reference.loc[first.index,"signal"])
    np.testing.assert_allclose(first.ret,reference.loc[first.index,"returns"],equal_nan=True)
    cash=pd.read_parquet(RES/"poi_reversal_cost/contact_orders.parquet").query("mode=='turn2' and radius==4")
    for cap,col in [(4.,"pnl4"),(np.inf,"pnl_inf")]:
        want=cash[cash.cap==cap].set_index("id").loc[first.index,"pnl"]
        np.testing.assert_allclose(first[col],want,equal_nan=True)
    (OUT/"dataset_verification.json").write_text(json.dumps(dict(rows=len(f),first=len(first),calendar_days=f.day.nunique(),
        first_archive_match=["ids","signal","ret","pnl4","pnl_inf"],native_spread_in_fills=True,additional_fee=0,
        missing_print_dates=["2026-07-03"])),encoding="utf8")
    print("ready",f.groupby(["split",f.n==1]).size().to_dict(),flush=True)


if __name__=="__main__":
    run()
