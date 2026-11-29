"""Market features as of a publication. The previous main session is contract-specific."""
import numpy as np
import pandas as pd

from .inputs import HISTORY, NS, OUT, PRINTS, STEP, book, folder, is_sep


def main_hours(day):
    return (pd.Timestamp(day+" 08:00",tz="Europe/London").value,
            pd.Timestamp(day+" 17:00",tz="America/New_York").value)


def market_arrays(day,q):
    t,b,a,valid,epoch=(q[c].to_numpy() for c in ["available_ns","bid_nano","ask_nano","valid","epoch"])
    good=valid & (b>0)&(a>b)&q.bid_size.to_numpy().astype(bool)&q.ask_size.to_numpy().astype(bool)
    if not ((b[good]%(2*STEP)==0)&(a[good]%(2*STEP)==0)).all():
        raise ValueError("Unexpected price grid")
    bid=np.where(good,b//STEP,0).astype("int32")
    ask=np.where(good,a//STEP,0).astype("int32")
    breaks=np.r_[True,(np.diff(t)>5*NS)|(epoch[1:]!=epoch[:-1])|~good[1:]|~good[:-1]]
    seg=np.where(good,breaks.cumsum(),-1).astype("int32")
    b2=a2=np.empty(0,dtype="int32")
    if is_sep(day):
        depth=pd.read_parquet(OUT/"depth"/(day+".parquet"),filters=[("t","<=",int(t[-1]))])
        ix=t.searchsorted(depth.t)
        np.testing.assert_array_equal(t[ix],depth.t.to_numpy())
        b2=np.zeros(len(t),dtype="int32")
        a2=np.zeros(len(t),dtype="int32")
        b2[ix]=depth.bid2
        a2[ix]=depth.ask2
    return t,bid,ask,b2,a2,seg


def nearest(levels,price,side):
    d=(levels-price)*side
    ahead=d[d>0]
    behind=-d[d<0]
    return (float(ahead.min()) if len(ahead) else np.nan,
            float(behind.min()) if len(behind) else np.nan)


class Context:
    def __init__(self,day,symbol,q,cutoff=None):
        self.day=day
        self.arrays=market_arrays(day,q)
        self.t,self.b,self.a,_,_,self.seg=self.arrays
        self.bs=q.bid_size.to_numpy()
        self.az=q.ask_size.to_numpy()
        self.mid=(self.b+self.a)//2  # BBO multiples of two half-ticks
        self.spread=self.a-self.b
        self.start=self.t[np.maximum.accumulate(np.where(np.r_[True,np.diff(self.seg)!=0],
                                                          np.arange(len(self.t)),0))]
        p=folder(day)
        filters=[("t","<=",cutoff)] if cutoff is not None else None
        s=pd.read_parquet(p/"seconds.parquet",columns=["t","bid","ask","vw300","vw1800","vwlon"],filters=filters)
        self.grid=s.t.to_numpy()
        self.vw=s[["vw300","vw1800","vwlon"]].to_numpy()
        self.open,self.bell=main_hours(day)
        m=(s.bid.to_numpy()+s.ask.to_numpy())/2
        during=(self.grid>=self.open)&(self.grid<=self.bell)&np.isfinite(m)
        self.dhigh=np.maximum.accumulate(np.where(during,m,-np.inf))
        self.dlow=np.minimum.accumulate(np.where(during,m,np.inf))
        self.support=during.cumsum()
        self.zt,self.zp=self.read_zones(p,filters)
        bricks=pd.read_parquet(p/"bricks.parquet",columns=["t","sc","di"],filters=filters)
        self.bricks={scale:(g.t.to_numpy(),g.di.to_numpy()) for scale,g in bricks.groupby("sc")}
        tr=pd.read_parquet(p/"trades.parquet" if is_sep(day) else PRINTS/(day+".parquet"),
                           columns=["ts_recv","price","size"],
                           filters=[("ts_recv","<=",cutoff)] if cutoff is not None else None)
        self.tt=tr.ts_recv.to_numpy()
        self.qty=tr["size"].to_numpy()
        self.tp=np.rint(tr.price.to_numpy()*20).astype("int32")
        prev=str(np.busday_offset(day,-1))
        self.prev=np.full(3,np.nan)
        self.pz=np.empty(0)
        self.p_coverage=0.
        same=(symbol=="GCZ6" if is_sep(prev) else HISTORY.get(prev,{}).get("symbol")==symbol)
        if same and (folder(prev)/"seconds.parquet").exists():
            left,right=main_hours(prev)
            old=pd.read_parquet(folder(prev)/"seconds.parquet",columns=["t","bid","ask","vwlon"],
                                filters=[("t",">=",left),("t","<=",right)])
            prices=(old.bid+old.ask)/2
            self.p_coverage=float(prices.count()/((right-left)//NS+1))
            if self.p_coverage>=.9:
                self.prev=np.array([prices.max(),prices.min(),old.vwlon.iat[-1]])
                times,levels=self.read_zones(folder(prev))
                self.pz=np.unique(levels[(times>=left)&(times<=right)])

    @staticmethod
    def read_zones(p,filters=None):
        z=pd.read_parquet(p/"zones.parquet",columns=["t","center"],
                          filters=[("sc",">=",100),("origin","==",0)]+(filters or [])).sort_values("t")
        return z.t.to_numpy(),z.center.to_numpy()

    def snapshot(self,now,side):
        i=self.t.searchsorted(now,"right")-1
        assert i>=0 and self.seg[i]>=0 and self.t[i]<=now
        price=self.mid[i]/20
        j=self.grid.searchsorted(now,"right")-1
        valid_grid=j>=0 and self.grid[j]>=self.start[i]
        v=self.vw[j] if valid_grid else np.full(3,np.nan)
        daily=self.open<=now<=self.bell and j>=0 and self.support[j]>0
        hi=max(price,self.dhigh[j]) if daily else np.nan
        lo=min(price,self.dlow[j]) if daily else np.nan
        ph,pl,pv=self.prev
        lower=np.searchsorted(self.zt,max(self.start[i],now-7200*NS),"left")
        upper=self.zt.searchsorted(now,"right")
        local=self.zp[lower:upper]
        ahead,behind=nearest(local,price,side)
        old_ahead,old_behind=nearest(self.pz,price,side)
        out=dict(hour=(now-self.grid[0])/NS/3600,spread=self.spread[i]/20,
                 vw5=side*(price-v[0]),vw30=side*(price-v[1]),vwap_day=side*(price-v[2]),
                 day_range=hi-lo,day_pos=side*(price-(hi+lo)/2)/max(.1,hi-lo),
                 prev_edge=side*(price-(ph if side==1 else pl)),prev_vwap=side*(price-pv),
                 prev_range=ph-pl,prev_coverage=self.p_coverage,
                 poi_ahead=ahead,poi_behind=behind,prev_ahead=old_ahead,prev_behind=old_behind,
                 poi_near=np.sum(np.abs(local-price)<=.5))
        l=self.t.searchsorted(now-60*NS,"right")-1
        h=self.t.searchsorted(now-5*NS,"right")-1
        m=self.t.searchsorted(now-180*NS,"right")-1
        out.update(trend180=side*(price-self.mid[m]/20) if m>=0 and self.seg[m]==self.seg[i] else np.nan,
                   trend60=np.nan,range60=np.nan,rate5=np.nan,burst=np.nan,wide=np.nan,
                   wiggle_eff=np.nan,local_qty=np.nan,dwell=np.nan,book_imb=np.nan,print_rate=np.nan)
        if l>=0 and self.seg[l]==self.seg[i]:
            path=self.mid[l:i+1]
            out["trend60"]=side*(self.mid[i]-self.mid[l])/20
            out["range60"]=(path.max()-path.min())/20
            little=self.mid[h:i+1]
            sp=self.spread[h:i+1]
            in_band=np.abs(little-self.mid[i])<=10
            dt=np.diff(np.r_[now-5*NS,self.t[h+1:i+1],now])
            seconds=dt[in_band].sum()/NS
            out["dwell"]=seconds
            if seconds>=.1:
                moves=np.sum((np.diff(sp)!=0)&in_band[:-1])
                rate=moves/seconds
                base=np.count_nonzero(np.diff(self.spread[l:h+1]))/55
                out["rate5"]=np.log1p(rate)
                out["burst"]=np.log((rate+1)/(base+1))
                out["wide"]=dt[in_band & (sp>=8)].sum()/(seconds*NS)
                u,w=self.tt.searchsorted([now-5*NS,now],"right")
                local_tr=np.abs(self.tp[u:w]-self.mid[i])<=10
                out["local_qty"]=np.log1p(self.qty[u:w][local_tr].sum()/seconds)
                out["print_rate"]=np.log1p(local_tr.sum()/seconds)
            travel=np.abs(np.diff(little)).sum()
            out["wiggle_eff"]=side*(little[-1]-little[0])/max(travel,1)
            out["book_imb"]=side*(self.bs[i]-self.az[i])/max(1,self.bs[i]+self.az[i])
        for scale in (100,500):
            bt,di=self.bricks.get(scale,(np.empty(0,dtype="int64"),np.empty(0)))
            k=bt.searchsorted(now,"right")-1
            seen=k>=0 and bt[k]>=self.start[i]
            out[f"re{scale}_side"]=side*di[k] if seen else np.nan
            out[f"re{scale}_age"]=np.log1p((now-bt[k])/NS) if seen else np.nan
        return out
