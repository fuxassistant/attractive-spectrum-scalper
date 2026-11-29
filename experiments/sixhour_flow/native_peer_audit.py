"""Independent vectorized reference for quarter-hour profile fills and daily liquidation."""
from collections import defaultdict
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from experiments.small_take_player.inputs import book
from .features import NS,OUT,RETURN_DATA,PARENT,trades_source

AUD=OUT/"native_audit"
LAB=OUT.parent/"sixhour_lab"
LAT=NS//10
Q=900*NS


class Market:
    def __init__(self,q):
        self.raw=q.available_ns.to_numpy()
        b=q.bid_nano.to_numpy();a=q.ask_nano.to_numpy();epoch=q.epoch.to_numpy()
        ok=q.valid.to_numpy()&(b>0)&(a>b)&(q.bid_size.to_numpy()>0)&(q.ask_size.to_numpy()>0)
        cut=np.r_[True,(np.diff(self.raw)>15*NS)|(epoch[1:]!=epoch[:-1])|(ok[1:]!=ok[:-1])]
        seg=np.where(ok,cut.cumsum(),-1)
        keep=cut|np.r_[True,(b[1:]!=b[:-1])|(a[1:]!=a[:-1])]
        self.t=self.raw[keep];self.bid=b[keep]/NS;self.ask=a[keep]/NS;self.seg=seg[keep]
        self.mid=(b[keep]+a[keep])/(2*NS)

    def at(self,stamp):
        j=self.raw.searchsorted(stamp,"right")-1
        k=self.t.searchsorted(stamp,"right")-1
        if min(j,k)<0 or stamp>self.raw[-1] or stamp-self.raw[j]>15*NS or self.seg[k]<0:return -1
        return k

    def profile(self,signal,side,center,deadline,cap,literal):
        origin=self.at(signal);entry=self.at(signal+LAT)
        if min(origin,entry)<0 or self.seg[origin]!=self.seg[entry]:return np.nan,-1,"ENTRY_GAP",np.nan,np.nan
        paid=(self.ask if side>0 else self.bid)[entry]
        dist=abs(center-self.mid[origin])-.5
        goal=(self.mid[origin] if literal else paid)+side*dist
        right=self.t.searchsorted(deadline,"left")
        liquid=self.bid if side>0 else self.ask
        z=side*(liquid[entry:right]-paid)
        wins=side*(liquid[entry:right]-goal)>=-1e-8
        loss=z<=-cap+1e-8
        invalid=self.seg[entry:right]!=self.seg[entry]
        seen=np.flatnonzero(wins|loss|invalid)
        fire=deadline;status="TIME"
        if len(seen):
            i=int(seen[0])
            if invalid[i]:return np.nan,-1,"GAP",paid,goal
            fire=max(signal+LAT,int(self.t[entry+i]))
            status="STOP" if loss[i] else "TAKE"
        out=self.at(fire+LAT)
        if out<0 or self.seg[out]!=self.seg[entry]: return np.nan,-1,"GAP",paid,goal
        return float(side*(liquid[out]-paid)),fire+LAT,status,paid,goal

    def daily(self,offers,budget,peak_stop,cap):
        net=high=draw=lo=overshoot=0.;busy=-1;n=0;halt=False;trades=[]
        for r in offers.itertuples():
            if halt or r.signal<busy:continue
            i=self.at(r.signal);arr=r.signal+LAT;j=self.at(arr)
            n+=1
            if min(i,j)<0 or self.seg[i]!=self.seg[j]:
                net=np.nan;break
            side=r.side
            paid=(self.ask if side>0 else self.bid)[j]
            liq=self.bid if side>0 else self.ask
            end=self.t.searchsorted(r.deadline_ns,"left")
            k=np.arange(j,end)
            live=net+side*(liq[k]-paid)
            peaks=np.maximum.accumulate(np.r_[high,live])[1:]
            ref=peaks if peak_stop else 0.
            stop_day=ref-live>=budget-1e-8
            stop_leg=live-net<=-cap+1e-8
            contact=np.flatnonzero(np.abs(self.mid[i:end]-r.center)<=.5+1e-8)
            # Ignore a coincident price in a later disconnected segment.
            change=np.flatnonzero(self.seg[i:end]!=self.seg[i])
            first_gap=self.t[i+change[0]] if len(change) else np.iinfo("int64").max
            options=[(r.deadline_ns,3,"TIME")]
            if len(contact):options.append((max(arr,self.t[i+contact[0]]),2,"CONTACT"))
            if np.any(stop_day):options.append((max(arr,self.t[k[np.flatnonzero(stop_day)[0]]]),0,"BUDGET"))
            if np.any(stop_leg):options.append((max(arr,self.t[k[np.flatnonzero(stop_leg)[0]]]),1,"LEG"))
            fire,_,why=min(options)
            busy=fire+LAT
            out=self.at(busy)
            known=first_gap>fire and out>=j and self.seg[j]==self.seg[out]
            if not known:
                flip=np.flatnonzero(self.seg[j:]!=self.seg[j])
                last=j+flip[0]-1 if len(flip) else len(self.seg)-1
                out=min(last,self.t.searchsorted(min(busy,self.raw[-1]),"right")-1)
            # The prevailing quote at arrival belongs to the open position, including
            # the case where a midpoint contact appeared in transit.
            path=net+side*(liq[j:out+1]-paid)
            running_high=np.maximum.accumulate(np.r_[high,path])[1:]
            high=running_high[-1];draw=max(draw,float(np.max(running_high-path)))
            lo=min(lo,float(np.min(path)))
            limit=(running_high if peak_stop else 0.)-path
            halt=bool(np.any(limit>=budget-1e-8))
            if not known:
                net=np.nan
                break
            net=path[-1]
            if halt:overshoot=max(0.,(high if peak_stop else 0.)-net-budget)
            trades.append((r.id,side,paid,liq[out],busy,float(side*(liq[out]-paid)),why))
        return dict(net=net,orders=n,high=high,draw=draw,lowest=lo,halt=halt,overshoot=overshoot),trades


def profile_at(m,tr,begin,end):
    i=m.t.searchsorted(begin,"right")-1;j=m.t.searchsorted(end,"left")
    mid=m.mid[i:j]
    stamps=m.t[i:j].copy();stamps[0]=begin
    duration=np.diff(np.r_[stamps,end])
    pr=tr[(tr.ts_recv>=begin)&(tr.ts_recv<end)]
    # Integer-bin reductions retain actual executed volume and exact time spent.
    centers=np.floor(mid*2+.5).astype("int64")
    prices=np.floor(pr.price.to_numpy()*2+.5).astype("int64")
    off=min(centers.min(),prices.min());width=max(centers.max(),prices.max())-off+1
    tc=np.bincount(centers-off,weights=duration,minlength=width)
    vc=np.bincount(prices-off,weights=pr["size"].to_numpy(),minlength=width)
    tc=tc/tc.sum();vc=vc/vc.sum()
    return dict(dwell=(off+tc.argmax())/2,volume=(off+vc.argmax())/2,close=mid[-1],
                overlap=np.minimum(tc,vc).sum(),width=np.ptp(mid),dwell_frac=tc.max(),vol_frac=vc.max())


def snapshot_markets():
    p=pd.read_parquet(LAB/"profile_routes.parquet")
    p["week"]=pd.to_datetime(p.day).dt.to_period("W").astype(str)
    eligible=p[p.day>="2026-04-01"].groupby("week").day.nunique()
    choices=sorted(eligible[eligible>=4].index)
    weeks=sorted(np.random.default_rng(781221).choice(choices,4,replace=False))
    return p[p.week.isin(weeks)],weeks


def independent_offers():
    old=pd.read_parquet(RETURN_DATA/"signals.parquet").query("bank=='clock' and radius==4 and mode=='turn2'")
    score=pd.read_parquet(RETURN_DATA/"predictions.parquet").query("model=='geometry'")
    threshold=np.quantile(score.loc[score.split=="train","prob"],.25)
    offer=old[["id","day","signal","side"]].merge(score[["id","prob"]],on="id",validate="one_to_one")
    poi=pd.read_parquet(PARENT/"events.parquet",columns=["event_id","center","deadline_ns"])
    return offer[offer.prob>=threshold].merge(poi,left_on="id",right_on="event_id",validate="one_to_one").sort_values(["signal","id"])


def run():
    AUD.mkdir(exist_ok=True)
    profiles,weeks=snapshot_markets()
    offers=independent_offers()
    original=pd.read_parquet(RETURN_DATA/"contact_orders.parquet").query("radius==4")
    archive={(r.id,float(r.cap)):(r.pnl,r.end) for r in original.itertuples()}
    budget_file=LAB/"budget_daily.csv"
    budget_hash=sha256(budget_file.read_bytes()).hexdigest()
    daily=pd.read_csv(budget_file)
    ref=daily[daily.policy=="clock"].set_index("day").sort_index()
    shadow=ref.draw.where(ref.net.notna()).shift()
    rolling={"median":shadow.rolling(20,min_periods=15).quantile(.5),
             "q75":shadow.rolling(20,min_periods=15).quantile(.75)}
    results=[];accounts=[];legacy=[];inputs=[]
    for day,g in profiles.groupby("day"):
        m=Market(book(day));tr=pd.read_parquet(trades_source(day),columns=["ts_recv","price","size"])
        cache={}
        for r in g.itertuples():
            for e in (r.signal,r.signal-Q,r.signal-2*Q):
                if e not in cache:cache[e]=profile_at(m,tr,e-Q,e)
            recent,prev,older=(cache[r.signal-z*Q] for z in (0,1,2))
            base=prev["close"] if r.bank=="prior_close" else recent[r.bank]
            origin=m.at(r.signal)
            assert np.isclose(r.center,base) and np.isclose(abs(base-m.mid[origin]),r.room)
            assert np.isclose(recent["overlap"],r.overlap) and np.isclose(recent["dwell_frac"],r.dwell_frac)
            assert np.isclose(recent["vol_frac"],r.vol_frac) and np.isclose(recent["width"],r.range15)
            q=tr[(tr.ts_recv>=r.signal-180*NS)&(tr.ts_recv<r.signal)]
            assert r.vol3==q["size"].sum()
            inputs.append(dict(id=r.id,bank=r.bank,day=day,signal=r.signal,
                               last_trade=int(q.ts_recv.max()),frozen_center=base))
            for arm,side in (("back",r.side),("away",-r.side)):
                for cap in (2,4):
                    name=arm+str(cap)
                    cash,end,status,paid,goal=m.profile(r.signal,side,r.center,r.deadline,cap,False)
                    lit,le,ls,_,lg=m.profile(r.signal,side,r.center,r.deadline,cap,True)
                    expected=getattr(r,name)
                    ok=(np.isclose(expected,cash,equal_nan=True) and end==getattr(r,name+"_end")
                        and status==getattr(r,name+"_status"))
                    results.append(dict(day=day,id=r.id,bank=r.bank,arm=name,match=ok,archive=expected,native=cash,
                                        original_end=getattr(r,name+"_end"),native_end=end,archive_status=getattr(r,name+"_status"),
                                        native_status=status,literal=lit,literal_end=le,literal_status=ls,
                                        signed_target_offset=side*(goal-lg)))
        subset=offers[offers.day==day]
        for item in daily[daily.day==day].itertuples():
            tag=item.policy
            cap=4. if tag=="per_trade4" else np.inf
            adaptive=tag not in ("clock","per_trade4")
            budget=float(rolling[tag.split("_")[0]].at[day]) if adaptive else np.inf
            if len(subset):
                assert np.isclose(item.budget,budget,equal_nan=True)
            if adaptive and not np.isfinite(budget):
                continue
            val,selected=m.daily(subset,budget,tag.endswith("_peak"),cap)
            for field,actual in val.items():
                want=getattr(item,field)
                if field=="halt":want=str(want).lower() in ("true","1","1.0")
                accounts.append(dict(day=day,policy=tag,field=field,archive=float(want),native=float(actual),
                                     match=np.isclose(actual,want,equal_nan=True)))
            if not adaptive:
                for uid,side,entry,exit_px,end,cash,why in selected:
                    ac,ae=archive[(uid,cap)]
                    legacy.append(dict(day=day,id=uid,cap=cap,side=side,entry=entry,exit=exit_px,
                                       pnl=cash,end=end,legacy=ac,legacy_end=ae,reason=why,
                                       match=np.isclose(cash,ac,equal_nan=True) and end==ae))
        print(day,len(g),len(subset),flush=True)
    for name,rows in (("profiles",results),("budget",accounts),("legacy",legacy),("inputs",inputs)):
        pd.DataFrame(rows).to_parquet(AUD/(name+".parquet"),index=False)
    manifest=dict(seed=781221,weeks=list(weeks),days=sorted(profiles.day.unique()),
                  inspected_budget_sha256=budget_hash,current_budget_sha256=sha256(budget_file.read_bytes()).hexdigest(),
                  profile_sha256=sha256((LAB/"profile_routes.parquet").read_bytes()).hexdigest())
    (AUD/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")


if __name__=="__main__":
    run()
