"""Independent spot geometry, raw displayed cash, sealed portfolio, and quote-support checks."""
from collections import Counter
from decimal import Decimal, ROUND_HALF_EVEN
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .spot_depth_independent import DATES,ROOT,OUT,NS,save
from .verify import Checks,_entry,_sha,replay

MENU=list(itertools.product(range(2),range(2),range(2),range(2),range(3)))
EXIT=[(0,0,.5,.10),(.5,.35,.5,.10),(.75,.75,.85,.15)]
STATUS={"NO_ENTRY":0,"COMPLETE":1,"UNKNOWN":2,"MISSED":3}


def cents(price):
    canonical=Decimal(str(round(price,8)))
    return float(canonical.quantize(Decimal(".01"),rounding=ROUND_HALF_EVEN))


def formation(path,tilt):
    n=(len(path)-1)//2;past=path[:n];x=np.arange(n)
    groups=[np.arange(i*n//4,(i+1)*n//4) for i in range(4)]
    if tilt:
        slope=np.median([(np.median(past[g])-np.median(past[f]))/(g.mean()-f.mean())
                         for f,g in itertools.combinations(groups,2)])
        cap=1.5*np.ptp(past)/n;slope=np.clip(slope,-cap,cap)
    else:slope=0.
    lo,hi=np.quantile(past-slope*x,[.1,.9])
    return lo+2*n*slope,hi+2*n*slope


def get_book(day,q,raw_index):
    t,b,a,bs,az,seg=[day[k].to_numpy() for k in ["recv_ns","bid_raw","ask_raw","bid_size","ask_size","segment"]]
    b=b/100000.;a=a/100000.
    strict_path=OUT/(q+"_raw_coverage.npz")
    raw_n=len(day)
    if strict_path.exists():
        with np.load(strict_path) as f:raw_stale=f["strict_unavailable"]
        stale=np.isin(raw_index,raw_stale)
    else:stale=np.zeros(raw_n,bool)
    return t,b,a,bs,az,seg,stale


def contract(arm,prices,mid):
    _,_,opposite,confirm,exit_id=MENU[arm]
    lo,hi=prices;side=1 if mid<=(lo+hi)*.5 else -1
    if opposite:side=-side
    w=hi-lo;edge=lo if side==1 else hi
    act,dist,target,stop=EXIT[exit_id]
    order=SimpleNamespace(side=side,trigger=cents(edge+side*.15*w),confirmation=max(.01,cents(.12*w)) if confirm else 0.,
                          target=cents(edge+side*target*w),stop=cents(edge-side*stop*w),horizon_s=540,risk=max(.2,.25*w))
    plan=SimpleNamespace(min_age_s=0,activation_R=act if act else -1,trail_R=dist,breakeven_R=np.nan,grace_s=0,extra_adverse=0)
    return order,plan


def run():
    dp=ROOT/"spot_depth_policy_v1";sealed=json.loads((dp/"seal.json").read_text())
    if sealed["actions"]!=_sha(dp/"actions.parquet") or sealed["frozen"]!=_sha(dp/"frozen.json"):
        raise ValueError("No valid action seal")
    schedule=pd.read_parquet(dp/"actions.parquet")
    source=ROOT/"spot_depth_august_v2";proj=ROOT/"spot_depth_august_x_v1"
    if sealed["features"]!=_sha(proj/"complete.json"):raise ValueError("Invalid decision source")
    checker=Checks();examples=Counter();samples=[];strict_loss_records=[];ties=[];coverage=[]
    rng=np.random.default_rng(733)
    for date in DATES:
        raw=pd.read_parquet(source/(date+".parquet"))
        raw_idx=np.flatnonzero(~raw.recv_ns.duplicated(keep="last").to_numpy());day=raw.iloc[raw_idx]
        t,b,a,bs,az,seg,stale=get_book(day,date,raw_idx)
        groups=np.r_[0,np.flatnonzero((np.diff(seg)!=0)|(np.diff(t)>5*NS))+1,len(t)]
        strict=(seg>=0)&~stale
        cutoff=(np.diff(seg)!=0)|(np.diff(t)>5*NS)|(strict[1:]!=strict[:-1])
        strict_seg=np.cumsum(np.r_[True,cutoff]);strict_seg[~strict]=-1
        sgroups=np.r_[0,np.flatnonzero(cutoff)+1,len(t)]
        begin=np.r_[0,raw_idx[:-1]+1];n=raw_idx-begin+1;packed=n>1
        p=raw[["bid_raw","ask_raw","bid_size","ask_size"]].to_numpy()
        ties.append(dict(date=date,groups=int(packed.sum()),extra_packets=int((n-1).sum()),
            groups_changed_visible_price=int(np.any(p[raw_idx,:2]!=p[begin,:2],axis=1).sum()),
            groups_changed_price_or_amount=int(np.any(p[raw_idx]!=p[begin],axis=1).sum())))
        opening=pd.Timestamp(date,tz="UTC").value+900*NS;closing=opening+72000*NS
        length=np.maximum(0,np.minimum(t[1:],closing)-np.maximum(t[:-1],opening))
        long_break=np.diff(t)>5*NS
        contiguous=(seg[:-1]>=0)&(seg[1:]==seg[:-1])&~long_break
        coverage.append(dict(date=date,window_seconds=72000,
               gaps=int(np.sum(length[long_break]>0)),gap_seconds=length[long_break].sum()/NS,
               largest_gap_seconds=length[long_break].max()/NS,continuous_seconds=length[contiguous].sum()/NS,
               extra_seconds_requiring_turnover=length[contiguous & ~(strict[1:]&strict[:-1])].sum()/NS))
        with np.load(proj/(date+".npz")) as f:
            origins,edges,xx,book=f["stamps"],f["edges"],f["x"],f["book"]
        sr=schedule[schedule.date.eq(date)].reset_index(drop=True)
        checker("sealed_calendar",sr.stamp.to_numpy()==origins)
        strict_bad=np.zeros((len(origins),2),bool)
        for i,origin in enumerate(origins):
            idx=t.searchsorted(origin+np.arange(-720,1,dtype=np.int64)*NS,"right")-1
            g=np.maximum(0,idx);grid=origin+np.arange(-720,1,dtype=np.int64)*NS
            ok=(idx>=0)&(seg[g]>=0)&(grid-t[g]<=5*NS)&(seg[g]==seg[g[-1]])
            data=(b[g]+a[g])*.5
            for k,n in enumerate((360,720)):
                path=data[-n-1:];allow=ok[-n-1:].all()
                strict_bad[i,k]=not ((strict_seg[g[-n-1:]]==strict_seg[g[-1]]).all() and strict_seg[g[-1]]>=0)
                for tilt in (0,1):
                    can=False
                    if allow:
                        lo,hi=formation(path,tilt);can=hi-lo>=.50-1e-8
                    checker("historical_horizon_and_availability",can==np.isfinite(xx[i,k,tilt,0]),[date,i,k,tilt])
                    if can:checker("unrounded_walls_from_past_only",np.isclose([lo,hi],edges[i,k,tilt],rtol=0,atol=2e-8))
            h=g[-60:];sb=a[h]-b[h];im=(bs[h]-az[h])/np.maximum(1,bs[h]+az[h]);m=(a[h]+b[h])*.5
            vals=[sb[-1],sb.mean(),np.quantile(sb,.9),np.log1p(bs[h[-1]]),np.log1p(az[h[-1]]),im[-1],im.mean(),
                  (h[-1]-h[0])/60,np.mean(np.sign(np.diff(m))*np.sign(im[:-1]))]
            if ok[-60:].all():checker("causal_depth_features",np.isclose(book[i],vals,atol=1e-5,rtol=1e-6))
            else:checker("causal_depth_unavailable",np.isnan(book[i]).all())
        for mode in ("base","slow","spread_only"):
            folder=ROOT/("spot_depth_august_y_"+mode)
            protocol=json.loads((folder/"protocol.json").read_text())
            fee=protocol["fee"];lat=protocol["latency_ms"]*10**6
            with np.load(folder/(date+".npz")) as f:y=f["y"]
            ii,jj=np.where(y[:,:,0]==1);settled=y[ii,jj];now=origins[ii]
            iq=t.searchsorted(now+np.rint(settled[:,4]).astype(np.int64),"right")-1
            oq=t.searchsorted(now+np.rint(settled[:,5]).astype(np.int64),"right")-1
            direction=settled[:,8];paid=np.where(direction>0,a[iq],b[iq]);liquid=np.where(direction>0,b[oq],a[oq])
            checker("every_settled_entry_exit_cash",np.isclose(direction*(liquid-paid)-fee,settled[:,1],rtol=0,atol=1e-8))
            checker("every_settled_quote_support",((seg[iq]==seg[oq])&(seg[iq]>=0)&(settled[:,5]>=settled[:,4])&
                (settled[:,4]<=120*NS)&(settled[:,5]-settled[:,4]<=540*NS)))
            # Stratification tests uncommon stop/entry results as well as every mechanical hard/fast pair.
            chosen={(i,j) for i in range(len(origins)) for j in (3,4)}
            for j in range(len(MENU)):
                for stat in np.unique(y[:,j,0]):
                    ids=np.flatnonzero(y[:,j,0]==stat)
                    ix=rng.choice(ids,min(len(ids),3),replace=False)
                    chosen.update((int(i),j) for i in ix)
            score=ROOT/"spot_depth_policy_v1"/f"score_{protocol['latency_ms']}ms_{fee:.2f}"
            ledger=pd.read_parquet(score/"ledger.parquet");ledger=ledger[ledger.date.eq(date)]
            for role in sr.columns.drop(["stamp","date"]):
                ledger_r=ledger[ledger.role.eq(role)].reset_index(drop=True)
                arms=sr[role].to_numpy()
                checker("sealed_role_and_slots",ledger_r.action.to_numpy()==arms)
                userows=np.flatnonzero(arms>=0)
                checker("actual_selected_cash",np.isclose(ledger_r.net.to_numpy()[userows],y[userows,arms[userows],1],equal_nan=True))
                checker("actual_selected_status",ledger_r.status.to_numpy()[userows]==y[userows,arms[userows],0])
                checker("wait_is_flat",ledger_r.loc[arms<0,"net"].eq(0).all())
                if mode=="base":
                    for i in userows:
                        result=y[i,arms[i]];scale=MENU[arms[i]][0];origin=origins[i]
                        end=origin+(int(result[5]) if result[0]==1 else 120*NS)
                        first=t.searchsorted(origin,"right")-1;last=t.searchsorted(end,"right")
                        if strict_bad[i,scale] or stale[first:last].any():
                            if strict_bad[i,scale]:
                                strict_status,strict_cash=4,0.
                            else:
                                ref=sgroups[sgroups.searchsorted(first,"right")]
                                order,plan=contract(arms[i],edges[i,scale,MENU[arms[i]][1]],(b[first]+a[first])*.5)
                                stricter=replay((t[first:ref],b[first:ref],a[first:ref]),int(origin),order,plan,
                                                tick=.01,fee=fee,latency_ns=lat)
                                strict_status=STATUS[stricter["status"]]
                                strict_cash=stricter.get("net",None if strict_status==2 else 0.)
                            vv=result[1] if np.isfinite(result[1]) else None
                            strict_loss_records.append(dict(date=date,role=role,origin=int(origin),action=int(arms[i]),
                                affected_prefix=bool(strict_bad[i,scale]),affected_forward=bool(stale[first:last].any()),
                                status=int(result[0]),old_known_net=vv,strict_status=strict_status,strict_cash=strict_cash))
            for i,j in sorted(chosen):
                row=y[i,j]
                scale,tilt,near,mode_in,exit_id=MENU[j];origin=int(origins[i]);lo,hi=edges[i,scale,tilt]
                if not np.isfinite(lo):
                    checker("unavailable_action_status",row[0]==4 and row[1]==0.)
                    continue
                q=t.searchsorted(origin,"right")-1;end=groups[groups.searchsorted(q,"right")]
                order,plan=contract(j,(lo,hi),(b[q]+a[q])*.5);side=order.side
                outcome=replay((t[q:end],b[q:end],a[q:end]),origin,order,plan,tick=.01,fee=fee,latency_ns=lat)
                stat=STATUS[outcome["status"]]
                checker("independent_time_and_gap_status",stat==row[0],[date,i,j,mode,stat,row[0]])
                examples[f"{mode}/{outcome.get('reason',outcome['status'])}"]+=1
                if "entry_offset_ns" in outcome:
                    checker("actual_entry_clock",row[4]==outcome["entry_offset_ns"])
                if stat==1:
                    checker("actual_net_excursions",np.isclose(row[1:4],[outcome["net"],outcome["mae"],outcome["giveback"]],rtol=0,atol=1e-8),
                            [date,i,j,mode])
                    checker("liquidation_horizon_and_ratchet",np.isclose(row[5:8],[outcome["exit_offset_ns"],outcome["hold_s"],outcome["stop_updates"]],rtol=0,atol=1e-9),
                            [date,i,j,mode])
                    checker("paid_spread_and_side",np.isclose(row[9]-row[10]-row[11]-fee,row[1],rtol=0,atol=1e-8) and side==row[8])
                    if outcome["reason"]=="TRAILING_STOP" and len(samples)<6:
                        samples.append(dict(date=date,stamp=origin,arm=j,mode=mode,**outcome))
                elif stat==2:checker("gap_net_remains_unpriced",np.isnan(row[1]))
                else:checker("expired_orders_remain_flat",row[1]==0)
            print("spot outcomes",date,mode,len(chosen),flush=True)
    save("executions.json",dict(status=checker.record(),reasons=dict(examples),sample_fast_exits=samples,tied_groups=ties,
              measured_coverage=coverage,
              stale_policy_support=sorted(strict_loss_records,key=lambda r:(r["date"],r["role"],r["origin"])),source=_sha(Path(__file__)),
              sealed=_sha(dp/"seal.json"),native_support_files=len(list(OUT.glob("*_raw_coverage.npz")))))
    if checker.failed:raise ValueError(checker.record())


if __name__=="__main__":
    run()
