"""Point-in-time price profiles and symmetric executable routes."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from experiments.adaptive_poi_route.build import catalog
from experiments.adaptive_poi_route.replay import evaluate_arm
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import NS,index_at
from experiments.small_take_player.inputs import PRINTS
from .weekly import OUT

Q=15*60*NS


def distributions(t,mid,pt,price,size,start,end):
    """Occupancy of quote midpoint and executed volume in half-dollar bins, [start,end)."""
    i=t.searchsorted(start,"right")-1
    j=t.searchsorted(end)
    u,v=np.searchsorted(pt,[start,end])
    if i<0 or i>=j or u==v:
        return None
    ages=np.diff(np.r_[np.maximum(t[i:j],start),end]).astype(float)
    tb=np.floor(mid[i:j]*2+.5).astype(int)
    vb=np.floor(price[u:v]*2+.5).astype(int)
    low=min(tb.min(),vb.min())
    count=max(tb.max(),vb.max())-low+1
    a=np.bincount(tb-low,weights=ages,minlength=count)
    b=np.bincount(vb-low,weights=size[u:v],minlength=count)
    total=b.sum()
    if total<=0: return None
    a/=a.sum()
    b/=total
    return dict(time_center=(low+a.argmax())/2,volume_center=(low+b.argmax())/2,
        time_fraction=a.max(),volume_fraction=b.max(),overlap=np.minimum(a,b).sum(),
        volume=total,end_price=mid[j-1],width=np.ptp(mid[i:j]))


def routes(data,stamp,side,center,deadline):
    raw,t,b,a,seg=data
    index=index_at(raw,t,seg,stamp)
    mid=(b[index]+a[index])/20.
    room=abs(center-mid)-.5
    out={}
    for arm,d in [("back",side),("away",-side)]:
        for stop in (2.,4.):
            name=arm+str(int(stop))
            y=evaluate_arm(data,stamp,d,deadline,take_distance=room,stop_distance=stop)
            out[name],out[name+"_end"],out[name+"_status"]=y["pnl"],y["exit_ns"],y["status"]
    return out


def scan(day,symbol,available,trades_path):
    data=tape(day)
    raw,t,b,a,seg=data
    mid=(b+a)/20.
    trades=pd.read_parquet(trades_path,columns=["ts_recv","price","size"])
    pt,price,size=(trades[c].to_numpy() for c in ["ts_recv","price","size"])
    assert (np.diff(pt)>=0).all() and (size>0).all()
    london=pd.Timestamp(day+" 08:00",tz="Europe/London").value
    ny=pd.Timestamp(day+" 08:20",tz="America/New_York").value
    closing=pd.Timestamp(day+" 16:00",tz="America/New_York").value
    cache={}
    rows=[]
    for stamp in range(london,closing,Q):
        i=index_at(raw,t,seg,stamp)
        k=index_at(raw,t,seg,stamp-3*Q)
        if stamp<available or min(i,k)<0 or seg[i]!=seg[k]: continue
        for end in (stamp-2*Q,stamp-Q,stamp):
            if end not in cache:
                cache[end]=distributions(t,mid,pt,price,size,end-Q,end)
        recent,prev,older=[cache[end] for end in (stamp,stamp-Q,stamp-2*Q)]
        if any(p is None for p in (recent,prev,older)): continue
        three=stamp-180*NS
        kk=index_at(raw,t,seg,three)
        obs=mid[np.searchsorted(t,np.arange(three,stamp+1,NS),"right")-1]
        steps=np.diff(obs)
        nonzero=steps[steps!=0]
        u,v=np.searchsorted(pt,[three,stamp])
        vol=size[u:v].sum()
        deadline=min(stamp+4*Q,closing)
        for source,key in (("volume","volume_center"),("dwell","time_center"),("prior_close","end_price")):
            base=prev[key] if source=="prior_close" else recent[key]
            room=abs(base-mid[i])
            if not 2.-1e-8<=room<=12.+1e-8: continue
            side=int(np.sign(base-mid[i]))
            p1=older[key] if source=="prior_close" else prev[key]
            p2=older[key]
            signed=lambda x:side*x
            row=dict(day=day,symbol=symbol,id=f"{day}_{stamp}_{source}",bank=source,signal=stamp,
                deadline=deadline,side=side,center=base,room=room,minutes_left=(deadline-stamp)/(60*NS),
                session="London" if stamp<ny else ("Overlap" if stamp<pd.Timestamp(day+" 16:00",tz="Europe/London").value else "NY"),
                hour_utc=(stamp//(3600*NS))%24,spread=(a[i]-b[i])/10.,spread_before=(a[kk]-b[kk])/10.,
                vol3=vol,vol_ratio=vol/max(1.,recent["volume"]/5),range3=np.ptp(obs),
                speed3=signed(obs[-1]-obs[0]),per_volume=signed(obs[-1]-obs[0])/max(1.,vol)*100,
                path_eff=signed(obs[-1]-obs[0])/max(.05,np.abs(steps).sum()),flips=np.sum(nonzero[1:]*nonzero[:-1]<0),
                range15=recent["width"],range_ratio=recent["width"]/max(.1,prev["width"]),
                overlap=recent["overlap"],overlap_change=recent["overlap"]-prev["overlap"],
                center_gap=signed(recent["volume_center"]-recent["time_center"]),migration=signed(base-p1),
                older_migration=signed(p1-p2),dwell_frac=recent["time_fraction"],vol_frac=recent["volume_fraction"],
                **routes(data,stamp,side,base,deadline))
            rows.append(row)
    return rows


def run():
    OUT.mkdir(exist_ok=True)
    sources=catalog()
    manifests={r["date"]:r for r in json.loads((PRINTS/"trades_manifest.json").read_text())["days"]}
    dates=sorted(set(sources)&set(manifests))
    pd.DataFrame({"day":sorted(sources),"available":[d in manifests for d in sorted(sources)]}).to_csv(OUT/"print_admission.csv",index=False)
    def one(day):
        s=sources[day]
        assert manifests[day]["symbol"]==s["symbol"]
        return scan(day,s["symbol"],int(s["selection_available_ns"]),PRINTS/(day+".parquet"))
    with ThreadPoolExecutor(2) as pool:
        rows=[row for block in pool.map(one,dates) for row in block]
    f=pd.DataFrame(rows)
    assert f.id.is_unique
    f.to_parquet(OUT/"profile_routes.parquet",index=False)


if __name__=="__main__":
    run()
