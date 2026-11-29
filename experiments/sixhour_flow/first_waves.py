"""Published wave geometry and matched risk alternatives at the first native session-edge contact."""
import json
import numpy as np
import pandas as pd
from experiments.brick_risk_player.build import tape
from experiments.adaptive_poi_route.build import catalog
from experiments.landmark_level_routes.paths import index_at
from experiments.session_poi_profile.build import PHASES,boundaries
from .features import OUT,NS,FORWARD,market_folder
from .organizer import DEST
from .edge_first import FIRST,day as first_day
from .session_edges import outcome
from .poc import execute

WAVES=OUT/"first_waves"
SCALES=(50,100)
KEYS=("n_toward","n_away","reach_change","retreat_change","push_change","last_gap","last_retreat","last_push","last_age","partial","duration_change")


def wave(br,now,sc,group,toward,center):
    t,px,di,seg=br
    l,e=np.searchsorted(t,[now-1800*NS,now],side="left");l=max(0,l)
    bad=np.flatnonzero(seg[l:e]!=group)
    if len(bad):l+=int(bad[-1])+1
    t=t[l:e];px=px[l:e];di=di[l:e]
    f=dict.fromkeys(KEYS,np.nan);f["n_toward"]=f["n_away"]=0.
    if len(t)<3:return f
    # A turn is only known at the subsequent opposite closed group. Last live leg stays out.
    piv=np.flatnonzero(di[1:]!=di[:-1]);prices=px[piv];dirs=di[piv];confirmed=t[piv+1]
    if not len(piv):return f
    f["last_age"]=(now-confirmed[-1])/NS;f["partial"]=toward*(px[-1]-prices[-1])/sc
    if len(piv)<2:return f
    length=np.abs(np.diff(prices))/sc;duration=np.diff(t[piv])/NS
    p=prices[1:];d=dirs[1:]
    # Retain old turns approaching on the current face. Crossing the historical level is a distinct state.
    inn=np.flatnonzero((d==toward)&(toward*(center-p)>=-.75-1e-8));away=np.flatnonzero(d==-toward)
    f["n_toward"]=len(inn);f["n_away"]=len(away)
    if len(inn):f["last_gap"]=abs(center-p[inn[-1]])/sc;f["last_push"]=length[inn[-1]]
    if len(away):f["last_retreat"]=length[away[-1]]
    if len(inn)>=2:
        a,b=inn[-2:];f["reach_change"]=(abs(center-p[a])-abs(center-p[b]))/sc
        f["push_change"]=length[b]-length[a]
    if len(away)>=2:
        a,b=away[-2:];f["retreat_change"]=length[b]-length[a]
        f["duration_change"]=np.log1p(duration[b])-np.log1p(duration[a])
    return f


def prepare(path,registry,directory=WAVES,source=FIRST,exact=False):
    dest=directory/path.name
    if dest.exists():return
    data=tape(path.stem);raw,t,b,a,seg=data;mid=(a+b)/20.
    first_day(path,int(registry[path.stem]["selection_available_ns"]),data=data,directory=source,exact=exact)
    offers=pd.read_parquet(source/path.name);rows=[]
    if not len(offers):pd.DataFrame().to_parquet(dest);return
    sd=market_folder(path.stem);bars=pd.read_parquet(sd/"bricks.parquet",columns=["t","sc","px","di","seg"])
    seconds=pd.read_parquet(sd/"seconds.parquet",columns=["t","bid","ask","seg"])
    bt={sc:tuple(bars.loc[bars.sc==sc,k].to_numpy() for k in ("t","px","di","seg")) for sc in SCALES}
    st=seconds.t.to_numpy();sm=(seconds.bid+seconds.ask).to_numpy()/2;sg=seconds.seg.to_numpy()
    clock=boundaries(path.stem)
    for r in offers[offers.tradable==1].itertuples():
        now=int(r.signal);end=int(r.deadline);c=r.center;i=index_at(raw,t,seg,now);phase=PHASES.index(r.phase)
        assert i>=0 and end>now
        l=np.searchsorted(t,now-1800*NS,"left");k=np.searchsorted(t,now,"left")
        prior=np.flatnonzero((np.abs(mid[l:k]-c)>.75+1e-8)&(seg[l:k]==seg[i]))
        toward=(1 if mid[l+prior[-1]]<c else -1) if len(prior) else 0
        at=st.searchsorted(now,"right")-1;before=np.searchsorted(st,(now//(60*NS))*(60*NS),"left")
        ranges=[np.ptp(sm[before-60*(j+1):before-60*j]) for j in range(5)]
        unit=max(1.,np.median(ranges));current=mid[i];group=sg[at]
        phase_start=max(0,np.searchsorted(t,clock[phase],"right")-1)
        z=mid[phase_start:i+1]-c
        skips=np.sum(((z[1:]>.75)&(z[:-1]<-.75))|((z[1:]<-.75)&(z[:-1]>.75)))
        x=dict(uid=f"{r.date}/{r.phase}/{r.kind}/{r.outward}",date=r.date,phase=r.phase,kind=r.kind,outward=r.outward,
               center=c,mid=current,unit=unit,decision_ns=now,deadline=end,maturity=now+1801*NS,
               toward=toward,from_inside=int(toward==r.outward),initial=r.initial,skipped_before=int(skips),
               phase_age=(now-clock[phase])/NS,phase_remaining=(clock[phase+1]-now)/NS,
               offset=toward*(current-c),spread=(a[i]-b[i])/10.,renko_in_visit=r.renko_in_visit)
        if exact:x.update(sampled_center=r.sampled_center,previous_coverage=r.previous_coverage,exact_dwell_s=r.exact_dwell_s)
        if toward:
            for sc in SCALES:
                x.update({f"r{sc}_{name}":v for name,v in wave(bt[sc],now,sc/100.,group,toward,c).items()})
            for tag,center,direction in (("real",c,toward),("mirror",2*current-c,-toward),("equal",current,toward)):
                result=outcome(*data,now,end,center,direction);x[tag+"_class"]=result[0]
                if tag=="real":assert np.isclose(result[0],r.first*toward*r.outward,equal_nan=True)
                for arm,side in (("pass",direction),("reflect",-direction)):
                    cash,closed,reason=execute(*data,now,side,end,center,2.,2.,False,NS//10)
                    x[f"{tag}_{arm}"]=cash;x[f"{tag}_{arm}_end"]=closed;x[f"{tag}_{arm}_why"]=reason
                    if tag=="real":
                        saved=r.push if side==r.outward else r.fade
                        assert np.isclose(cash,saved,equal_nan=True)
        rows.append(x)
    pd.DataFrame(rows).to_parquet(dest,index=False,compression="zstd")


def run():
    WAVES.mkdir(exist_ok=True);FIRST.mkdir(exist_ok=True)
    src=catalog();src.update({r["date"]:r for r in json.loads((FORWARD/"inputs"/"contract_census.json").read_text())})
    for i,p in enumerate(sorted(DEST.glob("*.parquet"))):
        prepare(p,src)
        if (i+1)%40==0:print(i+1,p.stem,flush=True)


if __name__=="__main__":run()
