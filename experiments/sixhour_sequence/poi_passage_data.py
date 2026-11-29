"""Track both symmetric boundary visits on fixed, Renko and calendar horizons."""
import json
import numpy as np
import pandas as pd
import pyarrow as pa
from numba import njit

from experiments.brick_risk_player.build import tape
from experiments.brick_risk_player.paths import brick_clock
from experiments.small_take_player.inputs import folder
from experiments.poi_route_risk.prepare import build_clocks
from experiments.landmark_level_routes.paths import NS, LAT, index_at
from .dataset import OUT, RES, SNAP, DayView
from .july_sensitivity import apply_recovered
from .poi_quote_risk_data import stages


RADII = np.array([1.,3.,5.])


@njit
def first_sides(times, mid, seg, i, n, side, radii):
    hits = np.full((len(radii),2),-1,np.int64)
    left = 2*len(radii)
    for j in range(i+1,n):
        if seg[j]!=seg[i]:break
        dz = side*(mid[j]-mid[i])
        for k,radius in enumerate(radii):
            if hits[k,0]<0 and dz>=radius-1.e-8:
                hits[k,0]=times[j]
                left-=1
            if hits[k,1]<0 and dz<=-radius+1.e-8:
                hits[k,1]=times[j]
                left-=1
        if left==0:break
    return hits


def cutoffs(r,bricks):
    t,counts=bricks
    rest=r.deadline-r.signal
    out=[]
    for sec in [30,120,600]:
        enough=rest>=sec*NS
        last=min(r.deadline-1,r.signal+sec*NS)
        out.append((f"sec{sec}",int(last),enough,not enough))
    for count in [6,12]:
        end,seen=brick_clock(t,counts,r.signal,r.deadline-1,count)
        out.append((f"brick{count}",int(end),True,seen<count))
    out.append(("landmark",int(r.deadline-1),True,False))
    return out


def quote_legs(r,orig,raw,t,b,a,seg):
    before=int(orig.signal - round(orig.elapsed*NS)) if r.stage=="initial" else int(orig.signal)
    expected=orig.center-orig.side*(orig.peak if r.stage=="initial" else orig.remain+.5)
    i=index_at(raw,t,seg,before)
    j=index_at(raw,t,seg,r.signal)
    aligned=(i>=0 and j>=i and seg[i]==seg[j] and abs((b[i]+a[i])/20.-expected)<1.e-7)
    if r.stage=="initial" and aligned:
        aligned=abs((b[j]+a[j])/20.-(orig.center-orig.side*(orig.remain+.5)))<1.e-7
    changes={}
    if aligned:
        bid_shift=orig.side*(b[j]-b[i])/10.
        ask_shift=orig.side*(a[j]-a[i])/10.
        move=(bid_shift+ask_shift)/2.
        changes=dict(mid_move=move, bid_move=bid_shift, ask_move=ask_shift,
                     smallest_side=min(bid_shift,ask_shift), largest_side=max(bid_shift,ask_shift),
                     balance=min(bid_shift,ask_shift)/move if move>1.e-8 else np.nan,
                     spread_before=(a[i]-b[i])/10., spread_after=(a[j]-b[j])/10.)
    enter=index_at(raw,t,seg,r.signal+LAT)
    leave=index_at(raw,t,seg,r.signal+2*LAT)
    if j>=0 and enter>=j and leave>=enter and seg[j]==seg[enter] and seg[j]==seg[leave]:
        e=(a[enter]-b[enter])/10.
        l=(a[leave]-b[leave])/10.
        drift=orig.side*((a[leave]+b[leave])-(a[enter]+b[enter]))/20.
        common=(e+l)/2.
        changes.update(near_future_drift=drift, near_future_neutral=common,
                       near_future_toward=common-drift, near_future_away=common+drift)
    return dict(id=r.id,day=r.day,split=r.split,stage=r.stage,from_ns=before,signal=r.signal,
                aligned=bool(aligned),**changes)


def build_day(day,g,source):
    raw,t,b,a,seg=tape(day)
    if day=="2026-07-03":
        visits=pd.read_parquet(RES/"session_poi_profile/episodes.parquet",filters=[("day","==",day)])
        if "bank" in visits:visits=visits[visits.bank.eq("clock")]
        view=DayView(day,visits,(raw,t,b,a,seg))
        apply_recovered(view,day)
        fixes=[]
        for r in g[g.stage.eq("initial")].itertuples():
            at=index_at(raw,t,seg,r.signal)
            vals,_=view.encode(r.signal,float(source[r.id].center),r.side,(b[at]+a[at])/20.)
            fixes.append(dict(id=r.id,**dict(zip(SNAP,vals))))
        pd.DataFrame(fixes).to_parquet(OUT/"poi_passage_july_features.parquet",index=False)
    path=folder(day)/"bricks.parquet"
    if path.exists():
        printed=pd.read_parquet(path,columns=["t","sc","batch"],filters=[("sc","==",100)])
    else:
        rendered,_=build_clocks(t,b.astype("int64")*(NS//10),a.astype("int64")*(NS//10),seg)
        printed=rendered[rendered.sc.eq(100)]
    both=printed.groupby("t",sort=True).batch.sum()
    brick=(both.index.to_numpy(dtype=np.int64),both.cumsum().to_numpy(dtype=np.int64))
    keep=np.r_[np.diff(t)!=0,True]
    if not keep.all():t,b,a,seg=(v[keep] for v in (t,b,a,seg))
    mid=(b+a)/20.
    rows=[];legs=[]
    for r in g.itertuples():
        i=index_at(raw,t,seg,r.signal)
        assert i>=0
        legs.append(quote_legs(r,source[r.id],raw,t,b,a,seg))
        last=t.searchsorted(r.deadline,"left")
        times=first_sides(t,mid,seg,i,last,r.side,RADII)
        for clock,end,eligible,capped in cutoffs(r,brick):
            j=index_at(raw,t,seg,end)
            complete=eligible and j>=i and seg[j]==seg[i]
            for k,radius in enumerate(RADII):
                plus,minus=times[k]
                p=plus>=0 and plus<=end
                m=minus>=0 and minus<=end
                state=-2 if not eligible else -1
                if complete:
                    assert not (p and m and plus==minus)
                    if p and m:state=3 if plus<minus else 4
                    elif p:state=1
                    elif m:state=2
                    else:state=0
                rows.append(dict(id=r.id,stage=r.stage,day=r.day,split=r.split,signal=r.signal,side=r.side,
                    deadline=r.deadline,horizon=clock,radius=int(radius),end=end,calendar_capped=capped,state=state,
                    first_plus=int(plus) if complete and p else -1,
                    first_minus=int(minus) if complete and m else -1))
    return rows,legs


def run():
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    base=stages()
    frame=pd.read_parquet(OUT/"mirror_paths.parquet",columns=["id","signal","elapsed","side","center","peak","remain"])
    source={row.id:row for row in frame.itertuples(index=False)}
    rows=[];legs=[]
    for n,(day,g) in enumerate(base.groupby("day"),1):
        day_rows,day_legs=build_day(day,g,source)
        rows.extend(day_rows)
        legs.extend(day_legs)
        if n%40==0:print("passage native days",n,flush=True)
    f=pd.DataFrame(rows)
    assert len(f)==len(base)*6*3
    assert not f.duplicated(["id","stage","horizon","radius"]).any()
    f.to_parquet(OUT/"poi_passage_targets.parquet",index=False)
    pd.DataFrame(legs).to_parquet(OUT/"poi_quote_legs.parquet",index=False)
    (OUT/"poi_passage_inventory.json").write_text(json.dumps(dict(rows=len(f),origins=len(base),
        stages=f.stage.value_counts().to_dict(),clock_too_short=int(f.state.eq(-2).sum()),
        native_gap_rows=int(f.state.eq(-1).sum()),known=int(f.state.ge(0).sum())),indent=2),encoding="utf8")


if __name__=="__main__":
    run()
