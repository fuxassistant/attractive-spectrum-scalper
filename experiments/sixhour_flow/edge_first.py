"""Count first native zone contacts missed by the sampled Renko offer clock."""
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from experiments.brick_risk_player.build import tape
from experiments.adaptive_poi_route.build import catalog
from experiments.landmark_level_routes.paths import index_at
from experiments.session_poi_profile.build import PHASES,boundaries
from .features import OUT,FORWARD,NS,market_folder
from .poc import execute
from .session_edges import outcome,EDGES
from .models import partition,TRAIN_END
from .organizer import DEST

FIRST=OUT/"edge_first"


def native_range(t,mid,seg,start,stop):
    left=max(0,np.searchsorted(t,start,"right")-1);right=np.searchsorted(t,stop,"left")
    if right<=left:return None
    st=t[left:right];sp=mid[left:right];ss=seg[left:right]
    # The last firm state received at each timestamp is actionable. Zero-duration inner states do not set the range.
    end=np.minimum(np.r_[st[1:],stop],st+15*NS);begin=np.maximum(st,start)
    duration=np.maximum(end-begin,0);ok=(ss>=0)&(duration>0)
    if not ok.any():return None
    lo=np.min(sp[ok]);hi=np.max(sp[ok]);fraction=duration[ok].sum()/(stop-start)
    return lo,hi,fraction,duration[ok&(sp==lo)].sum()/NS,duration[ok&(sp==hi)].sum()/NS


def day(path,selection,data=None,directory=FIRST,exact=False):
    dest=directory/path.name
    if dest.exists() and "deadline" in pq.ParquetFile(dest).schema.names:return
    d=path.stem;sd=market_folder(d);s=pd.read_parquet(sd/"seconds.parquet",columns=["t","bid","ask","entry","seg"])
    br=pd.read_parquet(sd/"bricks.parquet",columns=["sc","t","seg"]).query("sc==100")
    sec=s.t.to_numpy();grid=(s.bid+s.ask).to_numpy()/2;bt=br.t.to_numpy();bg=br.seg.to_numpy()
    clock=boundaries(d);session_end=pd.Timestamp(d+" 15:30",tz="America/New_York").value
    offers=pd.DataFrame() if exact else pd.read_parquet(EDGES/path.name)
    data=tape(d) if data is None else data;raw,t,b,a,seg=data;mid=(a+b)/20.;rows=[]
    for idx in range(1,4):
        start=clock[idx];stop=clock[idx+1];pre=grid[(sec>=clock[idx-1])&(sec<start)]
        if not len(pre) or np.isfinite(pre).mean()<.985:continue
        i0=index_at(raw,t,seg,start)
        if i0<0:continue
        sampled_lo=np.nanmin(pre);sampled_hi=np.nanmax(pre)
        if sampled_hi-sampled_lo<4.:continue
        lo,hi=sampled_lo,sampled_hi
        if exact:
            bounds=native_range(t,mid,seg,clock[idx-1],start)
            if bounds is None:continue
            lo,hi,prior_coverage,lo_dwell,hi_dwell=bounds
        last=np.searchsorted(t,stop,"left");breaks=np.flatnonzero(seg[i0:last]!=seg[i0]);limit=i0+breaks[0] if len(breaks) else last
        at_end=index_at(raw,t,seg,stop-1);phase_full=at_end>=i0 and seg[at_end]==seg[i0]
        for kind,frac in (("edge",0.),("interior",.25)):
            for sign,center in ((1,hi-frac*(hi-lo)),(-1,lo+frac*(hi-lo))):
                visible=np.flatnonzero(np.abs(mid[i0:limit]-center)<=.75+1e-8)
                out=dict(date=d,split=partition(d),phase=PHASES[idx],kind=kind,outward=sign,center=center,
                         existed=int(len(visible)>0) if len(visible) or phase_full else np.nan,
                         signal=-1,deadline=-1,push_end=-1,fade_end=-1,initial=0,tradable=0,renko_in_visit=0,
                         renko_delay=np.nan,first=np.nan,push=np.nan,fade=np.nan)
                if exact:
                    sampled=sampled_hi-frac*(sampled_hi-sampled_lo) if sign>0 else sampled_lo+frac*(sampled_hi-sampled_lo)
                    out.update(sampled_center=sampled,previous_coverage=prior_coverage,
                               exact_dwell_s=(hi_dwell if sign>0 else lo_dwell) if kind=="edge" else np.nan,renko_in_visit=np.nan)
                if len(visible):
                    j=i0+visible[0];now=max(start,t[j]);at=sec.searchsorted(now,"right")-1
                    out["initial"]=int(now==start);out["signal"]=now;out["offset"]=sign*(mid[j]-center)
                    past=index_at(raw,t,seg,now-960*NS)
                    ok=(now>=selection and now<session_end and now+200_000_000<stop and at>=960 and s.entry.iat[at]
                        and past>=0 and seg[past]==seg[j] and s.seg.iat[at]==s.seg.iat[at-960] and s.seg.iat[at]>=0)
                    out["tradable"]=int(ok)
                    if len(offers):
                        found=offers[(offers.kind==kind)&(offers.phase==PHASES[idx])&(offers.outward==sign)&(offers.trial==1)]
                        if len(found):
                            delay=found.decision_ns.iat[0]-now
                            assert delay>=0
                            out["renko_in_visit"]=1;out["renko_delay"]=delay/NS
                    if ok:
                        end=min(stop,now+1800*NS);k=bt.searchsorted(now,"right")+11
                        if k<len(bt) and bg[k]==s.seg.iat[at]:end=min(end,bt[k])
                        out["deadline"]=end
                        result=outcome(*data,now,end,center,sign);out["first"]=result[0]
                        out["push"],out["push_end"],_=execute(*data,now,sign,end,center,2.,2.,False,NS//10)
                        out["fade"],out["fade_end"],_=execute(*data,now,-sign,end,center,2.,2.,False,NS//10)
                rows.append(out)
    pd.DataFrame(rows).to_parquet(dest,index=False,compression="zstd")


def run():
    FIRST.mkdir(exist_ok=True)
    meta=catalog();meta.update({r["date"]:r for r in json.loads((FORWARD/"inputs"/"contract_census.json").read_text())})
    for i,p in enumerate(sorted(DEST.glob("*.parquet"))):
        if p.stem>=TRAIN_END:day(p,int(meta[p.stem]["selection_available_ns"]))
        if (i+1)%40==0:print(i+1,flush=True)
    allf=pd.concat([pd.read_parquet(p) for p in sorted(FIRST.glob("*.parquet"))]);rows=[]
    for (split,kind),g in allf.groupby(["split","kind"]):
        for criterion,mask in (("all",np.ones(len(g),bool)),("noninitial",g.initial==0)):
            f=g[mask];sample=f[f.tradable==1];q=sample["first"]
            rows.append(dict(split=split,kind=kind,scope=criterion,registered=len(f),known=f.existed.count(),physical_first=int(f.existed.sum()),
                            eligible=len(sample),observed_by_renko=int(sample.renko_in_visit.sum()),
                            missed_fraction=1-sample.renko_in_visit.mean(),median_if_captured_s=sample.renko_delay.median(),
                            resolved=q.isin([-1,1]).sum(),push_first=(q[q.isin([-1,1])]==1).mean(),
                            push=sample.push.mean(),fade=sample.fade.mean(),unknown_pay=sample.push.isna().sum()))
    pd.DataFrame(rows).to_csv(OUT/"edge_first_coverage.csv",index=False)


if __name__=="__main__":run()
