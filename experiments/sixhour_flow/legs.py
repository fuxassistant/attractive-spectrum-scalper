"""Six historical legs per Renko scale. The current partial is observed only to decision time."""
import numpy as np
import pandas as pd
from .features import market_folder as folder
from .features import OUT,NS,trades_source
from .organizer import DEST

LEG=OUT/"legs"
SCALES=(50,100,200,500)
NLEGS=6
NAMES=("direction","move","count","duration","contracts","signed_share","impact","effort",
       "dwell_offset","volume_offset","latency","spread","recoil")


def blocks(br):
    t,sg,di,b,px=(br[k].to_numpy() for k in ("t","seg","di","batch","px"))
    starts=np.flatnonzero(np.r_[True,(sg[1:]!=sg[:-1])|(di[1:]!=di[:-1])]) if len(t) else np.array([],int)
    return t,sg,di,np.r_[0.,np.cumsum(b)],px,starts


def tokens(block,now,seg,orientation,unit,current,dwell,volume,st,spread,tt,qty,sig):
    t,sg,di,cnt,px,starts=block
    values=np.full((NLEGS,len(NAMES)),np.nan,dtype="float32")
    k=t.searchsorted(now,"right")-1
    if k<0 or sg[k]!=seg:return values
    run_id=starts.searchsorted(k,"right")-1
    for offset in range(min(NLEGS,run_id+1)):
        rid=run_id-offset
        first=starts[rid]
        if first==0 or sg[first]!=seg or sg[first-1]!=seg:break
        last=k if offset==0 else starts[rid+1]-1
        end=now if offset==0 else t[last]
        begin=t[first-1]
        end_px=current if offset==0 else px[last]
        start_px=px[first-1]
        c,e=tt.searchsorted([begin,end],"right")
        v=qty[e]-qty[c]
        signed=(sig[e]-sig[c])*orientation/max(1.,v)
        move=(end_px-start_px)*orientation
        delay=(now-t[last])/NS if offset==0 else (t[last+1]-t[last])/NS
        ix=st.searchsorted(end,"right")-1
        if ix<0:break
        values[-1-offset]=[
            di[first]*orientation,move/unit,np.log1p(cnt[last+1]-cnt[first]),
            np.log1p((end-begin)/NS),np.log1p(v),signed,move/np.sqrt(max(1.,v)),
            np.log1p(v/max(.1,abs(move))),(end_px-dwell)*orientation/unit,
            (end_px-volume)*orientation/unit,np.log1p(delay),spread[ix],(end_px-px[last])*orientation/unit]
    return values


def day(path):
    dest=LEG/(path.stem+".npz")
    if dest.exists():return
    f=pd.read_parquet(path,columns=["decision_ns","side","unit","mid","dwell_center","volume_center"])
    s=pd.read_parquet(folder(path.stem)/"seconds.parquet",columns=["t","bid","ask","seg"])
    br=pd.read_parquet(folder(path.stem)/"bricks.parquet")
    scales=[blocks(br[br.sc==sc]) for sc in SCALES]
    tr=pd.read_parquet(trades_source(path.stem),columns=["ts_recv","size","side"])
    signed=tr.side.map({65:-1.,66:1.,78:0.}).fillna(0.).to_numpy()*tr["size"].to_numpy()
    tape=tr.ts_recv.to_numpy(),np.r_[0.,np.cumsum(tr["size"].to_numpy(),dtype=float)],np.r_[0.,np.cumsum(signed)]
    t=s.t.to_numpy();seg=s.seg.to_numpy();sp=(s.ask-s.bid).to_numpy()
    xs=[]
    for r in f.itertuples():
        now=r.decision_ns
        c=seg[t.searchsorted(now,"right")-1]
        xs.append([tokens(b,now,c,r.side,r.unit,r.mid,r.dwell_center,r.volume_center,t,sp,*tape) for b in scales])
    np.savez_compressed(dest,decision_ns=f.decision_ns.to_numpy(),tokens=np.array(xs,dtype="float32"))


def run():
    LEG.mkdir(exist_ok=True)
    for i,path in enumerate(sorted(DEST.glob("*.parquet"))):
        day(path)
        if (i+1)%50==0:print(i+1,flush=True)


if __name__=="__main__":
    run()
