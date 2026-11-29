"""Flat waiting state followed by an executable inward bet toward a frozen profile POI."""
import numpy as np
import pandas as pd
from numba import njit
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at,NS
from .features import OUT
from .organizer import DEST
from .poc import execute

DELAY=OUT/"delayed"


@njit(nogil=True)
def wait_for(raw,t,b,a,seg,start,deadline,mid,side,risk,depth,recover):
    i=index_at(raw,t,seg,start)
    if i<0:return -1,-1,-1
    extreme=0.
    seen=False
    for j in range(i,np.searchsorted(t,deadline,"left")):
        if seg[j]!=seg[i]:return -1,-1,-1
        stamp=max(start,t[j])
        value=side*((b[j]+a[j])/20.-mid)
        if value<=-risk+1e-8: return 2,-1,stamp
        if value>=risk-1e-8: return 1,-1,stamp
        extreme=min(extreme,value)
        seen|=value<=-depth+1e-8
        if seen and value-extreme>=recover-1e-8:
            return 3,stamp,stamp
    end=index_at(raw,t,seg,deadline)
    return (0,-1,deadline) if end>=0 and seg[end]==seg[i] else (-1,-1,-1)


def label(path,data=None,refresh=False):
    dest=DELAY/path.name
    if dest.exists() and not refresh:return
    names=["uid","decision_ns","side","mid","unit","y_deadline","dwell_center","null_center"]
    f=pd.read_parquet(path,columns=names)
    data=tape(path.stem) if data is None else data
    rows=[]
    for r in f.itertuples():
        for bank in ("dwell","null"):
            center=getattr(r,bank+"_center")
            dist=abs(center-r.mid)
            if not 1.5-1e-8<=dist<=8+1e-8:continue
            orientation=1 if center>r.mid else -1
            risk=dist-.5
            x=dict(uid=r.uid,date=path.stem,decision_ns=r.decision_ns,bank=bank,dist=dist,side=orientation)
            for mode,depth,recover in (("one",1.,0.),("adaptive",r.unit*.5,0.),("recover",r.unit*.5,r.unit*.5)):
                state,signal,release=wait_for(*data,r.decision_ns,r.y_deadline,r.mid,
                                              orientation,risk,depth,recover)
                x[mode+"_state"]=state
                x[mode+"_signal"]=signal
                for arm,runner in (("fixed",False),("runner",True)):
                    if state==3:
                        cash,closed,status=execute(*data,signal,orientation,r.y_deadline,r.mid,risk,
                                                   max(r.unit,risk/2),runner,NS//10)
                    elif state>=0:
                        cash,closed,status=0.,release,-2
                    else:
                        cash,closed,status=np.nan,-1,-1
                    x[mode+"_"+arm+"_cash"]=cash
                    x[mode+"_"+arm+"_end"]=closed
                    x[mode+"_"+arm+"_status"]=status
            rows.append(x)
    pd.DataFrame(rows).to_parquet(dest,index=False,compression="zstd")


def run():
    from . import micro_labels
    DELAY.mkdir(exist_ok=True)
    micro_labels.MICRO.mkdir(exist_ok=True)
    for i,p in enumerate(sorted(DEST.glob("*.parquet"))):
        if (DELAY/p.name).exists() and (micro_labels.MICRO/p.name).exists():continue
        data=tape(p.stem)
        label(p,data)
        micro_labels.label(p,data)
        del data
        if (i+1)%30==0:print(i+1,p.stem,flush=True)


if __name__=="__main__":
    run()
