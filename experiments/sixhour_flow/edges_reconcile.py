"""Independent native fill and first-passage receipts for the four visually reviewed edges."""
import json
import numpy as np
import pandas as pd
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at,NS
from .edges_visual import VIS
from .session_edges import EDGES


def run():
    cases=pd.read_json(VIS/"case_index.json",convert_dates=False)
    out=[]
    for ex in cases.itertuples():
        g=pd.read_parquet(EDGES/(ex.date+".parquet"));r=g[(g.uid==ex.uid)&(g.kind==ex.kind)&(g.outward==ex.outward)].iloc[0]
        raw,t,b,a,seg=tape(ex.date);now=int(r.decision_ns);stop=int(r.deadline);lag=NS//10
        i=index_at(raw,t,seg,now);j=index_at(raw,t,seg,now+lag);k=np.searchsorted(t,stop,"right")
        assert min(i,j)>=0 and np.all(seg[i:k]==seg[i])
        z=ex.outward*((a[i:k]+b[i:k])/20.-ex.center)
        hits=np.flatnonzero(abs(z)>=2.-1e-7);first=0 if not len(hits) else (1 if z[hits[0]]>0 else -1)
        assert first==r["first"]
        f=dict(case=ex.case_id,date=ex.date,center=ex.center,decision=now,exact_mid=(a[i]+b[i])/20.,
               first=first,physical_seconds=(t[i+hits[0]]-now)/NS if len(hits) else None,
               physical_price=(a[i+hits[0]]+b[i+hits[0]])/20. if len(hits) else None)
        for name,side in (("push",ex.outward),("fade",-ex.outward)):
            opening=(a[j] if side==1 else b[j])/10.
            px=(b[j:k] if side==1 else a[j:k])/10.
            zv=side*(px-ex.center);cross=np.flatnonzero(abs(zv)>=2.-1e-7)
            signal=max(now+lag,t[j+cross[0]]) if len(cross) else stop
            hitpx=px[cross[0]] if len(cross) else None
            why=(1 if zv[cross[0]]>0 else 2) if len(cross) else 0
            stamp=signal+lag;m=index_at(raw,t,seg,stamp);assert m>=j and seg[m]==seg[j]
            closing=(b[m] if side==1 else a[m])/10.;net=round(float(side*(closing-opening)),8)
            assert stamp==r[name+"_end"] and why==r[name+"_reason"] and np.isclose(net,r[name])
            f[name]=dict(side=side,entry=opening,barrier_quote=hitpx,barrier_seconds=(signal-now)/NS,
                         exit=closing,exit_seconds=(stamp-now)/NS,kind=why,net=net)
        out.append(f)
    (VIS/"native_receipts.json").write_text(json.dumps(out,indent=2,default=lambda x:x.item()),encoding="utf8")


if __name__=="__main__":run()
