"""Count distinct realized paths and attribute finite-menu hindsight choice freedom."""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .build import sha256,write_json
from .spot_learn import phase,read_year


DIM=("scale","tilt","tactic","role","wait")
REFERENCE={"24m_horizontal_confirm_near":(1,0,1,0),"12m_horizontal_touch_near":(0,0,0,0)}


def attribution(net,ref):
    if not np.isfinite(net).all() or net.shape[1]!=108:raise ValueError("Complete common menu required")
    idx=np.arange(108);g=idx//18;t=(idx%18)//3;r=idx%3
    axes=(g//2,g%2,t,r)
    result={}
    for mask in range(16):
        keep=np.ones(108,bool)
        for col,a in enumerate(axes):
            if (mask&(1<<col))==0:keep&=a==ref[col]
        best=net[:,keep].max(axis=1)
        result[mask]=float(best.sum(dtype="float64"))
        result[mask|16]=float(np.maximum(best,0).sum(dtype="float64"))
    phi={}
    for dim,name in enumerate(DIM):
        value=0
        for mask in range(32):
            if mask&(1<<dim):continue
            size=mask.bit_count();w=math.factorial(size)*math.factorial(4-size)/math.factorial(5)
            value+=w*(result[mask|(1<<dim)]-result[mask])
        phi[name]=value
    if not np.isclose(sum(phi.values()),result[31]-result[0],rtol=0,atol=1e-5):raise ValueError("Shapley accounting discrepancy")
    return result,phi


def path_counts(y,filled,qualified):
    # A known market entry/close at the same side, origin-relative minutes and route traces the same observed close-mark path.
    fb=np.where(filled,y[:,:,4],1).astype(np.int64);hold=np.where(filled,y[:,:,5],1).astype(np.int64)
    if ((fb[filled]<1)|(fb[filled]>2)|(hold[filled]<1)|(hold[filled]>9)).any():raise ValueError("Out-of-contract filled path")
    code=(y[:,:,6]<0).astype(np.uint64)*18+((fb-1)*9+hold-1).astype(np.uint64)
    word=np.left_shift(np.uint64(1),code);encoded=np.bitwise_or.reduce(np.where(qualified,word,np.uint64(0)),axis=1)
    unique=np.unpackbits(encoded.view(np.uint8).reshape(-1,8),axis=1).sum(axis=1)
    return unique,(encoded&((1<<18)-1))>0,(encoded>>18)>0


def main():
    p=argparse.ArgumentParser();p.add_argument("src",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);details=[];coal=[];paths=[]
    for yr in range(2012,2023):
        m,x,y,meta=read_year(a.src,yr,"fit");f=meta["fee"];y=y.reshape(len(m),108,12);geom=x.reshape(len(m),6,-1)
        ok=np.isfinite(geom).all(axis=2);st=y[:,:,0];filled=st==1;net=np.where(filled,y[:,:,1]-f,0)
        risk=np.repeat(np.maximum(.20,.25*geom[:,:,0]),18,axis=1)
        positive=filled&(net>1e-7)
        fav=positive&(y[:,:,2]<=1.5*risk)&(y[:,:,3]<=2*risk)
        strict=filled&(net>=.5*risk)&(y[:,:,2]<=.75*risk)&(y[:,:,3]<=risk)
        phase_=phase(m)
        for name,mask in (("filled",filled),("positive",positive),("favorable",fav),("strict",strict)):
            n,l,s=path_counts(y,filled,mask);nom=mask.sum(1)
            for ph in (0,1):
                for k in np.unique(n[phase_==ph]):
                    use=(phase_==ph)&(n==k)
                    paths.append(dict(year=yr,phase=ph,criterion=name,distinct_realized_paths=int(k),
                        anchors=int(use.sum()),nominal_arms=int(nom[use].sum()),
                        long_only=int((use&l&~s).sum()),short_only=int((use&s&~l).sum()),both_sides=int((use&s&l).sum())))
        common=ok.all(axis=1)&((st==0)|(st==1)).all(axis=1)
        for ph in (0,1):
            use=common&(phase_==ph)
            for name,ref in REFERENCE.items():
                vals,phi=attribution(net[use],ref)
                details.append(dict(year=yr,phase=ph,reference=name,complete_anchors=int(use.sum()),fixed=vals[0],
                                    hindsight=vals[31],improvement=vals[31]-vals[0],**phi))
                for mask,v in vals.items():
                    frees="|".join(k for i,k in enumerate(DIM) if mask&(1<<i))
                    coal.append(dict(year=yr,phase=ph,reference=name,free_dimensions=frees or "none",cash=v))
    pd.DataFrame(details).to_csv(a.out/"finite_menu_shapley.csv",index=False)
    pd.DataFrame(coal).to_csv(a.out/"coalition_values.csv",index=False)
    pd.DataFrame(paths).to_csv(a.out/"unique_paths.csv",index=False)
    write_json(a.out/"complete.json",dict(
        status="PRE_2023_DESCRIPTIVE",source_sha256=sha256(a.src/"complete.json"),code_sha256=sha256(Path(__file__)),
        population="Attribution uses only anchors when all six geometries and all 108 outcomes are known. Unique-path table includes all scheduled origins with observed qualifying paths.",
        method="Five-player Shapley attribution of complete finite-menu hindsight value. For each subset a dimension may vary freely while others take the reference setting. WAIT permits zero rather than taking the best candidate. A no-fill plan can also have zero outcome. Report both fixed references and all 32 coalition payoffs.",
        interpretation="Amounts allocate retrospective choice flexibility, not causal feature effects or achievable model returns. Tactic varies several coupled entry/exit parameters; role is near/far/OCO, not unconditional side.",
        dedup="Equal side, entry-bar offset and holding duration on the same origin and tape give the same close-mark trade path. Count once per qualifying path even if many references fit it or risk definitions differ."))


if __name__=="__main__":main()
