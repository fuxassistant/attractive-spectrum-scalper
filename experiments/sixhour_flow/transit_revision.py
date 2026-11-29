"""Reprice market entries that were already in flight when an event horizon expired."""
import argparse
import numpy as np
import pandas as pd
from experiments.brick_risk_player.build import tape
from .organizer import DEST,LATS
from .event_execution import pay
from .features import OUT,NS
from .poc import POC,execute
from . import delayed

REV=OUT/"transit_revision"


def events():
    REV.mkdir(exist_ok=True)
    receipt=REV/"events.csv"
    if receipt.exists():return
    items=[];probes=[]
    for path in sorted(DEST.glob("*.parquet")):
        f=pd.read_parquet(path)
        ii=np.flatnonzero(f.y_deadline-f.decision_ns<=350_000_000)
        if not len(ii):continue
        raw,t,b,a,seg=tape(path.stem)
        scaled=raw,t,b/10.,a/10.,seg
        ppath=POC/path.name
        poc=pd.read_parquet(ppath)
        for i in ii:
            r=f.iloc[i]
            for ms in LATS:
                for name,side in (("with",r.side),("against",-r.side)):
                    for arm,runner in (("fixed",False),("runner",True)):
                        prefix=f"y_{name}_{arm}_{ms}_"
                        old=r[prefix+"cash"]
                        values=pay(*scaled,int(r.decision_ns),int(side),int(r.y_deadline),float(r.unit),ms*NS//1000,runner)
                        for column,v in zip(("cash","end","status","mfe","mae"),values):
                            f.loc[i,prefix+column]=v
                        if not np.isclose(old,values[0],equal_nan=True):
                            items.append(dict(uid=r.uid,date=path.stem,side=name,mode=arm,lat=ms,
                                clock_ms=(r.y_deadline-r.decision_ns)/1e6,old=old,new=values[0],end=int(values[1])))
            for j in np.flatnonzero(poc.uid.eq(r.uid)):
                q=poc.iloc[j]
                for rel,sign in (("toward",q.side),("mirror",-q.side)):
                    for arm,runner in (("fixed",False),("runner",True)):
                        col=rel+"_"+arm
                        old=q[col]
                        v,end,how=execute(raw,t,b,a,seg,int(r.decision_ns),int(sign),int(r.y_deadline),float(r.mid),
                                          float(q.dist-.5),max(r.unit,(q.dist-.5)/2),runner,NS//10)
                        poc.loc[j,col]=v;poc.loc[j,col+"_end"]=end;poc.loc[j,col+"_status"]=how
                        if not np.isclose(old,v,equal_nan=True):
                            probes.append(dict(uid=r.uid,kind=q.kind,mode=col,old=old,new=v,date=path.stem))
        f.to_parquet(path,index=False,compression="zstd")
        poc.to_parquet(ppath,index=False,compression="zstd")
    pd.DataFrame(items).to_csv(receipt,index=False)
    pd.DataFrame(probes).to_csv(REV/"poc.csv",index=False)


def waiting():
    folder=REV/"delayed"
    folder.mkdir(parents=True,exist_ok=True)
    for n,path in enumerate(sorted(DEST.glob("*.parquet"))):
        report=folder/path.name
        if report.exists():continue
        target=delayed.DELAY/path.name
        a=pd.read_parquet(target).set_index(["uid","bank"])
        delayed.label(path,refresh=True)
        b=pd.read_parquet(target).set_index(["uid","bank"]).loc[a.index]
        changed=[]
        for tag in ("one","adaptive","recover"):
            mode=tag+"_state"
            for reason in ("fixed","runner"):
                col=tag+"_"+reason+"_cash"
                where=~np.isclose(a[col],b[col],equal_nan=True)|(a[mode]!=b[mode])
                for uid,bank in a.index[where]:
                    changed.append(dict(date=path.stem,uid=uid,bank=bank,method=tag,arm=reason,
                        old=a.at[(uid,bank),col],new=b.at[(uid,bank),col],
                        old_state=a.at[(uid,bank),mode],new_state=b.at[(uid,bank),mode]))
        pd.DataFrame(changed,columns=["date","uid","bank","method","arm","old","new","old_state","new_state"]).to_parquet(report,index=False)
        if (n+1)%40==0:print(n+1,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--waiting",action="store_true")
    if p.parse_args().waiting:waiting()
    else:events()
