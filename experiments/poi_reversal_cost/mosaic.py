"""Order observed contacts of distinct clock POIs; freeze two completed transitions."""
import numpy as np
import pandas as pd
from .build import OUT,PARENT
from .report import summarize


def run():
    e=pd.read_parquet(PARENT/"events.parquet").query("bank=='clock' and touch_ns>=0")
    rows=[]
    for (_,symbol),day in e.groupby(["day","symbol"]):
        visits=[]
        for stamp,g in day.groupby("touch_ns",sort=True):
            if g.center.nunique()!=1:
                visits=[]
                continue
            center=g.center.iloc[0]
            if visits and abs(center-visits[-1][0])<=1.:
                continue
            if len(visits)>=2:
                (p0,t0),(p1,t1)=visits[-2:]
                change=abs(center-p1)-abs(p1-p0)
                if len(g)==1:
                    r=g.iloc[0]
                    rows.append(dict(origin=r.event_id,day=r.day,split=r.split,geometry="shorter" if change<-.25 else
                        ("longer" if change>.25 else "same"),faster=stamp-t1<t1-t0,
                        status=r.depart_status,minutes=(stamp-t1)/60e9))
            visits.append((center,stamp))
    root=OUT.parent/"session_poi_profile"
    touch=pd.read_parquet(root/"episodes.parquet",columns=["id","origin","stage","n","ns","fade","fade_end","push","push_end"])
    touch=touch.query("stage=='touch' and n==1").astype({"ns":"Int64","fade_end":"Int64","push_end":"Int64"})
    events=pd.DataFrame(rows).merge(touch,on="origin",how="left",validate="one_to_one")
    cal=pd.read_csv(root/"sessions.csv")
    out=[]
    for (split,geo),g in events.groupby(["split","geometry"]):
        for pace,p in [("all",g),("faster",g[g.faster]),("slower_or_equal",g[~g.faster])]:
            known=p.status.isin(["PASS","BOUNCE"])
            row=dict(split=split,geometry=geo,pace=pace,visits=len(p),known=known.sum(),
                     bounces=p.status.eq("BOUNCE").sum(),p_bounce=p.loc[known,"status"].eq("BOUNCE").mean())
            avail=p[p.id.notna()].copy()
            for arm in ("fade","push"):
                st,_,_=summarize(avail.assign(signal=avail.ns.astype("int64"),pnl=avail[arm],end=avail[arm+"_end"]),
                                 cal.loc[cal.split==split,"day"])
                row[arm+"_orders"],row[arm+"_net"],row[arm+"_complete"]=st["orders"],st["known"],st["complete"]
            out.append(row)
    pd.DataFrame(out).to_csv(OUT/"mosaic_contacts.csv",index=False)
    contrasts=[]
    for split,g in events[events.geometry.eq("shorter") & events.status.isin(["BOUNCE","PASS"])].groupby("split"):
        wk=pd.to_datetime(g.day).dt.to_period("W")
        hit=pd.crosstab(wk,[g.faster,g.status]).reindex(columns=pd.MultiIndex.from_product(
            [[False,True],["BOUNCE","PASS"]]),fill_value=0).to_numpy()
        n=len(hit)
        random=np.random.default_rng(903)
        start=random.integers(n,size=(3000,(n+1)//2))
        ix=((start[:,:,None]+np.arange(2))%n).reshape(3000,-1)[:,:n]
        a,b,c,d=hit[ix].sum(axis=1).T
        lo,hi=np.quantile(a/(a+b)-c/(c+d),[.025,.975])
        contrasts.append(dict(split=split,weeks=n,low=lo,high=hi))
    pd.DataFrame(contrasts).to_csv(OUT/"mosaic_contrasts.csv",index=False)


if __name__=="__main__":
    run()
