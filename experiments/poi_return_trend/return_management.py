"""Fixed diagnostic of market entries aimed back toward a previously touched POI."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

from .events import OUT, NS
from .model import block_ci, fit_predict
from experiments.adaptive_poi_route.replay import evaluate_arm
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT, index_at

ARMS = ("lip","fixed2","until_clock","trail15","trail3")


def analyse_day(group):
    raw,t,b,a,seg = data = tape(group.day.iloc[0])
    m = (b+a)/20.
    rows = []
    for r in group.itertuples():
        side = -r.depart_side
        i = index_at(raw,t,seg,r.depart_ns)
        end = np.searchsorted(t,r.observed_until,"right")
        z = (m[i:end]-r.center)*r.depart_side
        for radius in (2,3,4,8):
            reached = np.flatnonzero((z>=radius-1e-8)&(seg[i:end]==seg[i]))
            if not len(reached):
                continue
            j = i+reached[0]
            stamp = max(r.depart_ns,t[j])
            if stamp+LAT>=r.deadline_ns:
                continue
            k = index_at(raw,t,seg,stamp-60*NS)
            row = dict(event_id=r.event_id,day=r.day,split=r.split,radius=radius,stamp=stamp,
                side=side,kind=r.kind,minutes=(r.deadline_ns-stamp)/NS/60,dist=abs(m[j]-r.center),
                spread=(a[j]-b[j])/10., churn=np.nan, flips=np.nan, efficiency=np.nan,range60=np.nan)
            if k>=0 and seg[k]==seg[j]:
                spreads=a[k:j+1]-b[k:j+1]
                sampled=m[t.searchsorted(stamp-np.arange(60,-1,-1)*NS,"right")-1]
                steps=np.diff(sampled)
                nz=steps[steps!=0]
                row.update(churn=np.count_nonzero(np.diff(spreads))/60.,
                    flips=np.count_nonzero(nz[:-1]*nz[1:]<0),
                    efficiency=side*(sampled[-1]-sampled[0])/max(.05,np.abs(steps).sum()),
                    range60=np.ptp(sampled))
            for arm in ARMS:
                target=r.center-side*.5 if arm=="lip" else None
                result=evaluate_arm(data,stamp,side,r.deadline_ns,target=target,
                    take_distance=2. if arm=="fixed2" else np.inf,stop_distance=2.,
                    trail_gap={"trail15":1.5,"trail3":3.}.get(arm))
                for key in ("pnl","status","exit_ns","entry_px","mfe","mae"):
                    row[arm+"_"+key]=result[key]
            rows.append(row)
    return rows


def summarize(f, out):
    rows, models = [], []
    for (radius,split),part in f.groupby(["radius","split"]):
        for arm in ARMS:
            led=[]
            for day,g in part.groupby("day"):
                busy=-1
                for r in g.sort_values(["stamp","event_id"]).itertuples():
                    if r.stamp<busy:
                        continue
                    pnl=getattr(r,arm+"_pnl")
                    busy=getattr(r,arm+"_exit_ns") if np.isfinite(pnl) else np.iinfo(np.int64).max
                    led.append(pnl)
            rows.append(dict(radius=radius,split=split,arm=arm,orders=len(led),unknown=pd.isna(led).sum(),
                settled_sum=np.nansum(led),wins=np.sum(np.array(led)>0)))
    for radius,g in f.groupby("radius"):
        for arm in ("lip","trail15"):
            sel=g[g[arm+"_pnl"].notna() & g.churn.notna()].copy()
            y=(sel[arm+"_status"]=="TAKE").astype(float) if arm=="lip" else (sel[arm+"_pnl"]>0).astype(float)
            tr=sel.split=="train"
            base=sel[["dist","minutes","side","kind","range60","efficiency"]]
            p=fit_predict(base,y,tr)
            q=fit_predict(pd.concat([base,sel[["spread","churn","flips"]]],axis=1),y,tr)
            for split in ("cal","test"):
                mask=sel.split==split
                yy=y[mask].to_numpy()
                a=(p[mask]-yy)**2
                b=(q[mask]-yy)**2
                lo,hi=block_ci(sel.day[mask],a-b)
                models.append(dict(radius=radius,split=split,target=arm,n=len(yy),rate=yy.mean(),
                    base=a.mean(),plus=b.mean(),improvement=(a-b).mean(),lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(out/"management.csv",index=False)
    pd.DataFrame(models).to_csv(out/"micro_ablation.csv",index=False)


def verify(f):
    expected=pd.read_parquet(OUT/"distances.parquet").query("bank=='clock'")
    e=pd.read_parquet(OUT/"events.parquet",columns=["event_id","deadline_ns"])
    expected=expected.merge(e,on="event_id",validate="many_to_one")
    keys=["event_id","radius","stamp"]
    left=f[f.radius!=3][keys].sort_values(keys).reset_index(drop=True)
    right=expected[expected.stamp+LAT<expected.deadline_ns][keys].sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(left,right,check_dtype=False)
    for arm in ARMS:
        np.testing.assert_allclose(f.lip_entry_px,f[arm+"_entry_px"],equal_nan=True)
    assert (f.loc[f.trail15_status=="TRAIL","trail15_mfe"]>=2.-1e-8).all()


def run():
    e=pd.read_parquet(OUT/"events.parquet").query("bank=='clock' and depart_ns>=0")
    d=pd.read_parquet(OUT/"distances.parquet").query("bank=='clock' and radius==2")
    e=e.merge(d[["event_id","observed_until"]],validate="one_to_one")
    with ThreadPoolExecutor(3) as pool:
        rows=[r for chunk in pool.map(analyse_day,(g for _,g in e.groupby("day"))) for r in chunk]
    f=pd.DataFrame(rows)
    verify(f)
    f.to_parquet(OUT/"management_paths.parquet",index=False)
    summarize(f,OUT)


if __name__=="__main__":
    run()
