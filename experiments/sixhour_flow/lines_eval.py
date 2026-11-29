"""Score dynamic convergence separately from a price path reaching the frozen expectation."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from .features import OUT
from .moving_lines import LINES
from .event_models import read,GEOM,FLOW
from .models import encode,forecasts,partition
from .attribution import interval


def run():
    y=pd.concat([pd.read_parquet(p) for p in sorted(LINES.glob("*.parquet"))],ignore_index=True)
    panel=read()
    assert set(panel.date)==set(y.date)
    f=panel.merge(y,on=["uid","date"],validate="one_to_many")
    f["split"]=f.date.map(partition)
    f["week"]=pd.to_datetime(f.date).dt.to_period("W").astype(str)
    f["norm_dist"]=f.distance/f.unit
    f["price_fraction"]=f.price_part/(f.price_part+f.line_part)
    f["first_in"]=f["first"].eq(1).astype(float).where(f["first"].notna())
    f["price_driven"]=(f.moving.eq(1)&f.price_fraction.ge(.5)).astype(float).where(f.moving.notna())
    f["band"]=pd.cut(f.distance,[1.49,2.5,4,6,8.001])
    summary=[];scores=[]
    for (kind,split,band),g in f.groupby(["kind","split","band"],observed=True):
        both=g.dropna(subset=["moving","frozen"])
        v=g[g.moving==1]
        summary.append(dict(kind=kind,split=split,band=str(band),rows=len(g),known=len(both),
                            moving=both.moving.mean(),frozen=both.frozen.mean(),mirror=g.mirror.mean(),
                            first_in=g.first_in.mean(),only_moving=(both.moving.eq(1)&both.frozen.eq(0)).mean(),
                            only_frozen=(both.moving.eq(0)&both.frozen.eq(1)).mean(),
                            median_price_part=v.price_part.median(),median_line_part=v.line_part.median(),
                            median_price_share=v.price_fraction.median(),line_dominates=v.price_fraction.lt(.5).mean(),
                            price_moved_away=v.price_part.lt(0).mean(),flat_s=g.flat_meet_s.median(),
                            observed_s=v.moving_s.median()))
    for kind,g in f.groupby("kind"):
        g=g.sort_values("decision_ns").reset_index(drop=True)
        base=["distance","norm_dist","unit","early","aligned","spread_now"]
        dynamic=base+["slope60","quote_move60","flat_meet_s"]
        std=dynamic+[col for col in GEOM if col not in dynamic]+FLOW
        for tag in ("moving","frozen","first_in","price_driven"):
            y=g[tag].to_numpy()
            ref=None
            for tier,cols in (("geometry",base),("line_history",dynamic),("market",std)):
                x=encode(g,cols)
                p=np.clip(forecasts(x,g,y)[:,1],0,1)
                loss=(y-p)**2
                if ref is None:ref=loss
                for split in ("cal","test","sep"):
                    mask=(g.split==split).to_numpy()&np.isfinite(y)
                    delta=pd.Series((ref-loss)[mask]).groupby(g.week[mask].to_numpy()).mean()
                    lo,hi,mn,mx=interval(delta)
                    scores.append(dict(kind=kind,split=split,target=tag,tier=tier,rows=mask.sum(),
                                       brier=loss[mask].mean(),rank=spearmanr(y[mask],p[mask]).statistic if len(np.unique(y[mask]))>1 else np.nan,
                                       week_gain=delta.mean(),lo=lo,hi=hi,loo_min=mn,loo_max=mx))
    pd.DataFrame(summary).to_csv(OUT/"line_meetings.csv",index=False)
    pd.DataFrame(scores).to_csv(OUT/"line_forecasts.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(1):
        run()
