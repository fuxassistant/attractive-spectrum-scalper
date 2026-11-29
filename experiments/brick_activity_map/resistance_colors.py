"""Read the two original atlas colors as of contact, on the last completed $1 clock."""
import numpy as np
import pandas as pd

from .resistance import DATA, HALF_TICK, NS, OUT, read


def main():
    ev=pd.read_parquet(OUT/"events.parquet").query("phase=='contact'")
    parts=[]
    for day,g in ev.groupby("day"):
        q=read(DATA/day,"quotes",["available_ns","bid_nano","ask_nano","seg"])
        t,b,a,seg=(q[col].to_numpy() for col in q)
        mid=(b+a)//(2*HALF_TICK)
        spread=(a-b)//(2*HALF_TICK)
        brick=read(DATA/day,"bricks",filters=[("sc","==",100)]).sort_values("t")
        ends=brick.t.to_numpy()
        anchors=np.searchsorted(t,ends)
        np.testing.assert_array_equal(t[anchors],ends)
        day0=pd.Timestamp(day,tz="UTC").value
        rows=[]
        for r in g.itertuples():
            clock=day0+r.i*NS
            j=t.searchsorted(clock,"right")-1
            h=ends.searchsorted(clock,"right")-1
            if h<1:
                continue
            left,right=anchors[h-1:h+1]
            dt=np.diff(t[left:right+1])
            if seg[left]<0 or seg[left]!=seg[j] or dt.max()>5*NS:
                continue
            m=mid[left:right+1]
            local=(m[:-1]//10)==(mid[j]//10)
            dwell=dt[local].sum()/NS
            if dwell<.1:
                continue
            rate=np.sum((np.diff(m)!=0)&local)/dwell
            mean=(spread[left:right][local]*dt[local]).sum()/(NS*dwell)
            rows.append(dict(day=day,i=r.i,kind=r.kind,mid_per_s=rate,mean_spread=mean))
        parts.extend(rows)
    x=ev.merge(pd.DataFrame(parts),on=["day","i","kind"],how="left",validate="one_to_one")
    summary=[]
    for field in ["mid_per_s","mean_spread"]:
        cutoff=x.loc[x.period.eq("early") & x.kind.eq("poi"),field].quantile(.97)
        x["color"]=np.select([x[field].isna(),x[field]>=cutoff],["missing","top3"],default="ordinary")
        g=x[x.kind.eq("poi") & x.period.eq("late")]
        for color,part in g.groupby("color"):
            known=part[part.label.ne("unknown")]
            summary.append(dict(field=field,cutoff=cutoff,color=color,n=len(part),known=len(known),
                                no_progress=part.slow.mean(),bounce=known.label.eq("bounce").mean(),
                                follow=known.label.eq("follow").mean(),stall=known.label.eq("stall").mean()))
    x.drop(columns="color").to_parquet(OUT/"contact_colors.parquet",index=False)
    pd.DataFrame(summary).to_csv(OUT/"colors.csv",index=False)


if __name__=="__main__":
    main()
