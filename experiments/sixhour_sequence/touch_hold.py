"""Price holding an existing trade through first revisit, without paying an extra entry spread."""
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import pandas as pd

from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at,LAT
from .dataset import OUT
from .direct_week import source
from .evaluate import summarize


def native_day(args):
    day,frame=args
    raw,t,b,a,seg=tape(day)
    saved=[]
    for row in frame.itertuples():
        base=row.pnl4
        end=row.end4
        amount=np.nan;known_before=False
        if row.kind4 in [0,2]:
            amount=base;known_before=True
        elif row.kind4==1 and row.ext_end>=0:
            i=index_at(raw,t,seg,row.signal+LAT);j=index_at(raw,t,seg,int(row.ext_end))
            if i>=0 and j>=i and seg[i]==seg[j]:
                amount=(b[j]-a[i])/10. if row.side>0 else (b[i]-a[j])/10.
                end=int(row.ext_end)
        if np.isnan(amount):
            end=-1
        # The identity uses actual quoted entry and exit spreads of the two equal-entry arms.
        tested=False
        if np.isfinite(row.continuation+row.recoil):
            i=index_at(raw,t,seg,int(row.touch_signal)+LAT)
            j=index_at(raw,t,seg,int(row.ext_end))
            if min(i,j)<0:raise ValueError("Invalid traced BBO")
            np.testing.assert_allclose(row.continuation+row.recoil,-(a[i]-b[i]+a[j]-b[j])/10.,atol=1e-8)
            tested=True
        saved.append(dict(id=row.id,radius=row.radius,pnlH=amount,endH=end,kept_before_touch=known_before,
                          spread_identity=tested))
    return saved


def run():
    f,cal=source()
    p=pd.read_parquet(OUT/"touch_races.parquet").query("anchor=='edge'").rename(columns={"signal":"touch_signal","end":"ext_end"})
    for col in ["touch_signal","ext_end"]:
        p[col]=p[col].astype("Int64")
    d=f.merge(pd.DataFrame({"radius":[1,3,5]}),how="cross")
    d=d.merge(p[["id","radius","touch_signal","ext_end","continuation","recoil"]],on=["id","radius"],how="left",
              validate="one_to_one")
    for col in ["touch_signal","ext_end"]:
        d[col]=d[col].fillna(-1).astype("int64")
        match=p.set_index(["id","radius"])[col].sort_index().to_numpy(dtype=np.int64)
        actual=d[d.touch_signal.ge(0)].set_index(["id","radius"])[col].sort_index().to_numpy(dtype=np.int64)
        np.testing.assert_array_equal(actual,match)
    with ThreadPoolExecutor(2) as pool:
        extra=[r for group in pool.map(native_day,d.groupby("day")) for r in group]
    d=d.merge(pd.DataFrame(extra),on=["id","radius"],validate="one_to_one")
    d.to_parquet(OUT/"touch_hold_ledger.parquet",index=False)
    # These rules make a second decision after the origin order has already been opened.
    from .touch_account import split_groups
    c,_=split_groups(pd.read_parquet(OUT/"touch_prefixes.parquet"),f)
    d=d.merge(c[["id","arrival_strong","three_forward"]],on="id",validate="many_to_one")
    rows=[];week=[]
    for (radius,split),g in d.groupby(["radius","split"]):
        catalog=cal.loc[cal.split.eq(split),"day"]
        for rule,extend in dict(close_at_zone=np.zeros(len(g),bool),hold_at_zone=np.ones(len(g),bool),
                              hold_if_strong=g.arrival_strong.to_numpy(),hold_three_forward=g.three_forward.to_numpy()).items():
            v=g.copy()
            # A trade which failed or stopped before reaching the zone is flat at its recorded exit.
            v["pnlX"]=np.where(extend,v.pnlH,v.pnl4);v["endX"]=np.where(extend,v.endH,v.end4)
            a,_,w=summarize(v,catalog,"X")
            rows.append(dict(rule=rule,radius=radius,split=split,**a))
            week.append(w.rename_axis("week").reset_index().assign(rule=rule,radius=radius,split=split))
    pd.DataFrame(rows).to_csv(OUT/"touch_hold_accounts.csv",index=False)
    pd.concat(week,ignore_index=True).to_csv(OUT/"touch_hold_weekly.csv",index=False)
    receipt=dict(native_spread_identities=int(d.spread_identity.sum()),originals=len(f),
                 unchanged_nonvisits_and_stops=int(d.kept_before_touch.sum()))
    (OUT/"touch_hold_verification.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")


if __name__=="__main__":run()
