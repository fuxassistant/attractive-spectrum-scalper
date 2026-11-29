"""First fill-anchored ±2Re event before the original, observed exit trigger."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
RUN=HERE.parent
DATA=RUN/"small_bricks"
NS=10**9


def build():
    m=pd.read_parquet(DATA/"meta.parquet",columns=["origin_id","signal_ns","entry_ns","exit_ns","flip_ns",
            "support_end_ns","maturity_15_ns","label_available_ns","scale","family","side","fold_id"])
    with np.load(DATA/"arrays.npz") as arr:
        np.testing.assert_array_equal(arr["origin_id"],m.origin_id)
        old_dir=arr["y_dir"]
        old_reach=arr["y_reach"]
        m["follow"]=arr["cash_follow"]
        m["inverse"]=arr["cash_invert"]
    e=m.entry_ns.to_numpy(); flip=m.flip_ns.to_numpy(); deadline=e+900*NS
    end=m.support_end_ns.to_numpy(); hit_at=m.maturity_15_ns.to_numpy()
    reversal=(flip>=0)&(flip<deadline)
    opened=e<=end
    trigger=np.where(reversal,np.maximum(e,flip),deadline)
    closed=np.where(trigger+NS//10<=end,trigger+NS//10,-1)
    np.testing.assert_array_equal(closed,m.exit_ns)
    has=old_reach==1
    assert np.array_equal(has,np.isfinite(old_dir)) and (hit_at[has]>e[has]).all()
    live=opened&has&(hit_at<trigger)
    tie=opened&has&(hit_at==trigger)
    known=live|(opened&(end>=trigger))
    reached=np.where(known,live,np.nan).astype(np.float32)
    side=np.where(live,old_dir,np.nan).astype(np.float32)
    m["trigger_ns"]=trigger
    m["live_reach"]=reached
    m["live_dir"]=side
    m["live_maturity_ns"]=np.where(live,hit_at,np.where(known,trigger,-1))
    m["hit_at_trigger"]=tie
    m["full_reach"]=old_reach
    m["full_dir"]=old_dir
    m["before_or_at_entry"]=reversal&(flip<=e)
    race=pd.read_parquet(DATA/"early_break.parquet",columns=["origin_id","race"])
    np.testing.assert_array_equal(race.origin_id,m.origin_id)
    # Independent archived competing-risk labels supply the same two positive classes.
    strict_expected=race.race.isin([0,1]).to_numpy()
    strict_expected &= ~tie
    np.testing.assert_array_equal(live,strict_expected)
    assert (m.loc[m.before_or_at_entry&m.live_reach.notna(),"live_reach"]==0).all()
    assert (m.loc[m.live_reach.notna(),"live_maturity_ns"]<=m.loc[m.live_reach.notna(),"support_end_ns"]).all()
    controls=pd.read_parquet(DATA/"accounts.parquet",columns=["origin_id","common"])
    m=m.merge(controls,on="origin_id",how="left",validate="one_to_one")
    m["common"]=m.common.eq(True)
    return m


def report(d):
    results=[]
    for key,g in [("common",d[d.common]),("all",d[d.fold_id>=0]),*[(f"Re{round(100*s)}/{f[-1]}",q)
                for (s,f),q in d[d.fold_id>=0].groupby(["scale","family"])]]:
        eligible=g.live_reach.notna()
        hit=g.live_reach.eq(1)
        money=g.follow.notna()
        unresolved=g.live_reach.isna()
        oracle=np.where(g.live_dir==1,g.follow,g.inverse)
        for mode,mask in [("all",np.ones(len(g),bool)),("live_hit",hit),("no_live_hit",g.live_reach.eq(0)),
                          ("hit_at_exit_trigger",g.hit_at_trigger),("live_follow",g.live_dir.eq(1)),
                          ("live_invert",g.live_dir.eq(0)),("pre_entry_flip",g.before_or_at_entry)]:
            selected=g[mask]; usable=mask&money; valid=mask&hit&money
            f,i=g.follow.to_numpy()[usable],g.inverse.to_numpy()[usable]
            results.append(dict(account=key,section=mode,rows=len(selected),known_events=(mask&eligible).sum(),
                unknown=(mask&unresolved).sum(),hit=(mask&hit).sum(),follow_first=(g.live_dir.eq(1)&mask).sum(),
                inverse_first=(g.live_dir.eq(0)&mask).sum(),ties=(mask&g.hit_at_trigger).sum(),
                preentry_reversals=(mask&g.before_or_at_entry).sum(),cash_known=usable.sum(),
                follow_sum=np.sum(f,dtype=np.float64),invert_sum=np.sum(i,dtype=np.float64),
                hindsight_both_sum=np.maximum(f,i).sum(dtype=np.float64),
                first_side_oracle_mean=oracle[valid].mean() if valid.any() else np.nan,
                better_side_prediction=((g.live_dir.eq(1))==(g.follow>g.inverse))[valid&(g.follow!=g.inverse)].mean(),
                oracle_loss_rate=(oracle[valid]<0).mean() if valid.any() else np.nan))
    pd.DataFrame(results).to_csv(HERE/"support.csv",index=False)
    d[["origin_id","live_reach","live_dir","live_maturity_ns","trigger_ns","hit_at_trigger","before_or_at_entry"]].to_parquet(
        HERE/"labels.parquet",index=False)


if __name__=="__main__":
    frame=build()
    report(frame)
