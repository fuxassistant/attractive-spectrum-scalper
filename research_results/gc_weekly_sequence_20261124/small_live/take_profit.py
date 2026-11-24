"""Conditional favorable 2Re profit-taking at true BBO after the exit order latency."""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit
from delayed import HERE, RUN, NS, raw, ci


@njit
def marked(t,bid,ask,at):
    j=np.searchsorted(t,at,side="right")-1
    return (bid[j],ask[j])


@njit
def one_day(t,bid,ask,sides,steps,old_entry,physical_flip,end,second_order):
    n=len(old_entry)
    cash=np.full((n,2),np.nan)
    trigger=np.full((n,2),-1,np.int64)
    touched=np.zeros((n,2),np.bool_)
    for r in range(n):
        obs=old_entry[r]
        if obs>end[r]:continue
        old_b,old_a=marked(t,bid,ask,obs)
        origin=(old_b+old_a)//2
        entry=obs
        f=physical_flip[r]
        if second_order:
            if 0<=f<=obs:continue
            entry+=100_000_000
        if entry>end[r]:continue
        enter_b,enter_a=marked(t,bid,ask,entry)
        deadline=obs+900_000_000_000
        original_trigger=max(f,entry) if 0<=f<deadline else deadline
        i=np.searchsorted(t,entry,side="right")
        upper=np.searchsorted(t,min(end[r]+1,original_trigger),side="left")
        for action in range(2):
            s=sides[r] if action==0 else -sides[r]
            target_at=-1
            if entry<original_trigger:
                current_mid=(enter_b+enter_a)//2
                if s*(current_mid-origin)>=steps[r]:
                    target_at=entry
                else:
                    for k in range(i,upper):
                        if s*((bid[k]+ask[k])//2-origin)>=steps[r]:
                            target_at=t[k]
                            break
            act=target_at if target_at>=0 else original_trigger
            touched[r,action]=target_at>=0
            trigger[r,action]=act
            close=act+100_000_000
            if close>end[r]:continue
            exit_b,exit_a=marked(t,bid,ask,close)
            cash[r,action]=((exit_b-enter_a) if s==1 else (enter_b-exit_a))/1_000_000_000
    return cash,trigger,touched


def prices():
    original=pd.read_parquet(HERE/"delayed_marks.parquet")
    original=original[original.fold_id>=0].copy()
    cat=raw.replay.source_catalog()
    output=[]
    for n,(date,g) in enumerate(original.groupby("utc_date",sort=True),1):
        clocks=g.entry_ns.to_numpy()
        last=np.minimum(g.support_end_ns.to_numpy(),clocks+901*NS).max()
        filt=[("available_ns",">=",int(clocks.min()-5*NS)),("available_ns","<=",int(last))]
        q=pq.read_table(Path(cat[date][0]["market"])/"quotes.parquet",
                columns=["available_ns","bid_nano","ask_nano"],filters=filt,use_threads=False).to_pandas()
        q=q.drop_duplicates("available_ns",keep="last")
        t,bid,ask=[q[k].to_numpy() for k in q]
        common=(t,bid,ask,g.side.to_numpy(np.int64),(2*g.scale*NS).round().astype(np.int64).to_numpy(),
                clocks,g.flip_ns.to_numpy(),g.support_end_ns.to_numpy())
        out={"origin_id":g.origin_id.to_numpy()}
        for tag,late in [("orig",False),("late",True)]:
            cash,trigs,hits=one_day(*common,late)
            for c,side in enumerate(["f","i"]):
                out[f"{tag}_{side}"]=cash[:,c]
                out[f"{tag}_{side}_trigger"]=trigs[:,c]
                out[f"{tag}_{side}_touched"]=hits[:,c]
                same=~hits[:,c]&((g.can_order.to_numpy()) if late else np.ones(len(g),bool))
                ref=g[("d" if late else "")+side].to_numpy()
                np.testing.assert_allclose(cash[same,c],ref[same],equal_nan=True,atol=2e-5)
                if tag=="orig":
                    coincides=g.tie&g.full_side.eq(1 if side=="f" else 0)
                    assert not np.any(hits[coincides,c])
        output.append(pd.DataFrame(out))
        if n%50==0:print("TP native days",n,flush=True)
    profiles=pd.concat(output,ignore_index=True)
    profiles.to_parquet(HERE/"tp_marks.parquet",index=False)
    return original.merge(profiles,on="origin_id",validate="one_to_one")


def results(d):
    # All policy comparisons below share the original reserved decision slots.
    labels=pd.read_parquet(HERE/"labels.parquet",columns=["origin_id","live_reach","live_dir","live_maturity_ns"])
    truth=labels.set_index("origin_id",verify_integrity=True).loc[d.origin_id]
    live=truth.live_reach.eq(1).to_numpy()
    first_f=np.where(d.orig_f_touched,d.orig_f_trigger,np.iinfo(np.int64).max)
    first_i=np.where(d.orig_i_touched,d.orig_i_trigger,np.iinfo(np.int64).max)
    np.testing.assert_array_equal(live,d.orig_f_touched|d.orig_i_touched)
    np.testing.assert_array_equal(first_f[live]<first_i[live],truth.live_dir[live]==1)
    np.testing.assert_array_equal(np.minimum(first_f[live],first_i[live]),truth.live_maturity_ns[live])
    rules={}
    groups={"original_all_follow":(False,np.ones(len(d),bool),1),
            "original_all_invert":(False,np.ones(len(d),bool),-1),
            "after100_all_follow":(True,d.can_order.to_numpy(),1),
            "after100_all_invert":(True,d.can_order.to_numpy(),-1),
            "after100_gap_nonpositive_follow":(True,d.can_order.to_numpy()&d.gap_fill.le(1e-5).to_numpy(),1),
            "after100_gap_positive_invert":(True,d.can_order.to_numpy()&d.gap_fill.gt(1e-5).to_numpy(),-1)}
    for mode in ["lstm","ssd"]:
        path=HERE/"trained"/mode/"predictions.parquet"
        if not path.exists():continue
        scores=pd.read_parquet(path).set_index("origin_id",verify_integrity=True).loc[d.origin_id]
        # Same probabilities as the trained head and same pre-issued fixed threshold.
        groups[mode+"_original_reach55_follow"]=(False,scores.p_reach.ge(.55).to_numpy(),1)
        groups[mode+"_after100_reach55_gap_nonpositive_follow"]=(True,
            scores.p_reach.ge(.55).to_numpy()&d.gap_fill.le(1e-5).to_numpy()&d.can_order.to_numpy(),1)
    cols=[]
    for key,(late,admitted,side) in groups.items():
        label="f" if side==1 else "i";tag="late" if late else "orig"
        old=d[("d" if late else "")+label].to_numpy()
        tp=d[tag+"_"+label].to_numpy()
        hit=d[tag+"_"+label+"_touched"].to_numpy()
        for rule,cash in [("original_close",old),("favorable_barrier_or_flip",tp)]:
            eligible=admitted&np.isfinite(cash)
            common=eligible&np.isfinite(old)&np.isfinite(tp)
            diffs=cash[common]-old[common]
            weekly=np.bincount(d.fold_id.to_numpy()[common],weights=diffs,minlength=44)
            lo,hi=ci(weekly)
            vals=cash[eligible]
            cols.append(dict(group=key,policy=rule,requests=admitted.sum(),known=eligible.sum(),
                unknown=admitted.sum()-eligible.sum(),hits=(admitted&hit).sum(),net=vals.sum(dtype=np.float64),
                common=common.sum(),net_on_common=np.sum(cash[common],dtype=np.float64),
                old_on_common=np.sum(old[common],dtype=np.float64),delta_on_common=np.sum(diffs,dtype=np.float64),
                delta_lo=lo,delta_hi=hi,positive_uplift_weeks=(weekly>1e-5).sum()))
    pd.DataFrame(cols).to_csv(HERE/"tp_results.csv",index=False)
    economics=[]
    for tag in ["orig","late"]:
        for side in ["f","i"]:
            col=tag+"_"+side
            touched=d[col+"_touched"] & d[col].notna()
            for scale,g in [("pooled",d[touched]),*list(d[touched].groupby("scale"))]:
                nominal=2*g.scale
                earned=g[col]
                economics.append(dict(clock=tag,action=side,scale=scale,triggered_and_paid=len(g),
                    mean_nominal_move_usd=nominal.mean(),mean_net_on_trigger=earned.mean(),
                    median_net_on_trigger=earned.median(),fraction_at_loss=(earned<0).mean(),
                    nominal_minus_net=(nominal-earned).mean()))
    pd.DataFrame(economics).to_csv(HERE/"tp_conversion.csv",index=False)
    print(pd.DataFrame(cols)[["group","policy","known","net","delta_on_common"]].round(1).to_string(index=False))


if __name__=="__main__":
    path=HERE/"tp_marks.parquet"
    if path.exists():
        ds=pd.read_parquet(HERE/"delayed_marks.parquet")
        ds=ds[ds.fold_id>=0].merge(pd.read_parquet(path),on="origin_id",validate="one_to_one")
    else:ds=prices()
    results(ds)
