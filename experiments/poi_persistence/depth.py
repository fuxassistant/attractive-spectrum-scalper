"""Independent raw displayed-book supplement for the two-contract campaign arms."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit, types
from numba.typed import Dict

from spectrum.market.queue import capture_tapes
from experiments.poi_route_risk.prepare import CACHE, NS, ROOT
from experiments.poi_range_ssl.evaluate import marks
from experiments.poi_selfcrit_90.scores import day_interval
from .replay import GAME, OUT, RANGE, bracket, native, risk_qty


PAIR=types.UniTuple(types.int64,2)
TICK=100_000_000
ARMS=("immediate_same_2","semantic_2","add_confirmed_1")


@njit(cache=True)
def two_units(levels, best, expected_size):
    if levels.get(best,0)!=expected_size or expected_size<1:
        return -2
    if expected_size>=2:
        return abs(best)
    for step in range(1,501):
        second=best-step*TICK
        if levels.get(second,0)>0:
            return (abs(best)+abs(second))//2
    return -1


@njit(cache=True)
def reconstruct(action,side,price,size,oid,requested,bid,ask,bs,az):
    orders=Dict.empty(types.int64,PAIR)
    levels=Dict.empty(types.int64,types.int64)
    bids=np.empty(len(requested),np.int64);asks=np.empty(len(requested),np.int64)
    k=0
    for i in range(requested[-1]+1):
        a=action[i];key=oid[i]
        if a==82:
            orders.clear();levels.clear()
        elif a in (65,77,67):
            if key in orders:
                old,qty=orders[key]
                reduce=min(qty,int(size[i])) if a==67 else qty
                levels[old]-=reduce
                if qty>reduce:
                    orders[key]=(old,qty-reduce)
                else:
                    del orders[key]
            if a!=67 and size[i]>0 and (side[i]==66 or side[i]==65):
                loc=int(price[i]) if side[i]==66 else -int(price[i])
                qty=np.int64(size[i])
                levels[loc]=levels.get(loc,0)+qty
                orders[key]=(loc,qty)
        if i==requested[k]:
            bids[k]=two_units(levels,bid[k],bs[k])
            asks[k]=two_units(levels,-ask[k],az[k])
            k+=1
            if k==len(requested):
                break
    return bids,asks


def supplement(source,paths,tape):
    market,seg=native(source)
    raw=pq.read_table(ROOT/"market"/source["key"]/"quotes.parquet",columns=["available_ns"])
    raw=raw["available_ns"].to_numpy()
    ends=np.flatnonzero((tape["flags"]&128)!=0)
    np.testing.assert_array_equal(tape["ts"][ends],raw)
    last=np.r_[np.flatnonzero(raw[:-1]!=raw[1:]),len(raw)-1]
    # Resolve all possible exit times after a market order whose blended entry changed.
    query=np.zeros(len(market.t),bool)
    for r in paths[paths.reason.isin(["entry_depth","exit_depth"])].itertuples():
        i=market.t.searchsorted(r.entry_ns)
        j=market.t.searchsorted(min(r.visit_ns+GAME+NS, max(r.exit_ns,r.initial_end_ns)+NS)
                               if r.rule=="add_confirmed_1" else r.visit_ns+GAME+NS,"right")
        query[i:j]=True
    ix=np.flatnonzero(query & (seg>=0))
    depth={}
    if len(ix):
        bb,aa=reconstruct(tape["action"],tape["side"],tape["price"],tape["size"],tape["order_id"],
            ends[last[ix]],np.rint(market.bid[ix]*NS).astype(np.int64),np.rint(market.ask[ix]*NS).astype(np.int64),
            market.bidsize[ix],market.asksize[ix])
        if (bb==-2).any() or (aa==-2).any():
            raise ValueError(f"Raw displayed depth disagrees with official L1 at {source['date']}: "
                             f"{(bb==-2).sum()}, {(aa==-2).sum()}")
        for sign,arr in ((-1,bb),(1,aa)):
            prices=np.full(len(market.t),np.nan);prices[ix]=np.where(arr>0,arr/NS,np.nan)
            depth[sign]=prices
    out=[]
    for r in paths.itertuples():
        cash,end,entry,exit_px,qty=r.pnl,r.exit_ns,r.entry_px,r.exit_px,r.qty
        kind=r.reason
        if r.reason in ("entry_depth","exit_depth"):
            side=r.action_side
            i=market.t.searchsorted(r.entry_ns)
            if r.rule=="add_confirmed_1":
                # At a simultaneous close the parent's first unit takes top priority.
                k=market.t.searchsorted(r.exit_ns)
                avg=depth[-side][k]
                exit_px=2*avg-r.initial_exit_px
                cash=r.initial_pnl+side*(exit_px-entry)
                kind=r.initial_reason
            else:
                assert risk_qty(r.requested_qty,r.risk,r.initial_pnl)==2
                qty=2;entry=depth[side][i];lat=r.latency_ms*1_000_000
                right=market.t.searchsorted(r.visit_ns+GAME+NS,"right")
                # Stop at the first loss of the original segment.
                bad=np.flatnonzero(seg[i:right]!=seg[i])
                if len(bad):right=i+bad[0]
                right=min(right,market.t.searchsorted(r.support_end_ns,"right"))
                marks,_=market.touch(-side)
                kind,_,j,_=bracket(market.t[i:right],marks[i:right],r.entry_ns+lat,
                    entry-side*r.risk,entry+side*2*r.risk,side,r.visit_ns+GAME,lat)
                if j>=0 and np.isfinite(entry):
                    k=i+j;end=market.t[k];exit_px=depth[-side][k]
                    cash=r.initial_pnl+2*side*(exit_px-entry)
        out.append(dict(date=r.date,split=r.split,episode_id=r.episode_id,latency_ms=r.latency_ms,
                    eligible=r.eligible,visit_ns=r.visit_ns,rule=r.rule,pnl_l1=r.pnl,pnl=cash,
                    reason_l1=r.reason,reason=kind,exit_ns=end,entry_ns=r.entry_ns,entry_px=entry,
                    exit_px=exit_px,qty=qty,risk=r.risk,initial_pnl=r.initial_pnl))
    return pd.DataFrame(out),len(ix)


def member_job(job):
    member,sources,frame=job
    wanted=[]
    for src in sources:
        meta=json.loads((ROOT/"market"/src["key"]/"manifest.json").read_text())["input"]
        wanted.append(dict(key=src["date"],**{k:meta[k] for k in ("first_ordinal","last_ordinal","route","records")}))
    lookup={s["date"]:s for s in sources}
    for date,tape in capture_tapes(member["archive"],member["member"],wanted,block_records=262144):
        out,n=supplement(lookup[date],frame[frame.date.eq(date)],tape)
        dest=OUT/"depth_days"/(date+".parquet");tmp=dest.with_suffix(".partial")
        out["verified_quote_groups"]=n
        out.to_parquet(tmp,index=False)
        tmp.replace(dest)
        print(date,n,flush=True)


def grade(alternate):
    paths=pd.read_parquet(OUT/"paths.parquet")
    old=pd.read_parquet(RANGE/"ledger.parquet",filters=[("rule","==","ssl"),("latency_ms","==",100)])
    old=old.set_index("episode_id").ssl
    calibration=paths.query("rule=='one_shot' and latency_ms==100 and split=='cal' and eligible")
    cutoff=calibration.episode_id.map(old).quantile(2/3)
    controls=paths[paths.date.isin(alternate.date) &
                   paths.rule.isin(["one_shot","immediate_same_1","semantic_1"])]
    df=pd.concat([alternate,controls],ignore_index=True)
    accounts=[];pairs=[];counts=[]
    for lat,g in df.groupby("latency_ms"):
        for scope in ("all","previous_ssl"):
            arms={}
            for arm,q in g.groupby("rule"):
                q=q.sort_values(["date","visit_ns"]).reset_index(drop=True)
                chosen=q.eligible & ((scope=="all") | (q.episode_id.map(old)>=cutoff))
                status,cash=marks(q,chosen.to_numpy())
                unknown=status==3
                clean=~q.date.isin(q.loc[unknown,"date"])
                traded=(status==1)&q.qty.gt(0)
                arms[arm]=(q,cash,clean)
                realized_r=q.loc[traded,"pnl"]/q.loc[traded,"risk"]
                overshoot=(-realized_r-3).loc[realized_r < -3.-1.e-8]
                accounts.append(dict(scope=scope,latency_ms=lat,rule=arm,onsets=len(q),days=q.date.nunique(),
                    submitted=np.isin(status,[1,3]).sum(),unknown=unknown.sum(),complete_days=q.loc[clean,"date"].nunique(),
                    known_total=np.nansum(cash),complete_cash=cash[clean].sum(),
                    n_extra=traded.sum(),extra_contracts=q.loc[traded,"qty"].sum(),double=(traded&q.qty.eq(2)).sum(),
                    clipped=(traded&q.qty.eq(1)).sum() if arm.endswith("_2") else 0,
                    below_3R=len(overshoot),worst_followup_campaign_r=realized_r.min(),
                    median_overshoot_r=overshoot.median()))
                for reason in ("entry_depth","exit_depth"):
                    selection=chosen & q.reason_l1.eq(reason)
                    counts.append(dict(scope=scope,latency_ms=lat,rule=arm,reason=reason,
                        raw_missing=selection.sum(),resolved=(selection & q.pnl.notna()).sum()))
            for name,control in (("immediate_same_2","one_shot"),("immediate_same_2","immediate_same_1"),
                                 ("semantic_2","one_shot"),("semantic_2","semantic_1"),
                                 ("semantic_2","immediate_same_2"),("add_confirmed_1","one_shot")):
                frame,cash,clean=arms[name]
                base,bcash,bclean=arms[control]
                np.testing.assert_array_equal(frame.episode_id,base.episode_id)
                use=clean & bclean
                d=(cash-bcash)[use]; dates=frame.loc[use,"date"]
                lo,hi=day_interval(d,dates)
                pairs.append(dict(scope=scope,latency_ms=lat,rule=name,control=control,days=dates.nunique(),
                         n=len(d),cash=float(cash[use].sum()),control_cash=float(bcash[use].sum()),delta=d.sum(),
                         mean=d.mean(),lo=lo,hi=hi))
    for name,rows in (("depth_accounts",accounts),("depth_paired",pairs),("depth_censor",counts)):
        pd.DataFrame(rows).to_csv(OUT/(name+".csv"),index=False)


def reference_check():
    from experiments.amplitude_trailing_v1.passive_native_audit import raw_tape
    from spectrum.market.acceptance import ReferenceBook

    all_paths=pd.read_parquet(OUT/"depth_paths.parquet")
    primary=pd.read_parquet(OUT/"paths.parquet")
    key=["episode_id","latency_ms","rule"]
    frame=all_paths.merge(primary[key+["action_side"]],on=key,validate="one_to_one")
    sources={s["date"]:s for s in json.loads((CACHE.parent/"sources.json").read_text())}
    members={m["key"]:m for m in json.loads((ROOT/"run_config.json").read_text())["members"]}
    receipts=[]
    for date in ("2026-06-01","2026-08-03"):
        sample=frame[frame.date.eq(date)&frame.reason_l1.eq("entry_depth")&frame.pnl.notna()]
        sample=sample.sort_values("entry_ns").drop_duplicates(["entry_ns","action_side"]).head(3)
        src=sources[date];folder=ROOT/"market"/src["key"]
        q=pd.read_parquet(folder/"quotes.parquet",columns=["source_ordinal","available_ns"])
        cap=json.loads((folder/"manifest.json").read_text())["input"]
        def check(name,ok):
            if not ok:raise AssertionError(name)
        raw=raw_tape(members[src["key"].split("/")[0]],cap,q,check)
        last=q.drop_duplicates("available_ns",keep="last").set_index("available_ns").source_ordinal
        ref=ReferenceBook({})
        start=0
        for row in sample.itertuples():
            ordinal=int(last.at[row.entry_ns]);end=raw["ord"].searchsorted(ordinal,"right")
            for rec in raw[start:end]:
                ref.feed(rec,int(rec["ord"]))
            start=end
            levels=ref.levels[b'A' if row.action_side==1 else b'B']
            best=sorted(levels,reverse=row.action_side==-1)[:2]
            assert len(best)==2 and levels[best[0]]==1 and levels[best[1]]>=1
            avg=sum(best)/(2*NS)
            np.testing.assert_allclose(avg,row.entry_px,atol=1.e-8,rtol=0.)
            receipts.append(dict(date=date,episode_id=row.episode_id,side=row.action_side,
                stamp_ns=row.entry_ns,first_price=best[0]/NS,second_price=best[1]/NS,
                second_size=levels[best[1]],blended=avg))
    assert len(receipts)==6
    (OUT/"depth_reference.json").write_text(json.dumps(receipts,indent=2),encoding="utf8")
    print("Reference L3 order book matched all six size-two fills.")


def main(count,workers):
    paths=pd.read_parquet(OUT/"paths.parquet")
    paths=paths[paths.split.eq("test") & paths.rule.isin(ARMS)]
    support=pd.read_parquet(RANGE/"fills.parquet",columns=["episode_id","latency_ms","support_end_ns"])
    paths=paths.merge(support,on=["episode_id","latency_ms"],validate="many_to_one")
    sources=json.loads((CACHE.parent/"sources.json").read_text())
    members={m["key"]:m for m in json.loads((ROOT/"run_config.json").read_text())["members"]}
    dates=sorted(paths.date.unique())
    if count:
        dates=[d for m in ("06","07","08") for d in [d for d in dates if d[5:7]==m][:count]]
    folder=OUT/"depth_days";folder.mkdir(exist_ok=True)
    groups={}
    for src in sources:
        if src["date"] in dates and not (folder/(src["date"]+".parquet")).exists():
            groups.setdefault(src["key"].split("/")[0],[]).append(src)
    jobs=[(members[k],g,paths[paths.date.isin([s["date"] for s in g])]) for k,g in groups.items()]
    if workers==1:
        for j in jobs:member_job(j)
    else:
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(member_job,jobs))
    all_days=pd.concat([pd.read_parquet(folder/(d+".parquet")) for d in dates])
    all_days.to_parquet(OUT/"depth_paths.parquet",index=False)
    grade(all_days)
    print("Verified",len(all_days),"paths on",len(dates),"days")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--count",type=int,default=5,help="First N available dates per month, or 0 for all late dates.")
    cli.add_argument("--workers",type=int,default=2)
    cli.add_argument("--scores-only",action="store_true")
    cli.add_argument("--reference",action="store_true")
    args=cli.parse_args()
    if args.reference:
        reference_check()
    elif args.scores_only:
        grade(pd.read_parquet(OUT/"depth_paths.parquet"))
    else:
        main(args.count,args.workers)
