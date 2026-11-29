"""Three-attempt campaign with precommitted executable market sweeps of up to four lots."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit,types
from numba.typed import Dict

from spectrum.market.queue import capture_tapes
from experiments.poi_route_risk.prepare import CACHE,NS,ROOT
from experiments.poi_selfcrit_90.scores import day_interval
from .depth import PAIR,TICK
from .series import BASE,OUT,Market,replay,reserved


ARMS=("once","instant_flat","instant_double","retest_semantic","retest_semantic_double")
SIZES=np.array([2,3,4])


@njit(cache=True)
def costs(levels,best,size,out):
    if size<=0 or levels.get(best,0)!=size:
        out[:]=-2
        return
    cumulative=0
    units=0
    for steps in range(501):
        loc=best-steps*TICK
        quantity=min(4-units,levels.get(loc,0))
        for _ in range(quantity):
            units+=1
            cumulative+=abs(loc)
            if units>=2:
                out[units-2]=cumulative
        if units==4:
            return


@njit(cache=True)
def reconstruct_four(action,side,px,size,oid,requested,bid,ask,bs,az):
    # Same signed price map and raw A/M/C/R book semantics as the 2-lot decoder.
    # Return integer total costs, preserving exact thirds for the sweep of three.
    orders=Dict.empty(types.int64,PAIR)
    levels=Dict.empty(types.int64,types.int64)
    bp=np.full((len(requested),3),-1,np.int64);ap=np.full((len(requested),3),-1,np.int64)
    k=0
    for i in range(requested[-1]+1):
        a=action[i];oid_i=oid[i]
        if a==82:
            orders.clear();levels.clear()
        elif a in (65,77,67):
            if oid_i in orders:
                loc,qty=orders[oid_i]
                remove=min(qty,size[i]) if a==67 else qty
                levels[loc]-=remove
                if qty==remove:
                    del orders[oid_i]
                else:
                    orders[oid_i]=(loc,qty-remove)
            if a!=67 and size[i]>0 and side[i] in (66,65):
                loc=px[i] if side[i]==66 else -px[i]
                orders[oid_i]=(loc,size[i]);levels[loc]=levels.get(loc,0)+size[i]
        if i==requested[k]:
            costs(levels,bid[k],bs[k],bp[k])
            costs(levels,-ask[k],az[k],ap[k])
            k+=1
            if k==len(requested):
                break
    return bp,ap


class SweepMarket(Market):
    def __init__(self,source,rows,tape):
        super().__init__(source)
        raw=pq.read_table(ROOT/"market"/source["key"]/"quotes.parquet",columns=["available_ns"])["available_ns"].to_numpy()
        ends=np.flatnonzero((tape["flags"]&128)!=0)
        np.testing.assert_array_equal(raw,tape["ts"][ends])
        last=np.r_[np.flatnonzero(np.diff(raw)),len(raw)-1]
        needed=np.zeros(len(self.t),bool)
        for r in rows:
            if r.reason=="stop":
                l=self.t.searchsorted(r.exit_ns)
                h=self.t.searchsorted(min(r.support_end_ns,r.visit_ns+901*NS),"right")
                needed[l:h]=True
        # Each slice ends at the last verified native quote in the original segment.
        self.ix=np.flatnonzero(needed)
        self.sweeps={}
        if len(self.ix):
            ix=self.ix
            bp,ap=reconstruct_four(tape["action"],tape["side"],tape["price"],tape["size"],tape["order_id"],
                ends[last[ix]],np.rint(self.bid[ix]*NS).astype(np.int64),np.rint(self.ask[ix]*NS).astype(np.int64),
                self.bid_size[ix],self.ask_size[ix])
            assert np.all(bp!=-2) and np.all(ap!=-2), f"Raw top mismatch on {source['date']}"
            self.sweeps={-1:bp,1:ap}

    def executable(self,i,side,size):
        if size==1:
            return (self.ask if side==1 else self.bid)[i]
        k=self.ix.searchsorted(i)
        assert k<len(self.ix) and self.ix[k]==i
        gross=self.sweeps[side][k,size-2]
        return gross/(NS*size) if gross>=0 else np.nan

    def leg(self,r,decision,side,size,risk,deadline):
        latency=r.latency_ms*1_000_000
        end=self.t.searchsorted(r.support_end_ns,"right")
        i=self.t.searchsorted(decision+latency)
        if decision+latency>=deadline:
            return "deadline",decision,0.,np.nan,-1
        if i>=end or self.t[i]-decision>NS:
            return "unknown",decision,np.nan,np.nan,-1
        opened=int(self.t[i])
        if opened>=deadline:
            return "deadline",deadline,0.,np.nan,-1
        paid=self.executable(i,side,size)
        if not np.isfinite(paid):
            return "unknown",opened,np.nan,np.nan,-1
        marks=self.bid if side==1 else self.ask
        due=min(deadline,opened+120*NS)
        right=min(self.t.searchsorted(due),end)
        delta=(marks[i:right]-paid)*side
        hit=np.flatnonzero((delta<=-risk+1.e-8)|(delta>=2*risk-1.e-8))
        reason="timer"
        if len(hit):
            j=hit[0]
            trigger=self.t[i+j]
            if trigger+latency<due:
                due=trigger+latency
                reason="stop" if delta[j]<0 else "target"
        k=self.t.searchsorted(due)
        if k>=end or self.t[k]-due>NS:
            return "unknown",opened,np.nan,paid,opened
        exit_px=self.executable(k,-side,size)
        if not np.isfinite(exit_px):
            return "unknown",opened,np.nan,paid,opened
        return reason,int(self.t[k]),(exit_px-paid)*side*size,paid,opened


def member_job(job):
    member,sources,frame=job
    wanted=[];lookup={s["date"]:s for s in sources}
    folder=OUT/"depth_series_days"
    for src in sources:
        meta=json.loads((ROOT/"market"/src["key"]/"manifest.json").read_text())["input"]
        wanted.append(dict(key=src["date"],**{k:meta[k] for k in ("first_ordinal","last_ordinal","route","records")}))
    for date,tape in capture_tapes(member["archive"],member["member"],wanted,block_records=262144):
        rows=list(reserved(frame[frame.date.eq(date)]))
        market=SweepMarket(lookup[date],rows,tape)
        out=[];attempts=[]
        for r in rows:
            for arm in ARMS:
                meta=dict(date=date,episode_id=r.episode_id,visit_ns=r.visit_ns,arm=arm,
                          latency_ms=r.latency_ms,first_reason=r.reason)
                recap,actions=replay(r,market,arm)
                out.append(dict(meta,**recap,verified_groups=len(market.ix)))
                for action in actions:
                    if action["fill_ns"]>=0 and np.isfinite(action["increment"]):
                        action["exit_px"]=action["fill_price"]+action["side"]*action["increment"]/action["size"]
                    attempts.append(dict(meta,**action))
        for kind,items in (("attempts",attempts),("paths",out)):
            file=folder/(date+"_"+kind+".parquet");tmp=file.with_suffix(".partial")
            pd.DataFrame(items).to_parquet(tmp,index=False);tmp.replace(file)
        print(date,len(rows),len(market.ix),flush=True)


def grade(dates):
    folder=OUT/"depth_series_days"
    def cat(kind):
        return pd.concat([pd.read_parquet(folder/(d+"_"+kind+".parquet")) for d in dates],ignore_index=True)
    paths=cat("paths");attempts=cat("attempts")
    paths.to_parquet(OUT/"depth_series_paths.parquet",index=False)
    attempts.to_parquet(OUT/"depth_series_attempts.parquet",index=False)
    old=pd.read_parquet(OUT/"series_paths.parquet")
    matched=paths.merge(old.query("split=='test' and latency_ms==100")[["episode_id","arm","cash","attempts"]],
        on=["episode_id","arm"],suffixes=("","_original"),validate="one_to_one")
    assert len(matched)==len(paths)
    units=matched[matched.arm.isin(["once","instant_flat","retest_semantic"])]
    np.testing.assert_allclose(units.cash,units.cash_original,atol=1e-7,equal_nan=True)
    np.testing.assert_array_equal(units.attempts,units.attempts_original)
    legacy_legs=pd.read_parquet(OUT/"series_attempts.parquet")
    legacy_legs=legacy_legs.query("split=='test' and latency_ms==100 and attempt==2")
    second=attempts[attempts.attempt.eq(2)].merge(
        legacy_legs[["episode_id","arm","signal_ns","size","side"]],on=["episode_id","arm"],
        validate="one_to_one",suffixes=("","_original"))
    assert len(second)==attempts.attempt.eq(2).sum()
    for feature in ("signal_ns","size","side"):
        np.testing.assert_array_equal(second[feature],second[feature+"_original"])
    checks=dict(days=paths.date.nunique(),slots=paths.episode_id.nunique(),branch_paths=len(paths),
                supported_native_quote_groups=int(paths.groupby("date").verified_groups.first().sum()),
                unchanged_fixed_unit_paths=len(units),identical_second_decisions=len(second),
                cost="marketable sweep of displayed prices after latency, zero extra commission; trigger on L1 as original")
    (OUT/"depth_series_audit.json").write_text(json.dumps(checks,indent=2),encoding="utf8")
    stats=[];paired=[]
    def describe(g,legs):
        # Chronological closed-equity drawdown on jointly supported dates.
        q=g.sort_values("visit_ns");active=legs[legs.fill_ns.ge(0) & legs.episode_id.isin(q.episode_id)]
        eq=np.r_[0.,q.cash.cumsum().to_numpy()]
        losses=q[q.first_reason.eq("stop")]
        d=dict(days=q.date.nunique(),n=len(q),cash=q.cash.sum(),extra=q.increment.sum(),
            stops=len(losses),recovered=(losses.cash>0).sum(),third=(q.attempts==3).sum(),
            closed_dd=(np.maximum.accumulate(eq)-eq).max(),worst=q.cash.min(),p05=q.cash.quantile(.05),
            below_7r=(q.cash < -q.budget-1e-8).sum(),worst_r=(q.cash/(q.budget/7)).min())
        for size in (1,2,3,4):d["followups_qty"+str(size)]=active["size"].eq(size).sum()
        return d
    for arm,g in paths.groupby("arm"):
        complete=~g.date.isin(g.loc[g.cash.isna(),"date"])
        a=attempts[attempts.arm.eq(arm)]
        stats.append(dict(arm=arm,total=len(g),all_days=g.date.nunique(),unknown=g.cash.isna().sum(),
                          **describe(g[complete],a)))
        if arm.endswith("double"):
            fixed= "instant_flat" if arm=="instant_double" else "retest_semantic"
            for ctrl in ("once",fixed,"instant_double" if arm!="instant_double" else "retest_semantic_double"):
                ref=paths[paths.arm.eq(ctrl)].set_index("episode_id")
                keep=complete & ~g.date.isin(ref.loc[ref.cash.isna(),"date"])
                selected=g[keep];other=ref.loc[selected.episode_id].reset_index()
                delta=selected.cash.to_numpy()-other.cash.to_numpy()
                lo,hi=day_interval(delta,selected.date)
                paired.append(dict(arm=arm,control=ctrl,delta=delta.sum(),mean=delta.mean(),lo=lo,hi=hi,
                       **{"arm_"+k:v for k,v in describe(selected,a).items()},
                       **{"control_"+k:v for k,v in describe(other,attempts[attempts.arm.eq(ctrl)]).items()}))
    pd.DataFrame(stats).to_csv(OUT/"depth_series_accounts.csv",index=False)
    pd.DataFrame(paired).to_csv(OUT/"depth_series_paired.csv",index=False)
    print("Compared",len(paths),"paths and",len(attempts),"follow-ups,",paths.groupby("date").verified_groups.first().sum(),"verified quotes")


def main(workers):
    fills=pd.read_parquet(BASE/"fills.parquet").query("split=='test' and latency_ms==100")
    sources=json.loads((CACHE.parent/"sources.json").read_text())
    members={m["key"]:m for m in json.loads((ROOT/"run_config.json").read_text())["members"]}
    dates=sorted(fills.date.unique());folder=OUT/"depth_series_days";folder.mkdir(exist_ok=True)
    groups={}
    for s in sources:
        if s["date"] in dates and not (folder/(s["date"]+"_paths.parquet")).exists():
            groups.setdefault(s["key"].split("/")[0],[]).append(s)
    jobs=[(members[key],rows,fills[fills.date.isin([s["date"] for s in rows])]) for key,rows in groups.items()]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(member_job,jobs))
    grade(dates)


def reference_check():
    from experiments.amplitude_trailing_v1.passive_native_audit import raw_tape
    from spectrum.market.acceptance import ReferenceBook

    attempts=pd.read_parquet(OUT/"depth_series_attempts.parquet")
    legs=attempts[(attempts["size"]==4) & attempts.increment.notna() & (attempts.fill_ns>=0)]
    sources={s["date"]:s for s in json.loads((CACHE.parent/"sources.json").read_text())}
    members={m["key"]:m for m in json.loads((ROOT/"run_config.json").read_text())["members"]}
    receipt=[]
    for month in ("06","08"):
        for date,day_legs in legs[legs.date.str[5:7].eq(month)].groupby("date",sort=True):
            s=sources[date];folder=ROOT/"market"/s["key"]
            q=pd.read_parquet(folder/"quotes.parquet",
                              columns=["available_ns","source_ordinal","ask_size","bid_size"])
            clock=q.drop_duplicates("available_ns",keep="last").set_index("available_ns")
            candidates={}
            for r in day_legs.itertuples():
                for t,sign,px in ((r.fill_ns,r.side,r.fill_price),(r.out_ns,-r.side,r.exit_px)):
                    if clock.at[t,"ask_size" if sign==1 else "bid_size"]<4:
                        candidates[(t,sign)]=px
            keys=sorted(candidates)[:3]
            if len(keys)<3:continue
            cap=json.loads((folder/"manifest.json").read_text())["input"]
            def check(label,ok):
                if not ok:raise AssertionError(label)
            raw=raw_tape(members[s["key"].split("/")[0]],cap,q,check)
            book=ReferenceBook({});start=0
            for t,side in keys:
                end=raw["ord"].searchsorted(clock.at[t,"source_ordinal"],"right")
                for rec in raw[start:end]:
                    book.feed(rec,int(rec["ord"]))
                start=end
                levels=book.levels[b'A' if side==1 else b'B']
                needed=4;cost=0;fills=[]
                for price in sorted(levels,reverse=side==-1):
                    take=min(levels[price],needed)
                    cost+=price*take;needed-=take;fills.append((price/NS,int(take)))
                    if not needed:break
                assert not needed and len(fills)>=2
                np.testing.assert_allclose(cost/(4*NS),candidates[(t,side)],atol=1.e-7,rtol=0.)
                receipt.append(dict(date=date,clock_ns=int(t),side=int(side),levels=fills,vwap=cost/(4*NS)))
            break
    assert len(receipt)==6
    (OUT/"depth_series_reference.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")
    print("Independent book matched all six four-lot market sweeps.")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--workers",type=int,default=3)
    cli.add_argument("--reference",action="store_true")
    args=cli.parse_args()
    if args.reference:reference_check()
    else:main(args.workers)
