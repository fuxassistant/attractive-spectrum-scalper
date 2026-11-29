"""Transfer historical spot M3 instructions at their own clocks to native GC BBO."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
import os
import sys
import time
import numpy as np
import pandas as pd
from .legacy import SCRATCH,RESULT,REPO
from .weekly import scores
from experiments.adaptive_poi_route.build import catalog
from experiments.small_take_player.inputs import book

DEST=RESULT/"gc_transfer"
NS=10**9


def upstream(source_key=None):
    cache=SCRATCH/"numba_cache"
    cache.mkdir(parents=True,exist_ok=True)
    os.environ["NUMBA_CACHE_DIR"]=str(cache)
    # The native replay imports Numba before the sibling package is requested.
    # Its live config must reflect the writable cache when decorators are loaded.
    import numba
    numba.config.CACHE_DIR=str(cache)
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(REPO/"src"))
    from poi_strategy.cache import Dataset
    prefix=source_key.split("_",1)[0] if source_key else "shared"
    family=prefix if prefix in ("correctday","paperhistory","paperstate","paperratio","delayedfeed","feecontext") else "shared"
    if prefix=="cautious":
        family="correctday"
    if prefix=="feecapcontrol":
        family="feecontext"
    return Dataset(SCRATCH/family/"cache",3)


def day_tape(day,source,clock,latencies=None):
    quotes=book(day)
    t=quotes.available_ns.to_numpy()
    b=quotes.bid_nano.to_numpy()/1e9;a=quotes.ask_nano.to_numpy()/1e9
    bs=quotes.bid_size.to_numpy();ask_size=quotes.ask_size.to_numpy()
    epoch=quotes.epoch.to_numpy()
    good=quotes.valid.to_numpy()&(b>0)&(a>b)&(bs>0)&(ask_size>0)
    breaks=np.r_[True,(np.diff(t)>15*NS)|(epoch[1:]!=epoch[:-1])|(good[1:]!=good[:-1])]
    segments=np.where(good,breaks.cumsum(),-1)
    f=pd.DataFrame(dict(day=day,symbol=source["symbol"],available_ms=clock))
    if latencies is None:
        latencies={"dec":0,"fill":100}
    for label,latency_ms in latencies.items():
        when=clock*1_000_000+latency_ms*1_000_000
        idx=np.searchsorted(t,when,"right")-1
        safe=np.clip(idx,0,len(t)-1)
        ok=(idx>=0)&(when<=t[-1])&(when-t[safe]<=15*NS)&good[safe]
        f[label+"_seg"]=np.where(ok,segments[safe],-1)
        f[label+"_bid"]=np.where(ok,b[safe],np.nan);f[label+"_ask"]=np.where(ok,a[safe],np.nan)
        f[label+"_bsize"]=np.where(ok,bs[safe],0);f[label+"_asize"]=np.where(ok,ask_size[safe],0)
    return f


def market():
    DEST.mkdir(parents=True,exist_ok=True)
    target=DEST/"schedule.parquet"
    if target.exists():return
    data=upstream()
    src=catalog()
    fwd=json.loads((RESULT.parent.parent/"sixhour_forward/inputs/contract_census.json").read_text())
    src.update({v["date"]:v for v in fwd})
    mask=data.valid&data.train_candidate
    clocks=np.asarray(data.time[mask])
    def make(day):
        a=pd.Timestamp(day,tz="UTC").value//1_000_000
        lo,hi=clocks.searchsorted([a,a+86400000])
        x=clocks[lo:hi]
        x=x[x*1_000_000>=int(src[day]["selection_available_ns"])]
        return day_tape(day,src[day],x) if len(x) else None
    with ThreadPoolExecutor(2) as pool:
        frames=[r for r in pool.map(make,sorted(src)) if r is not None]
    f=pd.concat(frames,ignore_index=True)
    assert f.available_ms.is_monotonic_increasing and f.available_ms.is_unique
    f.to_parquet(target,index=False,compression="zstd")
    print("native clocks",len(f),f.day.nunique(),flush=True)


def transfer_day(df,fee):
    # Fixed commands are public outputs of a contemporaneous spot shadow policy.
    # Equal initial states isolate execution. Incomplete start/end positions are
    # reported separately from the externally supplied source P&L.
    p=0;cash=spot_cash=0.;fees=0.;fills=turn=skips=insufficient=gaps=0
    ask_loss=0.;last_seg=-1;known=True
    starting=int(df.previous_position.iloc[0])
    for r in df.itertuples():
        desired=int(r.intended_position)
        if p and (r.dec_seg<0 or (last_seg>=0 and r.dec_seg!=last_seg)):gaps+=1
        if r.dec_seg<0:
            if p and desired!=p:known=False;break
            if not p and desired:skips+=1
            continue
        last_seg=r.dec_seg
        d=desired-p
        if not d:continue
        if r.fill_seg!=r.dec_seg:
            known=False;break
        fill=r.fill_ask if d>0 else r.fill_bid
        volume=r.fill_asize if d>0 else r.fill_bsize
        insufficient+=int(volume<abs(d))
        cash-=d*fill
        spot_cash-=d*r.fill_price+abs(d)*fee
        fees+=abs(d)*fee
        ask_loss+=abs(d)*(r.fill_ask-r.fill_bid)/2.
        p=desired;turn+=abs(d);fills+=int(p!=0)
        last_seg=r.fill_seg
    known=bool(known and p==0 and starting==0)
    parent_same=bool(starting==0 and df.position.iloc[-1]==0 and (df.intended_position==df.position).all())
    return dict(net=cash if known else np.nan,spot_matched=spot_cash if known else np.nan,
        gross_native=cash+ask_loss if known else np.nan,quoted_half_spreads=ask_loss if known else np.nan,
        fees_scenario=fees,fills=fills,turnover=turn,coverage_break_while_held=gaps,
        insufficient_touch_qty=insufficient,skipped_stale=skips,starting_spot_position=starting,
        ending_native_position=p,spot_parent=df.net_delta.sum(),parent_same=parent_same,
        strict=(cash if known and not(gaps or insufficient or skips) else np.nan))


def score(source,fee,until):
    save=DEST/source
    save.mkdir(exist_ok=True)
    if (save/"daily.csv").exists():return
    while not (RESULT/source/"metrics.csv").is_file():
        if datetime.now(timezone.utc)>=until:return
        time.sleep(25)
    weeks=SCRATCH/source/"weeks"
    schedule=pd.read_parquet(DEST/"schedule.parquet")
    results=[];summary=[]
    for model in ("core_frozen","enriched_frozen","enriched_adaptive","always_flat","always_long","always_short","bb_mechanical"):
        cols=["available_ms","intended_position","position","previous_position","net_delta","fill_price"]
        df=pd.concat([pd.read_parquet(p,columns=cols) for p in sorted(weeks.glob("*/"+model+"_decisions.parquet"))],ignore_index=True)
        panel=schedule.merge(df,on="available_ms",validate="one_to_one")
        daily=pd.DataFrame([dict(day=day,**transfer_day(p,fee)) for day,p in panel.groupby("day")]).assign(model=model)
        check=daily[daily.parent_same&daily.net.notna()&daily.skipped_stale.eq(0)]
        max_diff=(check.spot_matched-check.spot_parent).abs().max()
        for tag,a,b in (("all","2025-10-01","2026-09-10"),("cal","2026-04-01","2026-05-31"),
            ("test","2026-06-01","2026-09-01"),("sep","2026-09-02","2026-09-10")):
            g=daily[daily.day.between(a,b)].set_index("day")
            g.index=pd.to_datetime(g.index)
            for market_name,col in (("GC_quote","net"),("GC_one_contract_continuous","strict"),("spot_same_commands","spot_matched")):
                summary.append(dict(split=tag,market=market_name,model=model,parent_spot_reconciliation=max_diff,
                    reconciliation_days=len(check),**scores(g[col],g.fills)))
        results.append(daily)
    pd.DataFrame(summary).to_csv(save/"scores.csv",index=False)
    pd.concat(results).to_csv(save/"daily.csv",index=False)
    print("transferred",source,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--until",required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[31,73])
    p.add_argument("--costs",type=float,nargs="+",default=[.1,.225,.25,.2])
    a=p.parse_args()
    market()
    for seed in a.seeds:
        for fee in a.costs:score(f"seed{seed}_oneway{fee:g}",fee,datetime.fromisoformat(a.until))
