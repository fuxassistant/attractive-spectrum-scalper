"""Transfer daily refits intact and verify their spot account against the saved OOS decisions."""
import argparse
from datetime import datetime,timezone
import json
import time

import numpy as np
import pandas as pd

from .legacy import RESULT,SCRATCH
from .legacy_actor_gc import native
from .legacy_gc import DEST,upstream
from .legacy_turnover import replay


def evaluate(key,training,mode,until):
    save=RESULT/(key+"_daily_matched_export")
    target=save/(mode+"_accounts.csv")
    if target.is_file():
        return
    depth=RESULT.parents[1]/"sixhour_exit/legacy_depth/schedule_depth.parquet"
    while not (save/"status.json").is_file() or (mode=="depth" and not depth.is_file()):
        if datetime.now(timezone.utc)>=until:
            return
        time.sleep(30)
    if not json.loads((save/"status.json").read_text())["all_done"]:
        return
    data=upstream()
    f=pd.read_parquet(DEST/"schedule.parquet")
    if mode=="depth":
        q=pd.read_parquet(depth,columns=["available_ms","sell_vwap_2","buy_vwap_2","sell_known","buy_known"])
        q["sell_vwap_2"]=q.sell_vwap_2.where(q.sell_known)
        q["buy_vwap_2"]=q.buy_vwap_2.where(q.buy_known)
        f=f.merge(q,on="available_ms",validate="one_to_one")
    tape={d:z for d,z in f.groupby("day",sort=False)}
    values={}
    records=[]
    old=pd.read_csv(save/"daily.csv").set_index("date")
    last=None
    source=SCRATCH/(key+"_daily_matched_export")
    for path in sorted(source.glob("*.npz")):
        day=path.stem
        now=np.datetime64(day,"D")
        with np.load(path,allow_pickle=False) as pack:
            e=pack["emb"]
            head=tuple(pack[n] for n in ("w1","b1","w2","b2"))
            clock=pack["time"]
            assert pack["latest"]<clock.min() and pack["cutoff"]<=clock.min()
            ids=data.time.searchsorted(clock)
            assert np.array_equal(data.time[ids],clock)
            spot_args=tuple(np.asarray(x[ids]) for x in (data.close,data.fill,data.next_close,
                                                     data.fill_contiguous,data.eligible,data.phase))
            if mode=="flat":
                for name,m,slow in (("spot_parent",0.,False),("spot_margin",1.,False),("spot_flat_parent",0.,True),
                                   ("spot_flat_margin",1.,True)):
                    eq,pos=values.get(name,(10000.,0))
                    new,p,net,opens,qty,_=replay(e,*spot_args,*head,eq,pos,10000.,training,100.,2.,10000.,m,
                                                 False,None,slow)
                    values[name]=new,p
                    if name=="spot_parent":
                        assert abs(new-old.loc[day,"equity"])<1e-5 and p==old.loc[day,"end_position"]
                    records.append(dict(day=day,arm=name,net=net.sum(),quoted=net.sum(),orders=opens.sum(),
                        turnover=qty.sum(),breaks_held=0,thin=0,stale=0,start_capital=eq))
            if day not in tape:
                continue
            z=tape[day]
            sel=clock.searchsorted(z.available_ms.to_numpy())
            assert np.array_equal(clock[sel],z.available_ms.to_numpy())
            fields=tuple(z[n].to_numpy() for n in ("dec_bid","dec_ask","fill_bid","fill_ask","dec_seg","fill_seg",
                                                    "fill_bsize","fill_asize"))
            restart=last is None or np.busday_count(last,now)>1
            two=(None,None) if mode=="flat" else (z.sell_vwap_2.to_numpy(),z.buy_vwap_2.to_numpy())
            for arm,margin,price in (("no_margin",0.,0.),("fixed_0225",1.,.225),("halfspread",1.,0.)):
                eq=10000. if restart else values.get(arm,10000.)
                res=native(e[sel],*fields,pack["eligible"][sel],pack["phase"][sel],*head,eq,10000.,100.,2.,
                    margin,price,False,*two,mode=="flat")
                net,opens,qty,breaks,thin,stale,_,_=res
                good=np.isfinite(net) and not(breaks or thin)
                values[arm]=eq+net if good else 10000.
                records.append(dict(day=day,arm=arm,net=net if good else np.nan,quoted=net,orders=opens,
                    turnover=qty,breaks_held=breaks,thin=thin,stale=stale,start_capital=eq))
            last=now
    table=pd.DataFrame(records)
    table.to_csv(target,index=False)
    native_days=table[~table.arm.str.startswith("spot_")]
    folder=DEST/key
    native_days.to_csv(folder/("daily_update_"+mode+"_days.csv"),index=False)
    if mode=="flat":
        import_metrics=RESULT/(key+"_daily_matched")/"daily.csv"
        if import_metrics.exists():
            parent=pd.read_csv(import_metrics).set_index("date")
            assert len(parent)==len(old)
            assert np.max(np.abs(old.equity-parent.equity))<1e-5
    print(key,mode,"daily replay complete",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--until",required=True)
    p.add_argument("--mode",choices=["depth","flat"],required=True)
    a=p.parse_args()
    for seed in (31,73):
        evaluate(f"seed{seed}_oneway0.225",.225,a.mode,datetime.fromisoformat(a.until))
