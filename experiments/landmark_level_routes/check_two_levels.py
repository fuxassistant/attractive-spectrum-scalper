"""Reconstruct standing triggers and market fills directly on the original quote publications."""
import json
import numpy as np
import pandas as pd
from experiments.small_take_player.inputs import book
from .build import OUT,MIN
from .paths import LAT,NS


def check(filename):
    f=pd.read_parquet(OUT/filename)
    active=f[f.target_ns>=0]
    assert (active.source_ns<=active.now).all() and (active.target_ns<=active.now).all()
    assert (active.now<=active.signal).all() and (active.signal<active.deadline).all()
    assert not f.duplicated(["now","bank","rule"]).any()
    for strat in ("route","mirror","fixed","fixed_mirror"):
        status=f[strat+"_status"]
        assert status.isin([-1,0,1,2,3]).all()
        assert f[strat+"_cash"].notna().equals(status.gt(0))
        assert (f.loc[status<=0,strat+"_end"]==-1).all()
        for _,account in f[status>0].groupby(["bank","rule"]):
            account=account.sort_values("now")
            exits=account[strat+"_end"].to_numpy();signals=account.signal.to_numpy()
            assert (exits>=signals+2*LAT).all() and (exits<=account.deadline.to_numpy()+LAT).all()
            assert (signals[1:]>=exits[:-1]).all()
    checked=0
    for day in ("2025-10-15","2026-01-14","2026-07-23","2026-08-06","2026-08-19","2026-09-04","2026-09-11","2026-09-22"):
        samples=active[(active.day==day)&(active.route_status>0)]
        if not len(samples):
            continue
        q=book(day)
        t=q.available_ns.to_numpy()
        bid=q.bid_nano.to_numpy()/1e8
        ask=q.ask_nano.to_numpy()/1e8
        good=q.valid.to_numpy()&(ask>bid)&(bid>0)&q.bid_size.gt(0).to_numpy()&q.ask_size.gt(0).to_numpy()
        for r in samples.sample(min(8,len(samples)),random_state=64071).itertuples():
            at=t.searchsorted(r.signal,"right")-1
            mid=(bid[at]+ask[at])/2
            i=t.searchsorted(r.signal+LAT,"right")-1
            j=t.searchsorted(min(r.deadline,r.signal+15*MIN),"left")
            for strat in ("route","mirror","fixed","fixed_mirror"):
                code=getattr(r,strat+"_status")
                if code<=0:
                    continue
                follow=strat in ("route","fixed")
                side=r.trade_side if follow else -r.trade_side
                paid=ask[i] if side>0 else bid[i]
                if strat.startswith("fixed"):
                    target,stop=paid+side*20,paid-side*20
                else:
                    target=r.target_bin*5-r.trade_side*5
                    stop=r.bin*5-r.trade_side*20
                    if not follow:
                        target,stop=2*mid-target,2*mid-stop
                liquid=bid if side>0 else ask
                trigger=np.flatnonzero((side*(liquid[i:j]-target)>=0)|(side*(liquid[i:j]-stop)<=0))
                when=max(r.signal+LAT,t[i+trigger[0]]) if len(trigger) else min(r.deadline,r.signal+15*MIN)
                due=when+LAT
                k=t.searchsorted(due,"right")-1
                assert due==getattr(r,strat+"_end") and good[i:k+1].all(),(
                    filename,day,r.rid,strat,side,r.signal,target,stop,paid,due,getattr(r,strat+"_end"),r.target_bin,r.bin)
                assert np.all(np.diff(t[i:k+1])<=15*NS) and q.epoch.iat[i]==q.epoch.iat[k]
                assert abs(side*(liquid[k]-paid)/10-getattr(r,strat+"_cash"))<1e-8
                checked+=1
    return dict(opportunities=len(f),fixed_targets=len(active),executions_rebuilt=checked)


if __name__=="__main__":
    result={s:check(s+"_ledger.parquet") for s in ("two_level","weekly_walls")}
    (OUT/"two_level_verification.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result)
