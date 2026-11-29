"""Prearmed replacement of a historical exit, without observing its fill in advance."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from numba import njit

from .origins import OUT
from .replay import load_native
from experiments.poi_route_risk.learn import interval
from experiments.poi_route_risk.prepare import NS, ROOT, clock, catalog


@njit(cache=True)
def _bracket(t,b,a,start,side,loss,gain,h):
    opened = a[start] if side==1 else b[start]
    old_mark = b[start] if side==1 else a[start]
    deadline = t[start]+h*NS
    low,floor = 0.,0.
    trigger = -1
    reason = 0
    for i in range(start,len(t)):
        price = b[i] if side==1 else a[i]
        net = (price-opened)*side
        old = (price-old_mark)*side
        low = min(low,net)
        floor = min(floor,old)
        if trigger>=0 and t[trigger]+100_000_000<deadline and t[i]>=t[trigger]+100_000_000:
            if t[i]-t[trigger]>NS:
                break
            return i,reason,low,floor
        if t[i]>=deadline:
            if t[i]-deadline>NS:
                break
            return i,3,low,floor
        if trigger<0 and (net<=-loss+1e-9 or net>=gain-1e-9):
            trigger = i
            reason = 1 if net<=-loss+1e-9 else 2
    return -1,0,np.nan,np.nan


def branch(t,b,a,bsize,asize,start,side,loss,gain,h):
    result = dict(close=0.,close_mae=0.,close_depth_ok=True)
    for direction,name in ((side,"same"),(-side,"opposite")):
        e,reason,low,floor = _bracket(t,b,a,start,direction,loss,gain,h)
        entered = a[start] if direction==1 else b[start]
        initial_mark = b[start] if direction==1 else a[start]
        price = np.nan if e<0 else (b[e] if direction==1 else a[e])
        qty = 0 if e<0 else (bsize[e] if direction==1 else asize[e])
        open_qty = asize[start] if direction==1 else bsize[start]
        fresh = (price-entered)*direction
        result[name+"_reason"] = ("unknown","stop","target","timer")[reason]
        result[name+"_exit_ns"] = -1 if e<0 else t[e]
        result[name+"_entry_size"] = open_qty
        result[name+"_exit_size"] = qty
        if name=="same":
            hold = (price-initial_mark)*direction
            result.update(hold=hold,new_same=fresh,add=hold+fresh,hold_mae=-floor,
                          add_mae=-(floor+low),hold_depth_ok=qty>=1,add_depth_ok=open_qty>=1 and qty>=2)
        else:
            result.update(reverse=fresh,reverse_mae=-low,reverse_depth_ok=open_qty>=2 and qty>=1)
    return result


def one_day(job):
    day,r,group = job
    file = ROOT/"market"/r["key"]/"quotes.parquet"
    close = clock(day,"17:00","America/New_York")
    tape = load_native(file,int(group.exit_ns.min()),min(close-1,int(group.exit_ns.max())+3602*NS))
    records = []
    for o in group.itertuples():
        start = tape.at(o.exit_ns,o.exit_px,o.side,"historical exit")
        end = min(tape.ends[tape.ends.searchsorted(start,side="right")],
                  tape.t.searchsorted(o.exit_ns+3602*NS,side="right"))
        window = slice(start,end)
        t,b,a = tape.t[window],tape.bid[window]/NS,tape.ask[window]/NS
        bs,ass = tape.bid_size[window],tape.ask_size[window]
        for minutes in (15,30,60):
            for rscale in (1,2):
                x = branch(t,b,a,bs,ass,0,o.side,rscale*o.g_risk,2*rscale*o.g_risk,minutes*60)
                records.append(dict(origin_id=o.origin_id,date=day,decision_ns=o.decision_ns,exit_ns=o.exit_ns,
                                    side=o.side,exit_kind=o.exit_kind,parent_cash=o.parent_cash,
                                    parent_width=o.width,split=o.split,h=minutes,rscale=rscale,**x))
    return records


def main():
    origins = pd.read_parquet(OUT/"origins.parquet")
    rows = origins[origins.joint_favorable|origins.cal_joint_favorable]
    cs = {r["date"]:r for r in catalog()}
    with ThreadPoolExecutor(3) as pool:
        jobs = [(d,cs[d],g) for d,g in rows.groupby("date")]
        raw = [x for batch in pool.map(one_day,jobs) for x in batch]
    result = pd.DataFrame(raw)
    result.to_parquet(OUT/"prearmed.parquet",index=False)
    audit(result)


ACTIONS = ("close","hold","reverse","add")


def audit(result):
    metrics,choices,blocks = [],[],[]
    from .origins import SOURCE
    scheduled = pd.read_parquet(SOURCE/"decisions.parquet").query("policy=='joint_favorable'")
    for (h,rscale),group in result.groupby(["h","rscale"]):
        dev = group[group.split=="cal"]
        test = group[group.split=="test"].copy()
        # Parent trigger type is known when the original bracket fires. Parent fill
        # and its monetary sign are deliberately excluded from this lookup.
        rule = {}
        for kind,g in dev.groupby("exit_kind"):
            common = g.dropna(subset=list(ACTIONS))
            means = common[list(ACTIONS)].mean()
            best = means.idxmax() if len(common)>=20 else "close"
            rule[kind] = best
            choices.append(dict(h=h,rscale=rscale,kind=kind,n=len(common),selected=best,
                                **{a:means.get(a,np.nan) for a in ACTIONS}))
        maps = {"cal_rule":rule,"flip_stop_add_target":{"stop":"reverse","target":"add"},
                "add_stop_flip_target":{"stop":"add","target":"reverse"}}
        for name,lookup in maps.items():
            act = test.exit_kind.map(lookup).fillna("close")
            test[name+"_action"] = act
            for field in ("","_mae","_depth_ok"):
                test[name+field] = np.select([act==a for a in ACTIONS],[test[a+field] for a in ACTIONS])
        mask = test[list(ACTIONS)].notna().all(axis=1)
        depth = mask & test.add_depth_ok & test.reverse_depth_ok
        scopes = [("all",test),("paired",test[mask]),("depth_paired",test[depth]),
                  ("parent_loss",test[mask & (test.parent_cash<0)]),
                  ("parent_gain",test[mask & (test.parent_cash>0)])]
        for (kind,gain),g in test[mask].groupby(["exit_kind",test.loc[mask,"parent_cash"].gt(0)]):
            scopes.append((kind+("_gain" if gain else "_loss"),g))
        for scope,sub in scopes:
            for action in (*ACTIONS,*maps):
                s = sub.dropna(subset=[action])
                lo,hi = interval(s[action].to_numpy(),s.date)
                metrics.append(dict(h=h,rscale=rscale,scope=scope,action=action,n=len(sub),known=len(s),
                                    positive=int((s[action]>0).sum()),increment=s[action].sum(),
                                    new_total=(s.parent_cash+s[action]).sum(),depth_ok=int(s[action+"_depth_ok"].sum()),
                                    mae_q90=s[action+"_mae"].quantile(.9),mean_increment=s[action].mean(),
                                    mean_lo=lo,mean_hi=hi))
        if h==30 and rscale==1:
            # A still-open extension can displace the next frozen parent entry.
            account = scheduled[["decision_ns"]].merge(test,on="decision_ns",how="left",validate="one_to_one")
            for a in (*ACTIONS,*maps):
                next_free = -1
                skipped = n_unknown = 0
                cash = 0.
                for _,row in account.sort_values("decision_ns").iterrows():
                    if row.decision_ns<=next_free:
                        skipped+=1
                        continue
                    if pd.isna(row.origin_id):
                        n_unknown+=1
                        next_free = row.decision_ns+(3602 + (0 if a=="close" else h*60+1))*NS
                        continue
                    use = row[a+"_action"] if a in maps else a
                    next_free = row.exit_ns if use=="close" else row["opposite_exit_ns" if use=="reverse" else "same_exit_ns"]
                    if next_free<0:
                        next_free = row.exit_ns+(h*60+1)*NS
                    if np.isfinite(row[use]):
                        cash+=row.parent_cash+row[use]
                    else:
                        n_unknown+=1
                blocks.append(dict(action=a,scheduled=len(account),skipped=skipped,unknown=n_unknown,known_total=cash))
    pd.DataFrame(metrics).to_csv(OUT/"prearmed_outcomes.csv",index=False)
    pd.DataFrame(choices).to_csv(OUT/"prearmed_calibration.csv",index=False)
    pd.DataFrame(blocks).to_csv(OUT/"prearmed_slots.csv",index=False)


if __name__=="__main__":
    main()
