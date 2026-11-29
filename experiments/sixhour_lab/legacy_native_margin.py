"""Retest a fee-sized Q margin using the observed GC quote and a carried GC account."""
import argparse
from datetime import datetime, timezone
import json
import time

import numpy as np
import pandas as pd

from .legacy import RESULT, SCRATCH
from .legacy_actor_gc import native
from .legacy_gc import DEST, upstream
from .weekly import scores


ARMS = {"no_margin": (0.,0.,False), "halfspread": (1.,0.,False),
        "two_halfspreads": (2.,0.,False), "halfspread_open": (1.,0.,True),
        "fixed_0225": (1.,.225,False)}
PERIODS = [("all","2025-10-01","2026-09-10"),("cal","2026-04-01","2026-05-31"),
           ("test","2026-06-01","2026-09-01"),("september_common","2026-09-02","2026-09-10")]


def run(seed, fee, until, depth_path=None, tag="native_margin",flat_first=False,market_file=None,source_key=None,
        account_mode="continuous_tape",foreign_file=None,published_costs=None,trace_arm=None,fee_signal=None,
        action_price_file=None):
    key = source_key or f"seed{seed}_oneway{fee:g}"
    target = DEST/key
    target.mkdir(parents=True,exist_ok=True)
    if (target/(tag+"_scores.csv")).exists():
        return
    while not (RESULT/key/"metrics.csv").exists() or not (DEST/"schedule.parquet").exists():
        if datetime.now(timezone.utc)>=until:
            return
        time.sleep(25)
    data=upstream(key)
    import torch
    from poi_strategy.config import Config
    from poi_strategy.learner import ActionValue, embeddings, head_arrays
    src=SCRATCH/key
    cfg=Config(**json.loads((src/"run_contract.json").read_text())["config"])
    norm=json.loads((src/"normalizer.json").read_text())
    cs=data.manifest["feature_names"]
    network=ActionValue(cs,range(len(cs)),data.manifest["ordered_visit_features"],
                        np.array(norm["mean"],np.float32),np.array(norm["std"],np.float32))
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    network=network.to(device).eval()
    market=pd.read_parquet(DEST/"schedule.parquet" if market_file is None else market_file)
    foreign=None if foreign_file is None else pd.read_parquet(foreign_file)
    arms=dict(ARMS)
    differentiated={}
    if action_price_file is not None:
        prices=pd.read_parquet(action_price_file)
        assert prices.available_ms.is_unique and len(prices)==len(market)
        market=market.merge(prices,on="available_ms",validate="one_to_one")
        modes={c.split("__")[0] for c in prices if "__" in c}
        for mode in modes:
            differentiated[mode]=[mode+"__"+side for side in ("sell1","sell2","buy1","buy2")]
            arms[mode]=(1.,0.,False)
    if published_costs is not None:
        costs=pd.read_parquet(published_costs)
        assert costs.available_ms.is_unique and len(costs)==len(market)
        market=market.merge(costs,on="available_ms",validate="one_to_one")
        arms.update({name:(1.,0.,False) for name in costs if name!="available_ms"})
    if depth_path is not None:
        depth=pd.read_parquet(depth_path)
        depth["usable_sell_2"]=depth.sell_vwap_2.where(depth.sell_known)
        depth["usable_buy_2"]=depth.buy_vwap_2.where(depth.buy_known)
        assert depth.available_ms.is_unique
        market=market.merge(depth[["available_ms","usable_sell_2","usable_buy_2"]],
                            on="available_ms",validate="one_to_one")
    weeks=pd.read_csv(src/"weekly_results.csv").query("policy=='enriched_adaptive'").sort_values("start_ms")
    values={arm:cfg.initial_equity for arm in arms}
    records=[]
    traces=[]
    previous_day=None
    ref_dates=None
    if account_mode!="continuous_tape":
        history=pd.read_parquet(RESULT/"seed31_oneway0.1/realized_days.parquet",columns=["day","model"])
        ref_dates=np.unique(history.loc[history.model.eq("enriched_adaptive"),"day"].to_numpy(dtype="datetime64[D]"))
    for w in weeks.itertuples():
        g=market[market.available_ms.between(w.start_ms,w.end_ms,inclusive="left")].reset_index(drop=True)
        if g.empty:
            continue
        ids=data.time.searchsorted(g.available_ms.to_numpy())
        assert np.array_equal(data.time[ids],g.available_ms.to_numpy())
        folder=src/"weeks"/w.week
        network.load_state_dict(torch.load(folder/"adaptive.pt",weights_only=True,map_location=device))
        if foreign is None and fee_signal is None:
            emb=embeddings(network,data,ids)
        else:
            from types import SimpleNamespace
            x=np.array(data.X[ids],copy=True)
            if foreign is not None:
                indices=foreign.available_ms.searchsorted(g.available_ms.to_numpy())
                assert np.array_equal(foreign.available_ms.to_numpy()[indices],g.available_ms.to_numpy())
                x[:,179:215]=foreign.iloc[indices,1:].to_numpy(np.float32)
            if fee_signal is not None:
                assert cs[-1]=="expected_one_way_cost_level"
                if fee_signal=="quote":
                    current_cost=(g.dec_ask-g.dec_bid)/2
                else:
                    current_cost=float(fee_signal)
                x[:,-1]=np.clip((current_cost-.225)/.025,-1.,1.)
            emb=embeddings(network,SimpleNamespace(X=x),np.arange(len(x)))
        head=head_arrays(network)
        for day,z in g.groupby("day",sort=False):
            now=np.datetime64(day,"D")
            new_chain=previous_day is None or np.busday_count(previous_day,now)>1
            if ref_dates is not None:
                new_chain=previous_day is None or ref_dates.searchsorted(now)-ref_dates.searchsorted(previous_day)>1
            if account_mode=="daily_clock":
                new_chain=True
            if new_chain:
                values={arm:cfg.initial_equity for arm in arms}
            sel=z.index.to_numpy()
            tape=tuple(z[n].to_numpy() for n in ("dec_bid","dec_ask","fill_bid","fill_ask","dec_seg","fill_seg","fill_bsize","fill_asize"))
            for arm,(m,p,exempt) in arms.items():
                first=values[arm]
                if not np.isfinite(first):
                    records.append(dict(arm=arm,day=day,net=np.nan,quoted=np.nan,orders=np.nan,turnover=np.nan,
                        breaks_held=np.nan,thin=np.nan,stale=np.nan,half_spreads=np.nan,extra_depth_cost=np.nan,
                        start_capital=np.nan,calendar_restart=False,account_reset_after=False,first_mark=int(z.available_ms.iloc[0]),
                        last_mark=int(z.available_ms.iloc[-1])))
                    continue
                depth_args=(None,None) if depth_path is None else (
                    z.usable_sell_2.to_numpy(float),z.usable_buy_2.to_numpy(float))
                price_margin=z[arm].to_numpy(float) if arm not in ARMS and arm not in differentiated else None
                price_matrix=z[differentiated[arm]].to_numpy(float) if arm in differentiated else None
                result=native(emb[sel],*tape,data.eligible[ids[sel]],data.phase[ids[sel]],*head,
                              first,cfg.initial_equity,cfg.minimum_equity,cfg.max_leverage,m,p,exempt,
                              *depth_args,flat_first,price_margin,price_matrix)
                pnl,orders,qty,gaps,thin,missing,spread,acts=result
                if arm==trace_arm:
                    if not ((z.dec_seg>=0)&(z.fill_seg==z.dec_seg)&(z.fill_bsize>=1)&(z.fill_asize>=1)).all():
                        raise ValueError("trace requires a verified execution quote on every parent clock")
                    if not flat_first or account_mode!="daily_clock":
                        raise ValueError("one-unit trace requires flat-first and an explicit daily starting account")
                    tr=z.copy()
                    tr["checkpoint"]=w.week
                    tr["phase"]=data.phase[ids[sel]]
                    tr["atr_prior20"]=data.atr[ids[sel]]
                    tr["previous_position"]=np.r_[0,acts[:-1]]
                    tr["position"]=acts
                    tr["fill_ms"]=tr.available_ms+100
                    tr["change"]=tr.position-tr.previous_position
                    tr["order_price"]=np.select([tr.change>0,tr.change<0],[tr.fill_ask,tr.fill_bid],default=np.nan)
                    tr["parent_day_known"]=np.isfinite(pnl)
                    tr["parent_day_cash"]=pnl
                    if np.isfinite(pnl):
                        assert abs(-np.nansum(tr.change*tr.order_price)-pnl)<1e-6
                    traces.append(tr)
                known=np.isfinite(pnl) and not (gaps or thin)
                if account_mode!="continuous_tape":
                    # No order or stop can trigger between two M3 evaluations.
                    # A published stale quote at an evaluation explicitly gates
                    # submissions, while a missing in-transit fill remains unknown.
                    known=np.isfinite(pnl) and not thin
                walk=0.
                if depth_path is not None and np.isfinite(pnl):
                    change=np.diff(np.r_[0,acts])
                    buy=change==2
                    sell=change==-2
                    walk=2*((z.usable_buy_2[buy]-z.fill_ask[buy]).sum()+
                            (z.fill_bid[sell]-z.usable_sell_2[sell]).sum())
                    assert walk>=-1e-6
                # Following an unknown account increment, the next date begins
                # a new independent replay rather than compounding a guessed result.
                values[arm]=first+pnl if known else (np.nan if account_mode=="spell_clock" else cfg.initial_equity)
                records.append(dict(arm=arm,day=day,net=pnl if known else np.nan,
                    quoted=pnl,orders=orders,turnover=qty,breaks_held=gaps,thin=thin,
                    stale=missing,half_spreads=spread,extra_depth_cost=walk,start_capital=first,calendar_restart=new_chain,
                    account_reset_after=not known,first_mark=int(z.available_ms.iloc[0]),
                    last_mark=int(z.available_ms.iloc[-1])))
            previous_day=now
    df=pd.DataFrame(records)
    df.to_csv(target/(tag+"_days.csv"),index=False)
    if trace_arm is not None:
        temp=target/(tag+"_trace.partial")
        pd.concat(traces,ignore_index=True).to_parquet(temp,index=False)
        temp.replace(target/(tag+"_trace.parquet"))
    summarize_daily(df).to_csv(target/(tag+"_scores.csv"),index=False)
    print(key, "native margin", len(df), "arm-days",flush=True)


def summarize_daily(df):
    df=df.assign(day=pd.to_datetime(df.day))
    res=[]
    for split,left,right in PERIODS:
        g=df[df.day.between(left,right)]
        if g.empty:
            continue
        p=g.pivot(index="day",columns="arm",values="net")
        for arm,sub in g.groupby("arm"):
            q=sub.set_index("day")
            paired=p["no_margin"].notna() & p[arm].notna()
            for support,col in (("strict","net"),("top","quoted"),("same_strict_days","net")):
                if support=="same_strict_days":
                    # Keep the whole calendar and mark each unpaired date unknown.
                    net=q[col].where(paired)
                else:
                    net=q[col]
                fills=q.orders.where(paired) if support=="same_strict_days" else q.orders
                if support=="same_strict_days":
                    assert net.count()==paired.sum()
                baseline=p.loc[paired,"no_margin"]
                gain=p.loc[paired,arm]-baseline
                stats=scores(net,fills)
                res.append(dict(split=split,arm=arm,support=support,paired_known_days=int(paired.sum()),
                    paired_gain=gain.sum(),paired_positive_days=(gain>0).sum(),**stats))
    return pd.DataFrame(res)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--until",required=True)
    args=parser.parse_args()
    for c in (.1,.225):
        run(31,c,datetime.fromisoformat(args.until))
