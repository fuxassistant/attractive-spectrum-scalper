"""Re-evaluate the original position-value head with executable GC account state."""
import argparse
from datetime import datetime,timezone
import json
import time
import numpy as np
import pandas as pd
from numba import njit
from .legacy import RESULT,SCRATCH
from .legacy_gc import DEST,upstream
from .weekly import scores


@njit
def native(emb,mark_bid,mark_ask,fill_bid,fill_ask,cs,fs,bs,az,eligible,phase,
           w1,b1,w2,b2,initial_anchor,training_initial,min_equity,max_leverage,
           margin=0.,fixed_cost=0.,free_exit=False,two_bid=None,two_ask=None,flat_first=False,
           cost_path=None,action_costs=None):
    cash=initial_anchor;pos=0;turn=entries=missing=insufficient=gaps=0
    same_seg=-1
    quoted_friction=0.
    acts=np.zeros(len(emb),np.int8)
    known=True
    for i in range(len(emb)):
        if pos and (cs[i]<0 or (same_seg>=0 and cs[i]!=same_seg)):gaps+=1
        if cs[i]<0:
            # Live rule: do not submit a new market order on a stale quote.
            missing+=1;acts[i]=pos;continue
        eq=cash+pos*(mark_bid[i] if pos>=0 else mark_ask[i])
        mid=(mark_bid[i]+mark_ask[i])/2
        x=np.zeros(68)
        x[:64]=emb[i];x[64+pos+1]=1.;x[67]=np.log(max(.01,min(100.,eq/training_initial)))
        q=w2@np.maximum(w1@x+b1,0.)+b2
        desired=pos;peak=q[pos+1]
        if phase[i]==0 or eq<=min_equity or mid>max_leverage*eq:desired=0;peak=q[1]
        for candidate in range(-1,2):
            allowed=candidate==0 or ((eligible[i] or candidate==pos) and phase[i]>0 and
                mid<=max_leverage*eq and eq>min_equity)
            extra=0.
            if margin and not (free_exit and candidate==0):
                cost=fixed_cost if fixed_cost>0 else (mark_ask[i]-mark_bid[i])*.5
                if cost_path is not None and np.isfinite(cost_path[i]):
                    cost=cost_path[i]
                if action_costs is not None and candidate!=pos:
                    delta=candidate-pos
                    col=(2 if delta>0 else 0)+(abs(delta)-1)
                    if np.isfinite(action_costs[i,col]):
                        cost=action_costs[i,col]
                extra=margin*abs(candidate-pos)*cost*10000./eq if eq>0. else 0.
            adjusted=q[candidate+1]-extra
            if allowed and adjusted>peak+1e-8:
                peak=adjusted;desired=candidate
        if flat_first and abs(desired-pos)==2:
            desired=0
        delta=desired-pos
        if delta:
            if cs[i]!=fs[i]:known=False;break
            price=fill_ask[i] if delta>0 else fill_bid[i]
            qty=az[i] if delta>0 else bs[i]
            if abs(delta)==2 and two_bid is not None and two_ask is not None:
                price=two_ask[i] if delta>0 else two_bid[i]
                if not np.isfinite(price):
                    insufficient+=1
                    known=False
                    break
            else:
                insufficient+=int(qty<abs(delta))
            cash-=delta*price
            turn+=abs(delta);entries+=int(desired!=0)
            quoted_friction+=abs(delta)*(fill_ask[i]-fill_bid[i])/2
        pos=desired;acts[i]=pos
        same_seg=cs[i]
    return (cash-initial_anchor if known and pos==0 else np.nan),entries,turn,gaps,insufficient,missing,quoted_friction,acts


def score(cost,seed,until):
    source=f"seed{seed}_oneway{cost:g}"
    save=DEST/source
    save.mkdir(parents=True,exist_ok=True)
    if (save/"actor_scores.csv").exists():return
    while not (RESULT/source/"metrics.csv").is_file() or not (DEST/"schedule.parquet").is_file():
        if datetime.now(timezone.utc)>=until:return
        time.sleep(30)
    data=upstream()
    import torch
    from poi_strategy.config import Config
    from poi_strategy.learner import ActionValue,embeddings,head_arrays
    from poi_strategy.replay import run_replay
    root=SCRATCH/source
    conf=Config(**json.loads((root/"run_contract.json").read_text())["config"])
    norm=json.loads((root/"normalizer.json").read_text())
    features=data.manifest["feature_names"]
    model=ActionValue(features,range(len(features)),data.manifest["ordered_visit_features"],
        np.asarray(norm["mean"],np.float32),np.asarray(norm["std"],np.float32))
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2);torch.set_float32_matmul_precision("high");model=model.to(device).eval()
    tape=pd.read_parquet(DEST/"schedule.parquet")
    rec=[];audit=[]
    for p in sorted((root/"weeks").iterdir()):
        if not p.is_dir():continue
        begin=pd.Timestamp(p.name,tz="UTC").value//1_000_000
        stop=(pd.Timestamp(p.name,tz="UTC").normalize()+pd.Timedelta(days=7-pd.Timestamp(p.name).weekday())).value//1_000_000
        within=tape[(tape.available_ms>=begin)&(tape.available_ms<stop)]
        if within.empty:continue
        orig=pd.read_parquet(p/"enriched_adaptive_decisions.parquet",columns=[
            "available_ms","position","previous_position","equity_before","net_delta"])
        g=within.merge(orig,on="available_ms",validate="one_to_one")
        assert len(g)==len(within)
        g=g.reset_index(drop=True)
        ids=data.time.searchsorted(g.available_ms.to_numpy())
        assert np.array_equal(data.time[ids],g.available_ms.to_numpy())
        model.load_state_dict(torch.load(p/"adaptive.pt",map_location=device,weights_only=True))
        emb=embeddings(model,data,ids);head=head_arrays(model)
        for day,d in g.groupby("day",sort=False):
            sel=d.index.to_numpy();ix=ids[sel]
            arr=tuple(d[c].to_numpy() for c in ("dec_bid","dec_ask","fill_bid","fill_ask","dec_seg","fill_seg","fill_bsize","fill_asize"))
            args=tuple(np.asarray(x[ix]) for x in (data.close,data.fill,data.next_close,data.fill_contiguous,
                data.eligible,data.phase,data.mechanical_side))
            for policy,anchor in (("same_day_start",d.equity_before.iloc[0]),("reset_10000",conf.initial_equity)):
                pnl,n,turn,gaps,size,stale,fees,positions=native(emb[sel],*arr,data.eligible[ix],data.phase[ix],
                    *head,anchor,conf.initial_equity,conf.minimum_equity,conf.max_leverage)
                tr,eq,spotpos=run_replay(emb[sel],*args,*head,anchor,0,conf.initial_equity,
                    1.,cost,conf.max_leverage,conf.minimum_equity,0)
                clean=(d.previous_position.iloc[0]==0 and spotpos==0)
                if not clean:pnl=np.nan
                spot_net=(eq-anchor) if clean else np.nan
                rec.append(dict(policy=policy,day=day,gc=pnl,spot=spot_net,
                    gc_strict=pnl if not(gaps or size or stale) else np.nan,
                    orders=n,spot_orders=((tr[:,1]!=0)&(tr[:,1]!=tr[:,2])).sum(),
                    turnover=turn,break_held=gaps,thin_reversals=size,stale_decisions=stale,
                    quoted_half_spreads=fees,known_anchor=clean,steps=len(d),
                    disagreements=(positions!=tr[:,1]).sum() if np.isfinite(pnl) else np.nan))
                if policy=="same_day_start" and clean:
                    audit.append(dict(day=day,position_differences=int((tr[:,1]!=d.position.to_numpy()).sum()),
                        valuation_difference=float(spot_net-d.net_delta.sum())))
    daily=pd.DataFrame(rec)
    daily.to_csv(save/"actor_daily.csv",index=False)
    pd.DataFrame(audit).to_csv(save/"actor_reconciliation.csv",index=False)
    all_scores=[]
    for policy,g in daily.groupby("policy"):
        for split,a,b in (("all","2025-10-01","2026-09-10"),("cal","2026-04-01","2026-05-31"),
                        ("test","2026-06-01","2026-09-01"),("sep","2026-09-02","2026-09-10")):
            sub=g[g.day.between(a,b)].set_index("day")
            sub.index=pd.to_datetime(sub.index)
            for market in ("gc","spot","gc_strict"):
                all_scores.append(dict(policy=policy,market=market,split=split,
                    **scores(sub[market],sub.spot_orders if market=="spot" else sub.orders)))
    pd.DataFrame(all_scores).to_csv(save/"actor_scores.csv",index=False)
    print(source,"actor",len(daily),"days/modes",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--until",required=True)
    p.add_argument("--costs",nargs="+",type=float,default=[.10,.225])
    a=p.parse_args()
    for c in a.costs:score(c,31,datetime.fromisoformat(a.until))
