"""Causal mean action values and unanimous switch votes on identical GRU account states."""
import argparse
from datetime import datetime,timezone
import json
import time

import numpy as np
import pandas as pd
from numba import njit

from .legacy import RESULT,SCRATCH
from .legacy_gc import upstream


@njit
def execute(emb,w1,b1,w2,b2,cl,fill,nxt,cont,eligible,phase,
            equity,pos,initial,cost,scale,leverage,floor,margin,consensus,exclude):
    n=len(cl)
    pnl=np.empty(n)
    qty=np.zeros(n,np.int64)
    opens=np.zeros(n,np.int64)
    agreed=np.zeros(n,np.int8)
    actors=emb.shape[0]
    for i in range(n):
        before=eq0=equity
        if phase[i]==0 or before<=floor or cl[i]>before*leverage:
            target=0
        else:
            aggregate=np.zeros(3)
            votes=np.zeros(3,np.int64)
            voters=0
            allowed=np.array([eligible[i] or pos==-1,True,eligible[i] or pos==1])
            for k in range(actors):
                if exclude>=0 and k!=exclude:
                    continue
                voters+=1
                x=np.zeros(68)
                x[:64]=emb[k,i]
                x[pos+65]=1
                x[67]=np.log(max(.01,min(100.,eq0/initial)))
                q=w2[k]@np.maximum(w1[k]@x+b1[k],0.)+b2[k]
                base=q[1+pos]
                best=0.
                choose=pos
                for act in range(-1,2):
                    adv=q[act+1]-base-margin*abs(act-pos)*cost*scale/eq0
                    aggregate[act+1]+=adv
                    if allowed[act+1] and adv>best+1e-8:
                        best=adv
                        choose=act
                votes[choose+1]+=1
            target=pos
            best=0.
            for act in range(-1,2):
                candidate=aggregate[act+1]/voters
                if allowed[act+1] and candidate>best+1e-8:
                    target=act
                    best=candidate
            agreed[i]=votes.max()==voters
            if consensus and votes[target+1]!=voters:
                target=pos
        if target!=0 and pos!=target and not cont[i]:
            target=pos
        turnover=abs(target-pos)
        net=pos*(fill[i]-cl[i])+target*(nxt[i]-fill[i])-cost*turnover
        equity+=net
        pnl[i]=net
        qty[i]=turnover
        opens[i]=int(target!=pos and target!=0)
        pos=target
    return equity,pos,pnl,opens,qty,agreed


COMBOS = {
    "seed31_mix_costs":["seed31_oneway0.1","seed31_oneway0.225"],
    "two_seed_cost045":["seed31_oneway0.225","seed73_oneway0.225"],
    "two_seed_cost020":["seed31_oneway0.1","seed73_oneway0.1"],
    "three_seed_cost045":["seed31_oneway0.225","seed73_oneway0.225","seed151_oneway0.225"],
    "three_seed_cost020":["seed31_oneway0.1","seed73_oneway0.1","seed151_oneway0.1"]}


def one(label,names):
    import torch
    data=upstream()
    from poi_strategy.config import Config
    from poi_strategy.learner import ActionValue,embeddings,head_arrays
    target=RESULT/"ensembles"
    target.mkdir(exist_ok=True)
    files=[SCRATCH/n for n in names]
    cfg=Config(**json.loads((files[0]/"run_contract.json").read_text())["config"])
    cs=data.manifest["feature_names"]
    nets=[]
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    for folder in files:
        norm=json.loads((folder/"normalizer.json").read_text())
        m=ActionValue(cs,range(len(cs)),data.manifest["ordered_visit_features"],
            np.array(norm["mean"],np.float32),np.array(norm["std"],np.float32))
        nets.append(m.to(device).eval())
    variants={f"{name}_{m:g}":(m,False,k) for k,name in enumerate(names) for m in (0.,1.)}
    variants.update({f"{rule}_{m:g}":(m,rule=="unanimous",-1)
        for rule in ("mean","unanimous") for m in (0.,1.)})
    states={k:(cfg.initial_equity,0) for k in variants}
    records=[]
    wfv=pd.read_csv(RESULT/names[0]/"weekly_results.csv").query("policy=='enriched_adaptive'").sort_values("start_ms")
    cash=.225
    for w in wfv.itertuples():
        p=files[0]/"weeks"/w.week
        trace=pd.read_parquet(p/"enriched_adaptive_decisions.parquet",columns=["available_ms"])
        ids=data.time.searchsorted(trace.available_ms.to_numpy())
        assert np.array_equal(data.time[ids],trace.available_ms.to_numpy())
        heads=[]; reps=[]
        for net,folder in zip(nets,files):
            net.load_state_dict(torch.load(folder/"weeks"/w.week/"adaptive.pt",weights_only=True,map_location=device))
            reps.append(embeddings(net,data,ids))
            heads.append(head_arrays(net))
        emb=np.stack(reps)
        head=tuple(np.stack(z) for z in zip(*heads))
        args=tuple(np.asarray(a[ids]) for a in (data.close,data.fill,data.next_close,data.fill_contiguous,data.eligible,data.phase))
        days=pd.to_datetime(data.time[ids],unit="ms").normalize()
        for key,(m,consensus,k) in variants.items():
            eq,pos=states[key]
            eq,pos,net,opens,qty,agree=execute(emb,*head,*args,eq,pos,cfg.initial_equity,cash,
                cfg.reward_scale,cfg.max_leverage,cfg.minimum_equity,m,consensus,k)
            states[key]=eq,pos
            d=pd.DataFrame(dict(day=days,net=net,opens=opens,qty=qty,unanimous=agree)).groupby("day").sum()
            records.extend(dict(day=date,week=w.week,full=w.full_calendar_week,policy=key,
                net=r.net,opens=r.opens,qty=r.qty,unanimous=r.unanimous) for date,r in d.iterrows())
    daily=pd.DataFrame(records)
    summary=[]
    for policy,g in daily.groupby("policy"):
        for split,a,b in (("all","2025-01-01","2026-09-10"),("2025","2025-01-01","2025-12-31"),
                          ("2026","2026-01-01","2026-09-10")):
            sub=g[g.day.between(a,b)]
            q=sub[sub.full].groupby("week").net
            weeks=q.sum()
            weeks=weeks[q.size().eq(g.groupby("week").size().reindex(weeks.index))]
            summary.append(dict(policy=policy,split=split,net=sub.net.sum(),median=weeks.median(),
                positive=(weeks>0).sum(),zero=(weeks==0).sum(),weeks=len(weeks),orders=sub.opens.sum(),
                turnover=sub.qty.sum(),days=len(sub),two=(sub.opens>=2).sum(),positive_days=(sub.net>0).sum(),
                worst_day=sub.net.min(),worst_week=weeks.min(),without_best3=sub.net.sum()-sub.net.nlargest(3).sum()))
    daily.to_parquet(target/(label+"_daily.parquet"),index=False)
    pd.DataFrame(summary).to_csv(target/(label+"_scores.csv"),index=False)
    print(label,"complete",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--until",required=True)
    until=datetime.fromisoformat(parser.parse_args().until)
    while datetime.now(timezone.utc)<until:
        pending=[]
        for label,names in COMBOS.items():
            if (RESULT/"ensembles"/(label+"_scores.csv")).exists():
                continue
            pending.append(label)
            if all((RESULT/n/"metrics.csv").exists() for n in names):
                one(label,names)
        if not pending:
            break
        time.sleep(45)
