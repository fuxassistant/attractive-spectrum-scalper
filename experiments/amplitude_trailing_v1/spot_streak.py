"""Does a matured loss streak justify pausing a fixed spot-gold range game?"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from .build import HERE,sha256,write_json
from .spot_learn import phase,summary
from .spot_signal_learn import data,select


def policies():
    p={"no_pause":None}
    for shadow in (False,True):
        for sided in (False,True):
            for net in (False,True):
                for count in (2,3):
                    name="/".join(["shadow" if shadow else "own","side" if sided else "both","net" if net else "gross",str(count)])
                    p[name]=(shadow,sided,net,count)
    return p


def mechanical(src,policy,y):
    slots,x,target,idx=data(src,y);minute=slots.minute.to_numpy();act=x.action.to_numpy()
    rank=np.argsort([2,3,0,1,4,5])[act//18]*100+np.argsort([1,0,2,3,4,5])[act%18//3]*3+act%3
    choice=select(len(slots),idx,-rank.astype(float),-np.inf);i=np.maximum(choice,0);sent=choice>=0
    if y>=2018:
        ref=pd.read_parquet(policy/str(y)/"row_choices.parquet",columns=["mechanical"]).mechanical.to_numpy()
        if not np.array_equal(choice,ref):raise ValueError("Changed fixed organizer")
    if not np.array_equal(sent,slots.gate.to_numpy()>0):raise ValueError("Wrong signal population")
    ok=sent&(target.status.to_numpy()[i]==1);gross=np.where(ok,target.gross.to_numpy()[i],np.nan)
    # Conservative wall-clock deadline for unresolvable earlier benchmark trades.
    lag=np.where(ok,target.fill_bar.to_numpy()[i]+target.hold_min.to_numpy()[i],11).astype(np.int64)
    if np.any(lag[ok]>11):raise ValueError("Maturity exceeds phase duration")
    risk=np.maximum(.2,.25*x.width.to_numpy()[i]);mae=target.mae_close.to_numpy()[i];giver=target.giveback_close.to_numpy()[i]
    f=pd.DataFrame(dict(minute=minute,event=np.where(sent,x.event_minute.to_numpy()[i],-1),
        mature=np.where(sent,minute+lag,-1),phase=phase(minute),day=minute//1440,year=y,gate=slots.gate,
        side=np.where(sent,x.side.to_numpy()[i],0).astype(np.int8),action=np.where(sent,act[i],-1),
        risk=np.where(sent,risk,np.nan),ok=ok,gross=gross,net=gross-.50,
        favorable=ok&(gross>.50)&(mae<=1.5*risk)&(giver<=2*risk),
        strict=ok&(gross-.50>=.5*risk)&(mae<=.75*risk)&(giver<=risk)))
    f["window"]=f.minute%1440//180;f["band"]=np.digitize(f.risk.fillna(0),[.25,.50,1.,2.])
    for name,keys in (("coarse",["day","phase","side","window"]),("matched",["day","phase","side","window","band"])):
        f[name]=f.groupby(keys).net.transform("mean")
    return f


@njit(cache=True)
def replay(minute,ph,gate,side,mature,cash,shadow,sided,limit,allow_pause=True):
    n=len(minute);take=np.zeros(n,np.bool_);prior=np.full(n,-1,np.int16);last_used=np.full(n,-1,np.int64)
    for phase_ in (0,1):
        runs=np.zeros(2,np.int64);remaining=np.zeros(2,np.int64)
        pending=-1;day=-1;last=-1
        for i in range(n):
            if ph[i]!=phase_:continue
            curday=minute[i]//1440
            if curday!=day:
                runs[:]=0;remaining[:]=0;pending=-1;last=-1;day=curday
            if pending>=0:
                j=pending;pending=-1
                if mature[j]>minute[i]:raise ValueError("Feedback precedes outcome maturity")
                track=1 if sided and side[j]<0 else 0
                last=mature[j]
                if not np.isfinite(cash[j]):runs[track]=0
                elif cash[j]<-1e-7:runs[track]+=1
                else:runs[track]=0
                if allow_pause and runs[track]>=limit and remaining[track]==0:
                    remaining[track]=limit;runs[track]=0
            if gate[i]==-1:
                runs[:]=0;remaining[:]=0;last=-1
            if gate[i]<=0:continue
            tr=1 if sided and side[i]<0 else 0
            prior[i]=min(runs[tr],32000);last_used[i]=last
            if allow_pause and remaining[tr]>0:
                remaining[tr]-=1
            else:take[i]=True
            if shadow or take[i]:pending=i
    return take,prior,last_used


def decision(f,method):
    if method is None:return (f.gate>0).to_numpy(),np.full(len(f),-1),np.full(len(f),-1)
    shadow,sided,net,L=method
    args=[f[k].to_numpy() for k in ("minute","phase","gate","side","mature","net" if net else "gross")]
    return replay(*args,shadow,sided,L)


def daily_rows(f,choice):
    z=pd.DataFrame(dict(day=f.day,phase=f.phase,slots=1,offered=f.gate>0,valid_geometry=f.gate!=-2,
                  unknown_signal=f.gate==-1,accepted=choice,accepted_known=choice&f.ok,market_known=f.ok,
                  selected_missing=choice&~f.ok,skipped=(f.gate>0)&~choice,
                  gross=f.gross.where(choice&f.ok,0),cash=f.net.where(choice&f.ok,0),base=f.net.where(f.ok,0),
                  matched=f.matched.where(choice&f.ok,0),coarse=f.coarse.where(choice&f.ok,0),
                  favorable=choice&f.favorable,strict=choice&f.strict))
    z["surplus"]=z.cash-z.matched;z["coarse_surplus"]=z.cash-z.coarse
    return z.groupby(["day","phase"],as_index=False).sum()


def run_year(src,policy,out,year):
    f=mechanical(src,policy,year);res=[];dec={}
    for name,method in policies().items():
        chosen,prior,last=decision(f,method)
        if np.any((last>=0)&(last>=f.event.to_numpy())):raise ValueError("Look-ahead in reference feedback")
        d=daily_rows(f,chosen);d["policy"]=name;d["year"]=year;res.append(d);dec[name]=chosen
    for col in ("net","gross"):
        args=[f[k].to_numpy() for k in ("minute","phase","gate","side","mature",col)]
        _,streak,when=replay(*args,True,True,99,False)
        f["matured_"+col+"_streak"]=streak;f["last_"+col+"_mature"]=when
    z=pd.DataFrame(dec);z.insert(0,"minute",f.minute)
    f.to_parquet(out/f"benchmark_{year}.parquet",index=False,compression="zstd")
    z.to_parquet(out/f"selections_{year}.parquet",index=False,compression="zstd")
    return pd.concat(res,ignore_index=True)


def select_fold(history):
    # Sessions are paired across the two independent accounts before estimating daily uncertainty.
    rows=[]
    for name,g in history.groupby("policy",sort=False):
        by=g.groupby("day").surplus.mean()
        effect=by.mean();error=by.std(ddof=1)/np.sqrt(len(by))
        pos=(g.groupby("year").surplus.sum()>1e-7).sum()
        frac=g.accepted_known.sum()/g.market_known.sum()
        eligible=(name=="no_pause") or (frac>=.45 and g.skipped.sum()>=300 and pos>=3)
        rows.append(dict(policy=name,training_days=len(by),positive_years=int(pos),known_fraction=frac,
                         skipped=g.skipped.sum(),eligible=bool(eligible),mean=effect,se=error,lcb=effect-1.96*error))
    ranks=pd.DataFrame(rows)
    return ranks[ranks.eligible].sort_values("lcb",ascending=False,kind="stable").policy.iat[0],ranks


def random_control(f,keep,name,year):
    use=f[f.ok].copy().reset_index();take=keep[use["index"].to_numpy()]
    cash=use.net.to_numpy();ph=use.phase.to_numpy()
    groups=[v for v in use.groupby(["day","phase","side","window","band"]).indices.values()
            if take[v].any() and not take[v].all()]
    rng=np.random.default_rng(7719+year);out=[]
    for i in range(128):
        selected=take.copy()
        for ix in groups:selected[ix]=rng.permutation(take[ix])
        for p in (0,1):
            m=ph==p
            out.append(dict(year=year,model=name,phase=p,draw=i,executed=int((take&m).sum()),
                 real=float(cash[take&m].sum()),random=float(cash[selected&m].sum()),changed=int(((take!=selected)&m).sum())))
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument("src",type=Path);p.add_argument("policy",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((HERE/"spot_streak_protocol.json").read_text())
    write_json(out/"protocol.json",dict(config=cfg,code_sha256=sha256(Path(__file__)),source_sha256=sha256(a.src/"complete.json")))
    sets=[run_year(a.src,a.policy,out,y) for y in range(2013,2023)]
    d=pd.concat(sets,ignore_index=True);d.to_parquet(out/"all_fixed_daily.parquet",index=False)
    aggregate=[];chosen=[];placebos=[];transitions=[];walk=[]
    for year in range(2018,2023):
        name,ranks=select_fold(d[(d.year>=year-5)&(d.year<year)])
        ranks["tested_year"]=year;chosen.append(ranks)
        test=d[(d.year==year)&(d.policy==name)].copy();test["selected"]=name;test["policy"]="walkforward";walk.append(test)
        f=pd.read_parquet(out/f"benchmark_{year}.parquet");z=pd.read_parquet(out/f"selections_{year}.parquet")
        for label,k in (("walkforward",name),("own_side_net2","own/side/net/2")):
            placebos.extend(random_control(f,z[k].to_numpy(),label,year))
        g=f[f.ok].copy()
        for typ in ("gross","net"):
            g["prior_count"]=np.minimum(g["matured_"+typ+"_streak"],4)
            for (side,count),q in g.groupby(["side","prior_count"]):
                transitions.append(dict(year=year,loss_definition=typ,side=side,prior_losses=int(count),n=len(q),
                   mean_next_gross=q.gross.mean(),mean_next_net=q.net.mean(),p_next_net_loss=(q.net<0).mean(),
                   conditional_next_surplus=(q.net-q.matched).mean()))
    w=pd.concat(walk,ignore_index=True);w.to_parquet(out/"walkforward_daily.parquet",index=False)
    ds=pd.concat([d[d.year>=2018],w],ignore_index=True)
    for (name,ph),g in ds.groupby(["policy","phase"]):
        by=g.groupby("day",as_index=False).sum(numeric_only=True)
        row=dict(policy=name,phase=ph,known=int(g.accepted_known.sum()),offered=int(g.offered.sum()),
             skipped=int(g.skipped.sum()),unknown=int(g.selected_missing.sum()),net=float(g.cash.sum()),
             baseline_net=float(g.base.sum()),exact_equal_turnover_net=float(g.matched.sum()),
             signed_surplus=float(g.surplus.sum()),coarse_signed_surplus=float(g.coarse_surplus.sum()),
             strict=int(g.strict.sum()),favorable=int(g.favorable.sum()),gross=float(g.gross.sum()))
        ss=summary(by.rename(columns={"cash":"orig_cash","surplus":"cash"}))
        row.update(ci_lo=ss["ci_lo"],ci_hi=ss["ci_hi"],surplus_without_best_two=ss["without_best_two"])
        aggregate.append(row)
    pd.DataFrame(aggregate).to_csv(out/"evaluation.csv",index=False);pd.concat(chosen).to_csv(out/"selection.csv",index=False)
    pd.DataFrame(placebos).to_csv(out/"matched_permutations.csv",index=False);pd.DataFrame(transitions).to_csv(out/"next_after_streak.csv",index=False)
    write_json(out/"complete.json",dict(status="PRE_2023_MATURED_STREAK_COMPLETE",
        selections=w.groupby("year").selected.first().to_dict(),protocol_sha256=sha256(out/"protocol.json")))


if __name__=="__main__":main()
