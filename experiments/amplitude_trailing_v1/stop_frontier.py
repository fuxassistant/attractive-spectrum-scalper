"""Choose an initial-stop timer and cap using signed value and additional exposure."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .build import HERE,sha256,write_json
from .stop_learn import PRICE,summary
from .stop_state import canonical


def make_inputs(study,life):
    x=pd.read_parquet(study/"stop_v1/states.parquet").sort_values(["date","entry_id"]).reset_index(drop=True)
    cols=[c for c in life if c.startswith(("true_near_","true_prior_")) or c in ("near_coverage","prior_coverage")]
    x=x.merge(life[life.delay_s==0][["entry_id",*cols]],on="entry_id",validate="1:1")
    base=PRICE+["risk_unit"]+[c for c in x if c.startswith(("flow_","book_","depth_top")) and c!="flow_available_ns"]
    if x.entry_id.duplicated().any() or not np.all(x.risk_unit>=.49):raise ValueError("Unsafe gate units or repeated IDs")
    return x,base,cols


def matrices(y,x,actions,lat=100,cap=.5):
    p=y[(y.latency_ms==lat)&(y.target_fraction==cap)]
    mats={k:p.pivot(index="entry_id",columns="guard",values=k).reindex(index=x.entry_id,columns=actions).to_numpy(float)
          for k in ("net","mae","hold_s","giveback")}
    mats["known"]=np.isfinite(mats["net"]).all(axis=1)
    return mats


def all_labels(m,risk):
    delta=(m["net"][:,1:]-m["net"][:,:1])/risk
    adverse=np.maximum(0,m["mae"][:,1:]-m["mae"][:,:1])/risk
    return np.stack([delta,adverse,adverse>.5,np.abs(delta*risk)>.05+1e-8],axis=-1)


def fit_predict(x,m,base,life,days,cfg):
    y=all_labels(m,x.risk_unit.to_numpy()[:,None])
    buckets=np.digitize(x.ny_local_second,[8*3600,9.5*3600,12*3600,16*3600])
    prediction={k:np.full(y.shape,np.nan) for k in cfg["models"]};fitted_before=np.full(len(x),"",object)
    for low,hi in [("2026-02-01","2026-03-01"),("2026-03-01","2026-05-01")]:
        dates=[d for d in days if low<=d<hi]
        for offset in range(0,len(dates),5):
            block=dates[offset:offset+5]
            tr=(x.date<block[0]).to_numpy()&m["known"];te=x.date.isin(block).to_numpy()
            w=1/x[tr].groupby("origin_id").entry_id.transform("count").to_numpy();w*=len(w)/w.sum()
            ytr=y[tr].reshape(tr.sum(),-1);mu=np.average(ytr,axis=0,weights=w)
            scale=np.sqrt(np.average((ytr-mu)**2,axis=0,weights=w)).clip(.1,None)
            shape=(int(te.sum()),*y.shape[1:]);fitted_before[te]=block[0]
            prior=mu.reshape(y.shape[1:]);prediction["global_prior"][te]=prior
            cond=np.repeat(prior[None,:,:],te.sum(),axis=0)
            for bucket in np.unique(buckets[te]):
                found=buckets[tr]==bucket
                if found.sum()>=50:
                    cond[buckets[te]==bucket]=np.average(ytr[found],weights=w[found],axis=0).reshape(y.shape[1:])
            prediction["ny_clock_prior"][te]=cond
            for family in ("ridge","joint_tree","joint_tree_life"):
                features=base+life if family=="joint_tree_life" else base
                imp=SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)
                mat=imp.fit_transform(x.loc[tr,features]);test=imp.transform(x.loc[te,features])
                if family=="ridge":
                    scale_x=StandardScaler().fit(mat,sample_weight=w)
                    mat=scale_x.transform(mat);test=scale_x.transform(test);model=Ridge(alpha=cfg["ridge"])
                else:model=ExtraTreesRegressor(**cfg["tree"])
                model.fit(mat,(ytr-mu)/scale,sample_weight=w)
                prediction[family][te]=(model.predict(test)*scale+mu).reshape(shape)
    return prediction,fitted_before


def policy_actions(x,pred,cfg):
    n=len(x);actions={name:np.full(n,j,int) for j,name in enumerate(cfg["actions"])}
    risk=x.risk_unit.to_numpy()[:,None]
    for family,values in pred.items():
        cash=values[:,:,0]*risk
        extra=np.maximum(0,values[:,:,1]);tail=np.clip(values[:,:,2],0,1);change=np.clip(values[:,:,3],0,1)
        for mode,budget in cfg["selection_modes"].items():
            allow=np.isfinite(cash)&(change>=cfg["min_predicted_change"])
            if budget["max_extra_R"] is not None:allow&=extra<=budget["max_extra_R"]
            if budget["max_tail"] is not None:allow&=tail<=budget["max_tail"]
            utility=cash-budget["penalty_R"]*extra*risk
            for margin in cfg["cash_margins"]:
                score=np.where(allow&(utility>margin),utility,-np.inf)
                actions[f"{family}/{mode}@{margin:.2f}"]=np.column_stack([np.zeros(n),score]).argmax(axis=1)
    return actions


def outcomes(m,index,chosen,risk):
    ref=m["net"][index,0];actual=m["net"][index,chosen]
    m0=m["mae"][index,0];mae=m["mae"][index,chosen]
    gb=m["giveback"][index,chosen]
    delta=actual-ref;adverse=np.maximum(mae-m0,0)
    return dict(ref=ref,net=actual,delta=delta,extra=adverse,extra_R=adverse/risk,mae=mae,
                favorable=(actual>0)&(mae<=1.5*risk)&(gb<=2*risk),
                strict=(actual>=.5*risk)&(mae<=.75*risk)&(gb<=risk))


def daystats(by):
    ordered=np.sort(by.to_numpy())[::-1];pos=np.maximum(ordered,0).sum()
    return dict(**summary(by),ex_best_one=float(ordered[1:].sum()),ex_best_two=float(ordered[2:].sum()),
                top_two_share_positive=float(np.maximum(ordered[:2],0).sum()/pos) if pos else None)


def economic(x,m,acts,days,cfg,group="all"):
    mask=x.date.isin(days)&x.canonical
    if group=="prior_nine":mask&=x.prior_nine_date
    if group=="other_dates":mask&=~x.prior_nine_date
    index=np.flatnonzero(mask&m["known"]);r=x.risk_unit.to_numpy()[index];dates=x.date.to_numpy()[index]
    records=[]
    for name,seq in acts.items():
        choose=seq[index];v=outcomes(m,index,choose,r);used=choose!=0
        diff=np.abs(v["delta"])>.05+1e-8
        by=pd.Series(v["delta"],index=dates).groupby(level=0).sum().reindex(days,fill_value=0.)
        changed_days=len(np.unique(dates[diff]));tail=float((v["extra_R"][used]>.5).mean()) if used.any() else 0.
        mean_extra=float(v["extra_R"][used].mean()) if used.any() else 0.
        limits=cfg["oof_admission"]
        admitted=(name=="hard" or (used.sum()>=limits["min_nonhard"] and diff.sum()>=limits["min_cash_changed"]
                 and changed_days>=limits["min_changed_days"] and mean_extra<=limits["max_mean_incremental_MAE_R_on_actions"]
                 and tail<=limits["max_frequency_extra_gt_half_R_on_actions"]))
        records.append(dict(model=name,group=group,breaches=int(mask.sum()),known=len(index),actions=int(used.sum()),
                  changed=int(diff.sum()),changed_days=changed_days,mean_extra_R_actions=mean_extra,
                  tail_gt_half_R_actions=tail,admitted=bool(admitted),sum_extra_mae=float(v["extra"].sum()),
                  hard_net=float(v["ref"].sum()),policy_net=float(v["net"].sum()),favorable=int(v["favorable"].sum()),
                  strict=int(v["strict"].sum()),cash_won=float(np.maximum(v["delta"],0).sum()),
                  cash_lost=float(np.minimum(v["delta"],0).sum()),**daystats(by)))
    return pd.DataFrame(records)


def oracle(x,m,cfg):
    index=np.flatnonzero(m["known"])
    risk=x.risk_unit.to_numpy()[index,None]
    net=m["net"][index];mae=m["mae"][index];hold=m["hold_s"][index];give=m["giveback"][index]
    extra=np.maximum(0,mae-mae[:,[0]])/risk
    rows=[];front=[]
    ordered=np.argsort(np.arange(len(cfg["actions"])))
    for i,pos in enumerate(index):
        # Dominance uses unrounded cash, drawdown and duration, all in the same published tape.
        tol=1e-7
        pareto=[]
        for j in ordered:
            dominates=(net[i]>=net[i,j]-tol)&(mae[i]<=mae[i,j]+tol)&(hold[i]<=hold[i,j]+tol)
            strict=(net[i]>net[i,j]+tol)|(mae[i]<mae[i,j]-tol)|(hold[i]<hold[i,j]-tol)
            if not np.any(dominates&strict):pareto.append(j)
        equivalents={(round(net[i,j],6),round(mae[i,j],6),round(hold[i,j],6)) for j in pareto}
        front.append(dict(entry_id=x.entry_id.iat[pos],distinct_pareto=len(equivalents),
                    nondominated="|".join(cfg["actions"][j] for j in pareto),
                    any_strict=bool(np.any((net[i]>=.5*risk[i,0])&(mae[i]<=.75*risk[i,0])&(give[i]<=risk[i,0]))),
                    any_favorable=bool(np.any((net[i]>0)&(mae[i]<=1.5*risk[i,0])&(give[i]<=2*risk[i,0])))))
        for budget in (0,.25,.5,1,np.inf):
            ok=np.flatnonzero(extra[i]<=budget+tol)
            sort=np.lexsort((ok,hold[i,ok].round(7),mae[i,ok].round(7),-net[i,ok].round(7)))
            j=ok[sort[0]]
            rows.append(dict(entry_id=x.entry_id.iat[pos],date=x.date.iat[pos],split=x.split.iat[pos],
                             canonical=x.canonical.iat[pos],budget_R=budget,action=cfg["actions"][j],
                             delta=net[i,j]-net[i,0],net=net[i,j],extra_mae=mae[i,j]-mae[i,0]))
    return pd.DataFrame(rows),pd.DataFrame(front)


def random_actions(x,m,act,days,risk_cut):
    ix=np.flatnonzero(x.canonical&x.date.isin(days)&m["known"])
    d=x.iloc[ix][["date","side","risk_unit"]].copy().reset_index(drop=True)
    d["risk_high"]=d.risk_unit>=risk_cut
    result={};rng=np.random.default_rng(7107);original=act[ix]
    rewards=m["net"][ix]-m["net"][ix,:1]
    for tag,keys in [("date_side",["date","side"]),("date_side_risk",["date","side","risk_high"])]:
        grouping=list(d.groupby(keys).indices.values());vals=[]
        for _ in range(500):
            seq=original.copy()
            for ids in grouping:seq[ids]=rng.permutation(original[ids])
            vals.append(rewards[np.arange(len(ix)),seq].sum())
        actual=float(rewards[np.arange(len(ix)),original].sum())
        result[tag]=dict(actual=actual,median=float(np.median(vals)),interval=np.quantile(vals,[.025,.975]).tolist(),
                         actual_percentile=float(np.mean(np.asarray(vals)<=actual+1e-8)))
    return result


def portfolio(study,x,m,acts,days):
    ent=pd.read_parquet(study/"entries.parquet",columns=["date","entry_id","origin_id","entry_status"])
    hard=pd.read_parquet(study/"outcomes.parquet",filters=[("policy_id","=",0)],columns=["entry_id","net","status"])
    z=ent[ent.date.isin(days)&(ent.entry_id%4==ent.origin_id.map(canonical))].merge(hard,on="entry_id",validate="1:1")
    gate=x[x.canonical&x.date.isin(days)].copy();idx=gate.index.to_numpy()
    rows=[]
    for name,actions in acts.items():
        choice=actions[idx];net=m["net"][idx,choice].copy();net[~m["known"][idx]]=np.nan
        zz=z.merge(pd.DataFrame(dict(entry_id=gate.entry_id,gate=True,gate_net=net)),on="entry_id",how="left",validate="1:1")
        base=zz.net.mask(zz.status==0,0.).mask(zz.gate.eq(True)&zz.gate_net.isna())
        actual=base.where(~zz.gate.eq(True),zz.gate_net)
        rows.append(dict(model=name,eligible_slots=len(zz),known=int(actual.notna().sum()),known_miss=int((zz.status==0).sum()),
                         unknown=int(actual.isna().sum()),hard_net=float(base.sum()),policy_net=float(actual.sum())))
    return pd.DataFrame(rows)


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--study",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((HERE/"stop_frontier_protocol.json").read_text());write_json(a.out/"protocol.json",cfg)
    days=json.loads((a.study/"stop_v1/receipt.json").read_text())["dates"]
    sd=[d for d in days if "2026-02-01"<=d<"2026-03-01"];ed=[d for d in days if d>="2026-03-01"]
    life=pd.read_parquet(a.study/"stop_memory_v1/states.parquet");x,base,history=make_inputs(a.study,life)
    y=pd.read_parquet(a.study/"stop_v1/payoffs.parquet");m=matrices(y,x,cfg["actions"])
    o,front=oracle(x,m,cfg);o.to_parquet(a.out/"hindsight_budgeted.parquet",index=False)
    front.to_parquet(a.out/"hindsight_frontier.parquet",index=False)
    with threadpool_limits(limits=1):pred,fit_before=fit_predict(x,m,base,history,days,cfg)
    out=x[["entry_id","origin_id","date","split","canonical","side","risk_unit"]].copy();out["fit_before"]=fit_before
    rows=[]
    for family,v in pred.items():
        for j,action in enumerate(cfg["actions"][1:]):
            z=out[out.fit_before!=""].copy();z["family"]=family;z["guard"]=action
            for k,label in enumerate(("cash_R","extra_R","tail_prob","change_prob")):z[label]=v[z.index,j,k]
            rows.append(z)
    pd.concat(rows,ignore_index=True).to_parquet(a.out/"oof_predictions.parquet",index=False,compression="zstd")
    acts=policy_actions(x,pred,cfg)
    s=economic(x,m,acts,sd,cfg);e=economic(x,m,acts,ed,cfg)
    s.to_csv(a.out/"selection.csv",index=False);e.to_csv(a.out/"evaluation.csv",index=False)
    keys={};pools={"all":pd.Series(True,index=s.index),"fixed":s.model.isin(cfg["actions"]),
         "learned":s.model.str.startswith(("ridge/","joint_tree/","joint_tree_life/")),
         "clock_or_global":s.model.str.startswith(("ny_clock_prior/","global_prior/"))}
    for k,mask in pools.items():
        accept=s[s.admitted&mask]
        if len(accept):keys[k]=accept.sort_values("lcb_score",ascending=False,kind="stable").iloc[0].model
    chosen={n:acts[n] for n in set(["hard","primary",*keys.values()])}
    portfolio(a.study,x,m,chosen,ed).to_csv(a.out/"portfolio.csv",index=False)
    details=[];paired=[];stress=[];monthly=[]
    for lat in (100,250):
        for cap in (.5,.85):
            cm=matrices(y,x,cfg["actions"],lat,cap)
            scores=economic(x,cm,chosen,ed,cfg);scores["latency_ms"]=lat;scores["target_fraction"]=cap;stress.append(scores)
            idx=np.flatnonzero(x.canonical&x.date.isin(ed)&cm["known"])
            for n,ch in chosen.items():
                fixed=keys["fixed"];cash=cm["net"][idx,ch[idx]]-cm["net"][idx,acts[fixed][idx]]
                by=pd.Series(cash,index=x.date.iloc[idx]).groupby(level=0).sum().reindex(ed,fill_value=0)
                paired.append(dict(model=n,comparator=fixed,latency_ms=lat,target_fraction=cap,
                                   different_choices=int((ch[idx]!=acts[fixed][idx]).sum()),**daystats(by)))
    for month in ("2026-03","2026-04"):
        sc=economic(x,m,chosen,[d for d in ed if d.startswith(month)],cfg);sc["month"]=month;monthly.append(sc)
    for n,ch in chosen.items():
        mask=x.canonical&x.date.isin(ed)
        idx=np.flatnonzero(mask);action=ch[idx]
        f=x.loc[mask,["entry_id","date","side","prior_nine_date","origin_id","risk_unit"]].copy()
        f["known"]=m["known"][idx];f["action"]=np.asarray(cfg["actions"])[action]
        v=outcomes(m,idx,action,f.risk_unit.to_numpy());f["net"]=v["net"];f["delta"]=v["delta"];f["extra_mae"]=v["extra"]
        f["model"]=n;details.append(f)
    pd.concat(details).to_parquet(a.out/"decisions.parquet",index=False)
    pd.concat(stress).to_csv(a.out/"stress.csv",index=False);pd.DataFrame(paired).to_csv(a.out/"versus_fixed.csv",index=False)
    pd.concat(monthly).to_csv(a.out/"months.csv",index=False)
    risk_cut=float(x.loc[x.date<"2026-02-01","risk_unit"].median())
    write_json(a.out/"report.json",dict(status="COMPLETE",chosen=keys,
            no_oof_admitted=[k for k in pools if k not in keys],base_features=base,history_features=history,
            random={k:random_actions(x,m,acts[n],ed,risk_cut) for k,n in keys.items()},
            source_sha256=sha256(a.study/"stop_v1/receipt.json"),memory_sha256=sha256(a.study/"stop_memory_v1/receipt.json"),
            code_sha256=sha256(Path(__file__))))


if __name__=="__main__":main()
