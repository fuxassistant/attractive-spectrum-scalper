"""Rolling pre-2023 XAUUSD M1 learning, frozen decisions and independent evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .build import HERE,sha256,write_json
from .clock_admission import SLOTS
from .spot_bars import FEATURES,RESULT

NSDAY=1440
N_GEOM=6
N_ARM=18
FULL=N_GEOM*N_ARM
LIFE={"low_visits","high_visits","cycles","center_crossings","outside","dwell_low","dwell_high","compression","asymmetry"}
GEOM_FEATURES=FEATURES+["scale12","scale24","scale48","tilted"]
UTC_FEATURES=["utc_sin1","utc_cos1","utc_sin2","utc_cos2","weekday_sin","weekday_cos"]
SLOT_FEATURES=["dst_mismatch"]+[f"{name}_{part}" for name in SLOTS for part in ("pre","post")]
COLUMNS=GEOM_FEATURES+UTC_FEATURES+SLOT_FEATURES
CASH_INDEX=RESULT.index("gross")


def config():
    return json.loads((HERE/"spot_learn_protocol.json").read_text())


def timing(minute):
    """Regular nominal time hypotheses only; a slot does not identify a release or holiday."""
    t=pd.DatetimeIndex(pd.to_datetime(minute,unit="m",utc=True))
    local={zone:t.tz_convert(zone) for zone,_,_ in SLOTS.values()}
    ny=local["America/New_York"];lon=local["Europe/London"]
    mismatch=np.asarray((lon.tz_localize(None)-ny.tz_localize(None))!=pd.Timedelta(hours=5))
    clock=2*np.pi*(np.asarray(minute)%1440)/1440
    day=2*np.pi*np.asarray(t.weekday)/7
    features=[np.sin(clock),np.cos(clock),np.sin(2*clock),np.cos(2*clock),np.sin(day),np.cos(day),mismatch]
    for zone,anchor,_ in SLOTS.values():
        loc=local[zone];delta=np.asarray(loc.hour*60+loc.minute-anchor)
        features.extend([(delta>=-15)&(delta<0),(delta>=0)&(delta<15)])
    return np.column_stack(features).astype(np.float32)


def make_x(minute,geom):
    f=np.asarray(geom,dtype=np.float32).reshape(-1,N_GEOM,len(FEATURES))
    ok=np.isfinite(f).all(axis=-1)
    r=np.maximum(.20,.25*f[:,:,0]);r=np.where(ok,r,0)
    data=np.zeros((*f.shape[:2],len(COLUMNS)),np.float32)
    data[:,:,:len(FEATURES)]=np.clip(np.nan_to_num(f),-30,30)
    data[:,:,0]=np.log1p(np.where(ok,f[:,:,0],0)).clip(0,6)
    j=len(FEATURES)
    for g in range(N_GEOM):
        data[:,g,j+g//2]=1;data[:,g,j+3]=g%2
    data[:,:,len(GEOM_FEATURES):]=timing(minute)[:,None,:]
    return data,ok,r


def phase(minute):
    return (((np.asarray(minute)%1440-15)//6)%2).astype(np.int8)


def sample_slots(minute,divisor):
    """Exogenous arithmetic hash; no price or outcome can affect training inclusion."""
    v=np.asarray(minute,dtype=np.uint64)+np.uint64(0x9e3779b97f4a7c15)
    v=(v^(v>>30))*np.uint64(0xbf58476d1ce4e5b9)
    v=(v^(v>>27))*np.uint64(0x94d049bb133111eb)
    return (v^(v>>31))%divisor==0


def years_allowed(path,year,mode):
    if mode=="fit" and year not in range(2012,2023):raise ValueError("Learning permits only 2012-2022")
    if mode=="apply" and year not in range(2023,2026):raise ValueError("Frozen evaluation permits only 2023-2025")
    meta=json.loads((path/"protocol.json").read_text())
    if not meta["years"][0]<=year<meta["years"][1] or meta["features"]!=FEATURES or meta["metrics"]!=RESULT:
        raise ValueError("Wrong tape range/features/output contract")
    return meta


def read_year(path,year,mode):
    meta=years_allowed(path,year,mode)
    with np.load(path/(str(year)+".npz"),allow_pickle=False) as f:
        m,x,y=f["minute"],f["x"],f["y"]
    if (x.shape!=(len(m),3,2,len(FEATURES)) or y.shape!=(len(m),3,2,6,3,len(RESULT))
            or np.any(np.diff(m)<=0) or pd.to_datetime(m,unit="m",utc=True).year.min()!=year
            or pd.to_datetime(m,unit="m",utc=True).year.max()!=year):
        raise ValueError("Invalid annual tensor and anchor clocks")
    return m,x,y.reshape(len(m),N_GEOM,N_ARM,len(RESULT)),meta


def pack_year(src,year,where,cfg):
    output=where/f"{year}.npz";minute,x,y,meta=read_year(src,year,"fit")
    source_hash=sha256(src/(str(year)+".npz"))
    if (src/"complete.json").exists() and json.loads((src/"complete.json").read_text())[str(year)]!=source_hash:
        raise ValueError("Source year differs from completed tape manifest")
    if not np.isclose(meta["fee"],cfg["primary_fee"]):raise ValueError("Learning requires the base execution fee")
    sample=sample_slots(minute,cfg["fit_divisor"]);minute=minute[sample];x=x[sample];ys=y[sample];del y
    d,ok,r=make_x(minute,x);status=ys[:,:,:,0];known=((status==0)|(status==1)).all(axis=2)
    keep=ok&known;fill=status==1
    risk=r[:,:,None];gross=ys[:,:,:,CASH_INDEX]
    mae=np.where(fill,ys[:,:,:,2],0);give=np.where(fill,ys[:,:,:,3],0)
    gt=np.divide(gross,risk,out=np.zeros_like(gross),where=risk>0).clip(-10,10)
    adv=np.divide(mae,risk,out=np.zeros_like(mae),where=risk>0).clip(0,10)
    fav=fill&(gross-meta["fee"]>0)&(mae<=1.5*risk)&(give<=2*risk)
    target=np.stack([gt,fill,adv,fav],axis=-1)[keep].astype(np.float32)
    if not np.isfinite(target).all():raise ValueError("Unknown training targets")
    slot,geometries=np.where(keep);weight=1/np.maximum(1,keep.sum(axis=1)[slot])
    # Static rule ranking includes zero return for a known prior abstention on missing geometry.
    fixed_net=np.where(fill,gross-meta["fee"],0)
    fixed_known=(status==1)|(status==0)|(status==4)
    fx_sum=np.where(fixed_known,fixed_net,0).sum(0,dtype=np.float64)
    fx_n=fixed_known.sum(0)
    tmp=output.with_suffix(".partial")
    with tmp.open("wb") as fp:
        np.savez_compressed(fp,design=d[keep],target=target,weight=weight.astype("f4"),geometry=geometries.astype("u1"),
               static_sum=fx_sum,static_n=fx_n,slots_sampled=len(minute),prefix_geometries=int(ok.sum()),
               training_geometries=len(target),source_sha256=source_hash)
    tmp.replace(output)
    return output


def family_columns(name):
    selected=list(COLUMNS)
    if name=="tree_no_clock":selected=list(GEOM_FEATURES)
    if name=="tree_utc":selected=GEOM_FEATURES+UTC_FEATURES
    if name=="tree_no_life":selected=[s for s in selected if s not in LIFE]
    if name=="tree_horizontal":selected=[s for s in selected if s not in ("tilted","drift_half_w")]
    return [COLUMNS.index(s) for s in selected]


def train_set(cache,years):
    if min(years)<2012 or max(years)>=2023:raise ValueError("Training years out of range")
    by={k:[] for k in ("design","target","weight","geometry","static_sum","static_n")}
    for year in years:
        with np.load(cache/f"{year}.npz",allow_pickle=False) as f:
            for k in by:by[k].append(f[k])
    return {k:np.concatenate(v) if not k.startswith("static") else np.sum(v,axis=0) for k,v in by.items()}


def fit(data,family,cfg):
    cols=family_columns(family)
    keep=(data["geometry"]%2==0) if family=="tree_horizontal" else np.ones(len(data["weight"]),bool)
    X=data["design"][keep][:,cols];Y=data["target"][keep].reshape(keep.sum(),-1);w=data["weight"][keep]
    w=w/w.mean();mu=np.average(Y,axis=0,weights=w)
    sd=np.sqrt(np.average((Y-mu)**2,axis=0,weights=w)).clip(.10,None);Y=(Y-mu)/sd
    xp=None
    if family=="ridge_full":
        xp=StandardScaler().fit(X,sample_weight=w);X=xp.transform(X)
        model=Ridge(alpha=cfg["ridge_alpha"])
    else:model=ExtraTreesRegressor(**cfg["tree"])
    with threadpool_limits(limits=1):model.fit(X,Y,sample_weight=w)
    return dict(family=family,columns=cols,model=model,scaler=xp,mu=mu,sd=sd,n=len(Y))


def variants(family,cfg):
    return [f"{family}/{rule}@{v:.2f}" for rule in cfg["budgets"] for v in cfg["margins"]]+[family+"/forced"]


def select_actions(value,ok,risk,cfg,family):
    # value [slot,geometry,18,4]. No outcomes, statuses or future availability enter admission.
    fill=np.clip(value[:,:,:,1],0,1)
    cash=risk[:,:,None]*value[:,:,:,0]-cfg["primary_fee"]*fill
    harm=risk[:,:,None]*np.maximum(0,value[:,:,:,2])
    active=ok.copy()
    if family=="tree_horizontal":active[:,1::2]=False
    allowed=active[:,:,None]&(fill>=cfg["minimum_predicted_fill"])
    result={}
    for name,penalty in cfg["budgets"].items():
        score=np.where(allowed,cash-penalty*harm,-np.inf).reshape(len(cash),-1)
        best=score.argmax(1);quality=score[np.arange(len(best)),best]
        for margin in cfg["margins"]:
            result[f"{family}/{name}@{margin:.2f}"]=np.where(quality>margin,best,-1).astype(np.int16)
    rank=np.where(active[:,:,None],cash,-np.inf).reshape(len(cash),-1)
    result[family+"/forced"]=np.where(active.any(axis=1),rank.argmax(1),-1).astype(np.int16)
    return result


def predict_model(model,minutes,x,cfg):
    all_={name:[] for name in variants(model["family"],cfg)}
    for k in range(0,len(minutes),1536):
        d,ok,r=make_x(minutes[k:k+1536],x[k:k+1536]);shape=d.shape
        q=d.reshape(-1,shape[-1])[:,model["columns"]]
        if model["scaler"] is not None:q=model["scaler"].transform(q)
        with threadpool_limits(limits=1):pred=model["model"].predict(q)
        pred=(pred*model["sd"]+model["mu"]).reshape(shape[0],N_GEOM,N_ARM,4)
        selections=select_actions(pred,ok,r,cfg,model["family"])
        for n,v in selections.items():all_[n].append(v)
    return {n:np.concatenate(v) for n,v in all_.items()}


def fixed_actions(x,static):
    ok=np.isfinite(x.reshape(len(x),6,-1)).all(axis=2)
    # 24m horizontal, close-confirmed near-wall, 9m maximum.
    fixed={"WAIT":np.full(len(x),-1,np.int16)}
    for name,plan in (("mechanical_24m",2*N_ARM+3),("prior_best_fixed",int(static))):
        fixed[name]=np.where(ok[:,plan//N_ARM],plan,-1).astype(np.int16)
    return fixed


def static_choice(data):
    value=data["static_sum"]/np.maximum(1,data["static_n"])
    return int(value.argmax())


def executed(y,geometry,action,fee):
    a=np.asarray(action,dtype=int);slot=np.arange(len(a));sent=a>=0;safe=np.maximum(a,0)
    chosen=y[slot,safe//N_ARM,safe%N_ARM];st=np.where(sent,chosen[:,0],3)
    if ((st==4)&sent).any():raise ValueError("An action was selected on unsupported prefix geometry")
    fill=st==1;missing=st==2
    close=np.where(fill,chosen[:,1]-fee,np.where(missing,np.nan,0))
    actual_entry=sent&np.isfinite(chosen[:,4]);standing=sent&(st!=0)
    low=np.where(standing,chosen[:,8]-fee*actual_entry,0)
    hi=np.where(standing,chosen[:,9]-fee*actual_entry,0)
    if np.any(hi<low-1e-6):raise ValueError("Inverted standing-order interval")
    wc=np.where(standing,chosen[:,11],0);bc=np.where(standing,chosen[:,10],0)
    risk=np.maximum(.2,.25*geometry.reshape(len(a),6,-1)[slot,safe//N_ARM,0])
    mae=np.where(fill,chosen[:,2],0);give=np.where(fill,chosen[:,3],0)
    return dict(slots=np.ones(len(a),dtype=np.int8),placed=sent,miss=st==0,fill=fill,unknown=missing,
        cash=np.nan_to_num(close),mae=mae,strict=fill&(close>=.5*risk)&(mae<=.75*risk)&(give<=risk),
        favorable=fill&(close>0)&(mae<=1.5*risk)&(give<=2*risk),
        standing_unknown=standing&~(np.isfinite(low)&np.isfinite(hi)),
        standing_ambiguous=standing&(hi-low>1e-6),
        standing_low=np.nan_to_num(low),standing_high=np.nan_to_num(hi),
        standing_strict_lower=actual_entry&(low>=.5*risk)&(wc<=.75*risk),
        standing_strict_upper=actual_entry&(hi>=.5*risk)&(bc<=.75*risk),
        standing_favorable_lower=actual_entry&(low>0)&(wc<=1.5*risk),
        standing_favorable_upper=actual_entry&(hi>0)&(bc<=1.5*risk))


def daily(minute,z):
    phase_=phase(minute)
    key,inv=np.unique((minute//1440)*2+phase_,return_inverse=True)
    sums={k:np.bincount(inv,weights=v,minlength=len(key)) for k,v in z.items()}
    return pd.DataFrame(dict(day=key//2,phase=key%2,**sums))


def score(minute,x,y,actions,costs):
    rows=[]
    for name,a in actions.items():
        for cost in costs:
            d=daily(minute,executed(y,x,a,cost));d["method"]=name;d["fee"]=cost
            rows.append(d)
    return pd.concat(rows,ignore_index=True)


def summary(d):
    """For phase=-1, each day receives mean of its two separate phase accounts."""
    m=d.cash.to_numpy();s=float(np.std(m,ddof=1)/np.sqrt(len(m))) if len(m)>1 else 0.
    rng=np.random.default_rng(719);totals=[]
    for _ in range(10):totals.extend(rng.choice(m,(100,len(m)),replace=True).sum(axis=1))
    s0=float(m.sum());eq=np.r_[0,m.cumsum()];peak=np.maximum.accumulate(eq)
    return dict(days=len(m),sum_cash=s0,mean_cash=float(m.mean()),se_day=s,
        lcb_score=float(m.mean()-1.96*s),ci_lo=float(np.quantile(totals,.025)),ci_hi=float(np.quantile(totals,.975)),
        positive_days=int((m>1e-6).sum()),negative_days=int((m< -1e-6).sum()),
        worst_day=float(m.min()),without_best_two=float(np.sort(m)[:-2].sum()),max_daily_drawdown=float((peak-eq).max()))


def summaries(d):
    skip={"day","phase","method","fee","year"}
    fields=[k for k in d if k not in skip]
    rows=[]
    for (name,cost),g in d.groupby(["method","fee"],sort=False):
        for ph in (0,1,-1):
            if ph<0:
                g2=g.groupby("day")[fields].mean().reset_index()
            else:g2=g[g.phase==ph].sort_values("day")
            totals={k:g2[k].sum() for k in fields if k!="cash"}
            rows.append(dict(method=name,fee=cost,phase=ph,**totals,**summary(g2)))
    return pd.DataFrame(rows)


def shortlist(d,cfg):
    ms=summaries(d)[lambda g:(g.phase==-1)&(g.fee==cfg["primary_fee"])].set_index("method")
    # Input d contains individual-phase rows: compute annual count and per-account year profit directly.
    grouped=d[d.fee==cfg["primary_fee"]].groupby(["method","year"]).agg(cash=("cash","sum"),fills=("fill","sum"))
    year_cash=grouped.cash.unstack();counts=grouped.fills.unstack()
    ms["positive_years"]=(year_cash>1e-6).sum(axis=1)
    ms["filled_all_phases"]=counts.sum(axis=1);ms["min_annual_fills"]=counts.min(axis=1)
    active=ms.index.to_series().str.contains("/")&~ms.index.to_series().str.endswith("/forced")
    enough=(ms.filled_all_phases>=300)&(ms.min_annual_fills>=40)
    admitted=(active&enough&(ms.positive_years>=3))|(ms.index=="WAIT")
    # Mechanical controls remain comparisons rather than candidates for the learned controller.
    ms["admitted"]=admitted
    def best(mask):
        q=ms[mask].sort_values("lcb_score",ascending=False,kind="stable")
        return None if q.empty else str(q.index[0])
    winner=best(admitted);comparator=best(active&enough)
    full=best(ms.index.to_series().str.startswith("tree_full/")&active&enough)
    if comparator is None:comparator=best(ms.index.to_series().str.endswith("/forced"))
    if full is None:full="tree_full/forced"
    frozen=list(dict.fromkeys(["WAIT","mechanical_24m","prior_best_fixed",winner,comparator,full,
                    *[f+"/"+full.split("/",1)[1] for f in cfg["models"]]]))
    return dict(primary=winner,active_comparator=comparator,full_tree=full,frozen_methods=frozen),ms.reset_index()


def regimes(minute,x):
    t=pd.DatetimeIndex(pd.to_datetime(minute,unit="m",utc=True));ny=t.tz_convert("America/New_York")
    lon=t.tz_convert("Europe/London");nm=np.asarray(ny.hour*60+ny.minute);lm=np.asarray(lon.hour*60+lon.minute)
    reg=np.where((nm>=500)&(nm<720),"US_morning",np.where((nm>=720)&(nm<1020),"US_afternoon",
                 np.where((lm>=480)&(lm<1020),"London","Asia_or_overnight")))
    mismatch=np.asarray((lon.tz_localize(None)-ny.tz_localize(None))!=pd.Timedelta(hours=5))
    valid=np.isfinite(x.reshape(len(x),6,-1)).all(axis=2)
    coverage=np.sum(valid*(1<<np.arange(6))[None,:],axis=1).astype("int16")
    return reg,mismatch,coverage


def digest_features(minute,x):
    digest=hashlib.sha256()
    digest.update(np.ascontiguousarray(minute).view(np.uint8))
    digest.update(np.ascontiguousarray(x).view(np.uint8))
    return digest.hexdigest()


def controls(minute,x,y,methods,fee,year):
    reg,mismatch,coverage=regimes(minute,x)
    cal=pd.DataFrame(dict(day=minute//1440,utc=minute%1440,phase=phase(minute),coverage=coverage,
                          month=pd.to_datetime(minute,unit="m",utc=True).month,dst=mismatch))
    cal["window"]=cal.utc//180
    rng=np.random.default_rng(6193+year);rows=[];sub=[]
    for name,actions in methods.items():
        if name in ("WAIT","mechanical_24m","prior_best_fixed"):continue
        z=executed(y,x,actions,fee)
        for label in np.unique(reg):
            mask=reg==label;sub.append(dict(year=year,method=name,regime=label,
                **{k:float(v[mask].sum()) for k,v in z.items()}))
        # Match exact decision times; fixed tactic 1 preserves chosen geometry and directional role.
        mechanical=np.where(actions>=0,(np.maximum(actions,0)//18)*18+3+np.maximum(actions,0)%3,-1)
        # Alternative side swaps near/far, leaves the predeclared OCO cases alone.
        roles=np.maximum(actions,0)%3
        swapped=np.where((actions>=0)&(roles<2),actions+1-2*roles,actions)
        for label,a in (("same_gate_zone_role_tactic1",mechanical),("same_gate_zone_tactic_swap_role",swapped)):
            s=executed(y,x,a,fee)
            pair=~(z["unknown"]|s["unknown"])
            rows.append(dict(year=year,method=name,control=label,draw=-1,paired=int(pair.sum()),
                             policy_cash=float(z["cash"][pair].sum()),control_cash=float(s["cash"][pair].sum()),
                             control_placed=int((a>=0).sum()),control_fills=int(s["fill"].sum()),
                             changed_slots=int((a!=actions).sum())))
        for label,keys in (("same_date_phase_window",["day","phase","window","coverage"]),
                           ("same_month_minute_dst",["month","utc","dst","coverage"])):
            groups=[v for v in cal.groupby(keys).indices.values() if len(v)>1 and np.any(actions[v]!=actions[v[0]])]
            for i in range(64):
                a=actions.copy()
                for ids in groups:a[ids]=rng.permutation(actions[ids])
                q=executed(y,x,a,fee);pair=~(z["unknown"]|q["unknown"])
                rows.append(dict(year=year,method=name,control=label,draw=i,paired=int(pair.sum()),
                        policy_cash=float(z["cash"][pair].sum()),control_cash=float(q["cash"][pair].sum()),
                        control_placed=int((a>=0).sum()),control_fills=int(q["fill"].sum()),changed_slots=int((a!=actions).sum())))
    return pd.DataFrame(rows),pd.DataFrame(sub)


def wait_year(src,y,wait):
    f=src/f"{y}.npz"
    while not f.exists() and wait:time.sleep(15)
    if not f.exists():raise FileNotFoundError(f)


def train(src,out,wait=False):
    cfg=config();out.mkdir(parents=True,exist_ok=True);cache=out/"fit_cache";cache.mkdir(exist_ok=True)
    meta=json.loads((src/"protocol.json").read_text())
    if meta["years"][1]>2023:raise ValueError("Mixed evaluation and learning tape is not permitted")
    identity=dict(cfg=cfg,tape_protocol_sha256=sha256(src/"protocol.json"),source_sha256=sha256(Path(__file__)))
    receipt=out/"contract.json"
    if receipt.exists() and json.loads(receipt.read_text())!=identity:raise ValueError("Changed study; use a fresh output")
    write_json(receipt,identity)
    for yy in range(2012,2023):
        wait_year(src,yy,wait)
        if not (cache/f"{yy}.npz").exists():pack_year(src,yy,cache,cfg)
        if yy not in cfg["validation_years"]:continue
        fd=out/"folds"/str(yy);fd.mkdir(parents=True,exist_ok=True)
        if (fd/"complete.json").exists():continue
        print("Fitting",yy,flush=True)
        tr=train_set(cache,range(yy-5,yy));m,x,y,_=read_year(src,yy,"fit");act=fixed_actions(x,static_choice(tr));details={}
        for family in cfg["models"]:
            model=fit(tr,family,cfg);act.update(predict_model(model,m,x,cfg));details[family]=model["n"]
            print(yy,family,flush=True)
        key=pd.DataFrame(act);key.insert(0,"minute",m);key.to_parquet(fd/"decisions.parquet",index=False)
        daily_scores=score(m,x,y,act,cfg["costs"]);daily_scores["year"]=yy
        daily_scores.to_parquet(fd/"daily.parquet",index=False)
        write_json(fd/"complete.json",dict(fit_years=list(range(yy-5,yy)),tested=yy,
             source_sha256=sha256(src/f"{yy}.npz"),features_sha256=digest_features(m,x),fit_rows=details,
             choices_sha256=sha256(fd/"decisions.parquet"),daily_sha256=sha256(fd/"daily.parquet")))
        del tr,m,x,y,daily_scores
    blocks=[pd.read_parquet(out/"folds"/str(yy)/"daily.parquet") for yy in cfg["validation_years"]]
    daily_full=pd.concat(blocks,ignore_index=True);chosen,ranks=shortlist(daily_full,cfg)
    ranks.to_csv(out/"selection.csv",index=False);write_json(out/"frozen_spec.json",chosen)
    yearstats=[]
    for year,b in zip(cfg["validation_years"],blocks):
        s=summaries(b);s["year"]=year;yearstats.append(s)
    pd.concat(yearstats,ignore_index=True).to_csv(out/"yearly.csv",index=False)
    all_s=summaries(daily_full);all_s.to_csv(out/"aggregate.csv",index=False)
    # Fit final artifacts before any evaluation source or label is opened.
    bundle=out/"checkpoint";bundle.mkdir(exist_ok=True)
    tr=train_set(cache,cfg["frozen_fit"]);schemas={}
    for name in sorted({k.split("/")[0] for k in chosen["frozen_methods"] if "/" in k}):
        model=fit(tr,name,cfg);dest=bundle/(name+".joblib");joblib.dump(model,dest,compress=3)
        schemas[name]=dict(file=dest.name,sha256=sha256(dest),columns=[COLUMNS[i] for i in model["columns"]],n=model["n"])
    spec=dict(chosen=chosen,train_years=cfg["frozen_fit"],config=cfg,contracts=meta,models=schemas,
              static=static_choice(tr),source_sha256=sha256(Path(__file__)))
    write_json(bundle/"frozen.json",spec);del tr
    controls_= [];regimes_=[]
    wanted={chosen["active_comparator"],chosen["primary"],chosen["full_tree"]}
    for yy in cfg["validation_years"]:
        m,x,y,_=read_year(src,yy,"fit");d=pd.read_parquet(out/"folds"/str(yy)/"decisions.parquet")
        named={k:d[k].to_numpy() for k in wanted};cc,rr=controls(m,x,y,named,cfg["primary_fee"],yy)
        controls_.append(cc);regimes_.append(rr)
        del m,x,y
    pd.concat(controls_,ignore_index=True).to_csv(out/"matched_controls.csv",index=False)
    pd.concat(regimes_,ignore_index=True).to_csv(out/"regimes.csv",index=False)
    write_json(out/"complete.json",dict(status="FROZEN_PRE_2023",chosen=chosen,folds=cfg["validation_years"],
                         frozen_sha256=sha256(bundle/"frozen.json"),code_sha256=sha256(Path(__file__))))


def predict_year(checkpoint_dir,year_npz,out_dir,signals=None):
    """Apply a fixed 2018–22 model. Reuse the signal file on separately replayed cost tapes."""
    year_npz=Path(year_npz);out_dir=Path(out_dir);checkpoint_dir=Path(checkpoint_dir)
    year=int(year_npz.stem);meta=years_allowed(year_npz.parent,year,"apply")
    f=json.loads((checkpoint_dir/"frozen.json").read_text());cfg=f["config"]
    if f["train_years"]!=list(range(2018,2023)) or meta["actions"]!=f["contracts"]["actions"]:
        raise ValueError("Frozen checkpoint/tape mismatch")
    out_dir.mkdir(parents=True,exist_ok=False)
    with np.load(year_npz,allow_pickle=False) as z:m,x=z["minute"],z["x"]
    dx=digest_features(m,x)
    if signals is None:
        act=fixed_actions(x,f["static"])
        for name,v in f["models"].items():
            src=checkpoint_dir/v["file"]
            if sha256(src)!=v["sha256"]:raise ValueError("Changed checkpoint")
            act.update(predict_model(joblib.load(src),m,x,cfg))
        act={k:act[k] for k in f["chosen"]["frozen_methods"]}
        keys=pd.DataFrame(act);keys.insert(0,"minute",m)
        keys.to_parquet(out_dir/"signals.parquet",index=False)
    else:
        signals=Path(signals);sig=json.loads((signals.parent/"receipt.json").read_text())
        if sig["features_sha256"]!=dx or sig["frozen_sha256"]!=sha256(checkpoint_dir/"frozen.json") or sig["signals_sha256"]!=sha256(signals):
            raise ValueError("External signal/tape state mismatch")
        keys=pd.read_parquet(signals)
        if not np.array_equal(keys.minute,m):raise ValueError("Different origin grid")
        act={k:keys[k].to_numpy() for k in f["chosen"]["frozen_methods"]}
        keys.to_parquet(out_dir/"signals.parquet",index=False)
    with np.load(year_npz,allow_pickle=False) as z:y=z["y"].reshape(len(m),6,18,len(RESULT))
    d=score(m,x,y,act,[meta["fee"]]);d["year"]=year;d.to_parquet(out_dir/"daily.parquet",index=False)
    summaries(d).to_csv(out_dir/"summary.csv",index=False)
    interest={k:act[k] for k in set([f["chosen"]["primary"],f["chosen"]["active_comparator"],f["chosen"]["full_tree"]])}
    cc,rr=controls(m,x,y,interest,meta["fee"],year);cc.to_csv(out_dir/"matched_controls.csv",index=False);rr.to_csv(out_dir/"regimes.csv",index=False)
    write_json(out_dir/"receipt.json",dict(status="FROZEN_APPLIED",year=year,execution_fee=meta["fee"],
            frozen_sha256=sha256(checkpoint_dir/"frozen.json"),features_sha256=dx,
            signals_sha256=sha256(out_dir/"signals.parquet"),tape_sha256=sha256(year_npz),code_sha256=sha256(Path(__file__))))


def main():
    p=argparse.ArgumentParser();m=p.add_subparsers(dest="cmd",required=True)
    tr=m.add_parser("train");tr.add_argument("source",type=Path);tr.add_argument("out",type=Path);tr.add_argument("--wait-for-tapes",action="store_true")
    ev=m.add_parser("apply");ev.add_argument("checkpoint",type=Path);ev.add_argument("year_npz",type=Path);ev.add_argument("out",type=Path)
    ev.add_argument("--signals",type=Path)
    a=p.parse_args()
    if a.cmd=="train":train(a.source,a.out,a.wait_for_tapes)
    else:predict_year(a.checkpoint,a.year_npz,a.out,a.signals)


if __name__=="__main__":main()
