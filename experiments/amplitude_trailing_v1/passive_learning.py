"""Feature-sealed, same-signal learning of taker versus native evidence-backed FIFO entry."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from experiments.amplitude_oracle_v1 import episodes,kernel
from experiments.amplitude_oracle_v1.run import sha256
from .profit_data import flow_at,source_flow,strip
from .quote_null_data import write_json
from .quote_null_report import resampled_days,interval
from .passive_study import MODES

HERE=Path(__file__).resolve().parent
NS=kernel.NS
LAT=100_000_000
FEE=.30
EXITS=("hard","trail")
ARENA=[("WAIT","cash")]+[(m,e) for m in MODES for e in EXITS]
FAMILIES=("free","execution","fallback")
ENTRY_COLS=["origin_id","entry_id","side","entry_mode","entry_level","confirm_distance","target_level","stop_level","risk_unit"]
ORIGIN_COLS=["date","origin_id","decision_ns","quote_index","segment","eligible","admission_reason","lower","upper","width",
             "position_frac","spread","iterations","low_visits","high_visits","low_shift_frac","high_shift_frac",
             "width_change_frac","center_shift_frac","outside_fraction","path_efficiency","center_crossings"]
PRICE=["side","clock_sin","clock_cos","width_log","risk_log","initial_spread_r","initial_position","iterations",
       "crossings","near_visits","far_visits","wall_shift","opposite_shift","width_change","center_shift",
       "outside","initial_efficiency","signal_age","left_ttl","spread_r","room_r","stop_r","signed_position",
       "path_1s","path_3s","path_5s","path_10s","path_20s","path_30s","path_abs_10s","path_abs_30s"]
FLOW=["book_imb","flow_5","flow_30","flow_activity","flow_unknown","book_depth","book_size","book_add","book_remove","book_matched"]
CONFIG=json.loads((HERE/"passive_learning_protocol.json").read_text())


def day_x(study,date):
    """Do not even open passive outcome files when building X, including signal clocks."""
    day=episodes.load_native(date)
    flow=source_flow(date)
    ds=study/"days"/date
    orig=pd.read_parquet(ds/"origins.parquet",columns=ORIGIN_COLS)
    ep=ds/"entries.parquet"
    entries=pd.read_parquet(ep,columns=ENTRY_COLS) if ep.exists() else pd.DataFrame(columns=ENTRY_COLS)
    contracts={(e.origin_id,e.entry_mode,e.side):e for e in entries.itertuples(index=False)}
    bounds=np.r_[0,np.flatnonzero(np.diff(day.segment))+1,len(day.segment)]
    rows=[]
    for o in orig.itertuples(index=False):
        side=1 if o.position_frac<=.5 else -1
        for mode in ("touch","return"):
            r=dict(date=date,origin_id=o.origin_id,origin_ns=o.decision_ns,entry_mode=mode,entry_id=-1,
                   gate="INELIGIBLE",gate_ns=-1,quote_ns=-1,flow_record_ns=-1,flow_known=False,eligible=bool(o.eligible),
                   risk=max(.5,.25*o.width) if np.isfinite(o.width) else .5,gate_bid=np.nan,gate_ask=np.nan)
            r.update({k:np.nan for k in PRICE+FLOW})
            rows.append(r)
            if not o.eligible: continue
            e=contracts[o.origin_id,mode,side]
            r["entry_id"]=int(e.entry_id);r["risk"]=e.risk_unit
            i=int(o.quote_index); loc=np.searchsorted(bounds,i,"right")-1
            lo=bounds[loc];hi=min(bounds[loc+1],day.t_ns.searchsorted(o.decision_ns+126*NS,"right"))
            t=day.t_ns[i:hi];bid=day.bid[i:hi];ask=day.ask[i:hi]
            plan=np.array([side,e.entry_level,e.confirm_distance,e.target_level,e.stop_level,540.,0.,0.])
            anchor=t.searchsorted(o.decision_ns,"right")-1
            status,why,idx,clock=kernel._entry(t,bid,ask,int(anchor),int(o.decision_ns),plan,120*NS,0,5*NS)
            if status!=1:
                r["gate"]="UNOBSERVED" if status==2 else "NO_SIGNAL"
                continue
            if clock+LAT>o.decision_ns+120*NS:
                r["gate"]="AFTER_ORDER_DEADLINE"
                continue
            j=i+idx
            if day.t_ns[j]>clock or day.segment[j]!=o.segment:
                raise ValueError("Invalid causal price signal")
            b=day.bid[j];a=day.ask[j];mid=(a+b)*.5;risk=e.risk_unit
            quote=a if side==1 else b
            secs=(clock//NS)%86400
            ft,fe,adm,_=flow
            fi=ft.searchsorted(clock,"right")-1
            published=int(ft[fi]) if fi>=0 else -1
            valid=fi>=0 and fe[fi]==day.epoch[j] and adm[fi] and clock-ft[fi]<=2*NS
            feats=flow_at(clock,day.epoch[j],side,flow)
            path=strip(clock,lo,day,side,risk)
            path.pop("path_spread")
            age=(clock-o.decision_ns)/NS
            r.update(gate="OBSERVED",gate_ns=int(clock),quote_ns=int(day.t_ns[j]),flow_record_ns=published,
                     flow_known=bool(valid),gate_bid=b,gate_ask=a,side=side,clock_sin=np.sin(2*np.pi*secs/86400),
                     clock_cos=np.cos(2*np.pi*secs/86400),width_log=np.log1p(o.width),risk_log=np.log1p(risk),
                     initial_spread_r=o.spread/risk,initial_position=o.position_frac if side==1 else 1-o.position_frac,
                     iterations=np.log1p(o.iterations),crossings=np.log1p(o.center_crossings),
                     near_visits=np.log1p(o.low_visits if side==1 else o.high_visits),
                     far_visits=np.log1p(o.high_visits if side==1 else o.low_visits),wall_shift=o.low_shift_frac if side==1 else -o.high_shift_frac,
                     opposite_shift=o.high_shift_frac if side==1 else -o.low_shift_frac,width_change=o.width_change_frac,
                     center_shift=side*o.center_shift_frac,outside=o.outside_fraction,initial_efficiency=o.path_efficiency,
                     signal_age=age/120,left_ttl=(120-age)/120,spread_r=(a-b)/risk,
                     room_r=(side*(e.target_level-quote)-FEE)/risk,stop_r=side*(quote-e.stop_level)/risk,
                     signed_position=((mid-o.lower)/o.width if side==1 else (o.upper-mid)/o.width),**path,**feats)
    df=pd.DataFrame(rows)
    if df.duplicated(["origin_id","entry_mode"]).any() or (df.flow_record_ns>df.gate_ns).any() or (df.quote_ns>df.gate_ns).any():
        raise ValueError("Decision projection lost chronological identity")
    return df


def project(study,train,ev,out):
    out.mkdir(exist_ok=True,parents=True)
    folder=out/"x";folder.mkdir(exist_ok=True)
    t=json.loads((train/"protocol.json").read_text());v=json.loads((ev/"protocol.json").read_text())
    if t["parent"]!=sha256(study/"receipt.json") or v["parent"]!=t["parent"]: raise ValueError("Wrong source study")
    dates=t["dates"]+v["dates"]
    code=inspect.getsource(day_x)+json.dumps([ORIGIN_COLS,ENTRY_COLS,PRICE,FLOW])
    ident=dict(config=CONFIG,projection_source=hashlib.sha256(code.encode()).hexdigest(),
               dependency_hashes={str(f.name):sha256(f) for f in (HERE/"profit_data.py",Path(kernel.__file__),Path(episodes.__file__))},
               parent=t["parent"],raw_train=sha256(train/"protocol.json"),
               raw_evaluation=sha256(ev/"protocol.json"),train=t["dates"],evaluation=v["dates"])
    pp=out/"projection_protocol.json"
    if pp.exists() and json.loads(pp.read_text())!=ident: raise ValueError("Changed projection, use a different output path")
    write_json(pp,ident)
    files={}
    for i,date in enumerate(dates):
        dest=folder/(date+".parquet")
        if not dest.exists():
            f=day_x(study,date);tmp=dest.with_suffix(".partial");f.to_parquet(tmp,index=False,compression="zstd");tmp.replace(dest)
        files[date]=sha256(dest)
        if (i+1)%20==0:print("projected",i+1,len(dates),flush=True)
    write_json(out/"x_seal.json",dict(files=files,protocol=sha256(pp),feature_allowlist=PRICE+FLOW))


def features(out,dates):
    return pd.concat([pd.read_parquet(out/"x"/(d+".parquet")) for d in dates],ignore_index=True)


def rawlabels(directory,dates,x):
    """Only call on the evaluation partition once eval_actions.parquet is hashed."""
    raw=pd.concat([pd.read_parquet(directory/"days"/(d+".parquet")) for d in dates],ignore_index=True)
    key=["entry_id","method"]
    if raw.duplicated(key).any(): raise ValueError("Duplicate method panel")
    obs=x[x.gate=="OBSERVED"]
    m=raw[raw.method=="market"][["entry_id","status","fill_ns"]]
    m=obs.merge(m,on="entry_id",validate="one_to_one")
    if ((m.status==1)&(m.gate_ns+LAT!=m.fill_ns)).any() or (m.status==0).any():
        raise ValueError("Independently discovered trigger and recorded taker disagree")
    # Every recorded successful taker must have been visible to the independent signal scanner.
    got=set(raw.loc[(raw.method=="market")&(raw.status==1),"entry_id"])
    if got-set(obs.entry_id): raise ValueError("Unreflected successful market trigger")
    idx={v:i for i,v in enumerate(x.entry_id) if v>=0}
    n=len(x);k=len(ARENA)
    y={name:np.full((n,k),np.nan) for name in ("net","mae","giveback","hs","post","hold","price","fill","proof","stamp")}
    for val in y.values():val[:,0]=0.
    y["net"][:]=0.
    active_unknown=x.gate.isin(["OBSERVED","UNOBSERVED"]).to_numpy()
    y["net"][active_unknown,1:]=np.nan
    y["fill"][:,1:]=0.;y["fill"][active_unknown,1:]=np.nan
    for mi,method in enumerate(MODES):
        a=raw[raw.method==method]
        z=np.array([idx[v] for v in a.entry_id],int)
        for ei,e in enumerate(EXITS):
            j=1+2*mi+ei
            values={"net":a[e+"_net"],"mae":a[e+"_mae"],"giveback":a[e+"_giveback"],"hs":a[e+"_halfspread"],
                    "post":a[e+"_post10"],"hold":a[e+"_hold"],"price":a.fill_px,"stamp":(a.fill_ns.to_numpy()-x.origin_ns.to_numpy()[z])/NS,
                    "fill":np.where(a.status==2,np.nan,(a.status==1).astype(float)),
                    "proof":np.select([a.fill_proof=="aggressive",a.fill_proof=="fallback_cross",a.status==1],[1,2,3],default=0)}
            for k,v in values.items():y[k][z,j]=v
    return raw,y


def design(x,flow):
    fields=PRICE+(FLOW if flow else [])
    v=x[fields].to_numpy(float)
    raw=np.nan_to_num(np.clip(v,-8.,8.))
    groups=[raw,np.isnan(v).astype(float)]
    room=raw[:,PRICE.index("room_r")];spread=raw[:,PRICE.index("spread_r")]
    groups.append(np.column_stack([room**2/8,spread**2,np.abs(raw[:,PRICE.index("path_10s")]),
                                  room*raw[:,PRICE.index("initial_efficiency")]]))
    if flow:
        ff=raw[:,len(PRICE):]
        groups.extend([ff*spread[:,None],ff*raw[:,PRICE.index("path_5s"),None]])
    return np.column_stack(groups)


def _ridge(z,y,ok,alpha=45.):
    if np.sum(ok)<5:
        return np.r_[np.zeros(z.shape[1]),np.nanmean(y[ok]) if np.any(ok) else 0.]
    m=Ridge(alpha=alpha)
    m.fit(z[ok],np.clip(y[ok],-8.,8.))
    return np.r_[m.coef_,m.intercept_]


def fit(x,y,flow):
    signal=x.gate.eq("OBSERVED").to_numpy()
    z=design(x,flow);risk=x.risk.to_numpy()
    scale=np.maximum(np.std(z[signal],axis=0),.25);mean=np.mean(z[signal],axis=0)
    z=np.clip((z-mean)/scale,-7.,7.)
    net=y["net"]/risk[:,None];fill=y["fill"]
    base=net[:,1]
    weights=np.zeros((3,len(ARENA),z.shape[1]+1))
    for j in range(1,len(ARENA)):
        delta=net[:,j]-base if j!=1 else base
        weights[0,j]=_ridge(z,delta,signal&np.isfinite(delta))
        weights[1,j]=_ridge(z,fill[:,j],signal&np.isfinite(fill[:,j]))
        weights[2,j]=_ridge(z,net[:,j],signal&(fill[:,j]==1)&np.isfinite(net[:,j]))
    return dict(mean=mean,scale=scale,weights=weights)


def predict(x,model,flow,kind):
    z=design(x,flow);z=np.clip((z-model["mean"])/model["scale"],-7.,7.)
    z=np.column_stack([z,np.ones(len(x))]);w=model["weights"]
    if kind=="paired":
        s=z@w[0].T
        s[:,2:]+=s[:,1,None]
    else:
        s=np.clip(z@w[1].T,0.,1.)*(z@w[2].T)
    s[:,0]=0.
    return s


def allowed(family):
    return [a for a,(method,e) in enumerate(ARENA) if (family=="free" or a!=0)
            and (family!="fallback" or method=="market" or method.endswith("_cross"))]


def default(family):return 0 if family=="free" else 1


def decide(x,score,family,hurdle):
    armset=np.array(allowed(family))
    base=default(family)
    a=armset[np.argmax(score[:,armset],axis=1)]
    best=score[np.arange(len(a)),a]
    a=np.where(best>score[:,base]+hurdle,a,base)
    return np.where(x.gate.eq("OBSERVED"),a,-1).astype(np.int16)


def fixed_action(x,a):
    return np.where(x.gate.eq("OBSERVED"),a,-1).astype(np.int16)


def payoff(x,y,actions,always_cash=False):
    ii=np.arange(len(x));v=y["net"][ii,np.maximum(0,actions)].copy()
    v[x.gate.ne("OBSERVED").to_numpy()]=0.
    if not always_cash:v[x.gate.eq("UNOBSERVED").to_numpy()]=np.nan
    return v


def score(x,v):
    penal=np.where(np.isfinite(v),v,-x.risk.to_numpy())
    return float(pd.Series(penal).groupby(x.date.to_numpy()).mean().mean())


def index_subset(y,ix):
    return {k:v[ix] for k,v in y.items()}


def static_choice(x,y,family):
    return max([default(family)]+allowed(family),key=lambda a:score(x,payoff(x,y,fixed_action(x,a),a==0)))


GRID=[(flow,kind,th) for flow in (False,True) for kind in ("paired","factored") for th in (0.,.15)]


def name(item):
    if isinstance(item,str):return item
    return f"{'flow' if item[0] else 'price'}_{item[1]}_{item[2]:.2f}"


def freeze(train,out):
    protocol=json.loads((out/"projection_protocol.json").read_text());dates=protocol["train"]
    x=features(out,dates);_,all_y=rawlabels(train,dates,x)
    rows=[];policies={};model_files=[];fill_rates={}
    for mode in ("touch","return"):
        mask=x.entry_mode.eq(mode).to_numpy()
        xm=x[mask].reset_index(drop=True);ym=index_subset(all_y,mask)
        fill_rates[mode]=np.nanmean(ym["fill"][xm.gate.eq("OBSERVED")],axis=0).tolist()
        for month in CONFIG["folds"]:
            before=xm.date.lt(month+"-01").to_numpy();during=xm.date.str.startswith(month).to_numpy()
            xt=xm[before].reset_index(drop=True);yt=index_subset(ym,before)
            xv=xm[during].reset_index(drop=True);yv=index_subset(ym,during)
            models={f:fit(xt,yt,f) for f in (False,True)}
            preds={(f,k):predict(xv,models[f],f,k) for f in models for k in ("paired","factored")}
            for family in FAMILIES:
                fixed=static_choice(xt,yt,family)
                for rule in ["default","static"]+GRID:
                    a=default(family) if rule=="default" else fixed if rule=="static" else None
                    act=fixed_action(xv,a) if a is not None else decide(xv,preds[rule[:2]],family,rule[2])
                    v=payoff(xv,yv,act,a==0)
                    rows.append(dict(mode=mode,month=month,family=family,rule=name(rule),static_arm=-1 if a is None else a,
                                     score=score(xv,v),known=int(np.isfinite(v).sum()),scheduled=len(xv),
                                     sum_net=float(np.nansum(v)),orders=int((act>0).sum())))
        for f in (False,True):
            model=fit(xm,ym,f);path=out/f"model_{mode}_{int(f)}.npz"
            np.savez_compressed(path,**model);model_files.append(path.name)
        dst={}
        val=pd.DataFrame(rows)
        for family in FAMILIES:
            means=val[(val["mode"]==mode)&(val.family==family)].groupby("rule").score.mean().to_dict()
            pick=lambda ids:max(ids,key=lambda v:means[name(v)])
            ranked=["default","static"]+GRID
            dst[family]=dict(chosen=pick(ranked),active_probe=pick(GRID),static_arm=static_choice(xm,ym,family))
        policies[mode]=dst
    pd.DataFrame(rows).to_csv(out/"development_folds.csv",index=False)
    receipt=dict(policies=policies,dates=dates,development_fill_rates=fill_rates,source=sha256(train/"complete.json"),
                 x_seal=sha256(out/"x_seal.json"),arm_catalog=ARENA,models={f:sha256(out/f) for f in model_files})
    write_json(out/"frozen.json",receipt)


def seal_actions(out):
    receipt=json.loads((out/"frozen.json").read_text())
    protocol=json.loads((out/"projection_protocol.json").read_text())
    x=features(out,protocol["evaluation"])
    result=[];expectations=[]
    for mode in ("touch","return"):
        xv=x[x.entry_mode.eq(mode)].reset_index(drop=True)
        models={f:np.load(out/f"model_{mode}_{int(f)}.npz") for f in (False,True)}
        preds={(f,k):predict(xv,models[f],f,k) for f in models for k in ("paired","factored")}
        frame=xv[["date","origin_id","entry_id","entry_mode","gate","gate_ns","risk"]].copy()
        sel=xv.gate.eq("OBSERVED").to_numpy()
        for f,model in models.items():
            zv=np.clip((design(xv,f)-model["mean"])/model["scale"],-7.,7.)
            zv=np.column_stack([zv,np.ones(len(xv))]);fill=np.clip(zv@model["weights"][1].T,0.,1.)
            for a in range(1,len(ARENA)):
                expectations.append(pd.DataFrame(dict(date=xv.date[sel],origin_id=xv.origin_id[sel],entry_mode=mode,
                    arm=a,flow=f,p_fill=fill[sel,a],paired_value_r=preds[f,"paired"][sel,a],
                    factored_value_r=preds[f,"factored"][sel,a])))
        for family,meta in receipt["policies"][mode].items():
            for role in ("chosen","active_probe","static","default"):
                rule=meta.get(role,role)
                a=default(family) if rule=="default" else meta["static_arm"] if rule=="static" else None
                act=fixed_action(xv,a) if a is not None else decide(xv,preds[tuple(rule[:2])],family,rule[2])
                frame[family+"_"+role]=act
                frame[family+"_"+role+"_always_cash"]=a==0
        result.append(frame)
    pd.concat(result,ignore_index=True).to_parquet(out/"eval_actions.parquet",index=False,compression="zstd")
    pd.concat(expectations,ignore_index=True).to_parquet(out/"eval_forecasts.parquet",index=False,compression="zstd")
    write_json(out/"actions_seal.json",dict(frozen=sha256(out/"frozen.json"),x=sha256(out/"x_seal.json"),
                                           selected=sha256(out/"eval_actions.parquet"),forecasts=sha256(out/"eval_forecasts.parquet")))


def daily_ci(values,date):
    s=pd.Series(values).groupby(np.asarray(date)).mean()
    s=s.dropna()
    if not len(s):return np.nan,np.nan,np.nan
    return interval(s.to_numpy()[None,:],resampled_days(len(s),2000,min(5,len(s))))


def expected_shortfall(vals):
    a=np.sort(vals[np.isfinite(vals)])
    return float(a[:max(1,int(np.ceil(len(a)*.05)))].mean()) if len(a) else np.nan


def gather(y,key,a):
    return y[key][np.arange(len(a)),np.maximum(0,a)]


def decomposition(x,y,actions,role,always_cash):
    """Identity on paired outcomes, including no-fill profits forgone and losses avoided."""
    obs=x.gate.eq("OBSERVED").to_numpy()
    armed=obs&(actions>0)
    # Keep chosen management when asking what an identical signal taker would have made.
    # For WAIT, use hard only in the independent full-taker benchmark; omit from execution decomposition.
    market=np.where(actions>0,1+(actions-1)%2,1)
    a=payoff(x,y,actions,always_cash);m=payoff(x,y,market)
    f=gather(y,"fill",actions);mf=gather(y,"fill",market)
    pair=armed&np.isfinite(a)&np.isfinite(m)&(mf==1)
    paid=pair&(f==1);miss=pair&(f==0)
    side=x.side.to_numpy()
    price=side*(gather(y,"price",market)-gather(y,"price",actions))
    hss=gather(y,"hs",market)-gather(y,"hs",actions)
    timing=price-hss
    exit_value=a-m-price
    impossible=pair&~(paid|miss)
    if impossible.any():raise ValueError("Missing measurable execution partition")
    net_diff=float((a[pair]-m[pair]).sum());price_sum=float(price[paid].sum())
    exit_sum=float(exit_value[paid].sum())
    avoided=float(-np.minimum(m[miss],0).sum());missed=float(np.maximum(m[miss],0).sum())
    if not np.isclose(net_diff,price_sum+exit_sum+avoided-missed,rtol=0.,atol=1e-6):
        raise ValueError("Entry versus exit decomposition failed")
    post_a=gather(y,"post",actions);post_m=gather(y,"post",market)
    post_pair=paid&np.isfinite(post_a)&np.isfinite(post_m)
    pr=gather(y,"proof",actions)
    proven=paid&(pr==3);fallback=paid&(pr==2)
    age=gather(y,"stamp",actions)-gather(y,"stamp",market)
    cond=pd.DataFrame({"date":x.date,"side":x.side,"paired":pair,"paid":paid,"m":m,"pnl":a})
    c=cond[cond.paired].copy()
    if len(c):
        rate=c.groupby(["date","side"]).paid.transform("mean")
        expected=float((rate*c.m).sum())
    else:expected=0.
    out=dict(role=role,observed=int(obs.sum()),armed=int(armed.sum()),paired_known=int(pair.sum()),paired_fills=int(paid.sum()),
             fifo_proof_fills=int(proven.sum()),fallback_fills=int(fallback.sum()),no_fill=int(miss.sum()),
             paired_delta=net_diff,entry_price_saving=price_sum,own_halfspread_saving=float(hss[paid].sum()),
             timing_component=float(timing[paid].sum()),exit_remainder=exit_sum,
             missed_positive_market=missed,avoided_negative_market=avoided,
             market_net_on_actual_fills=float(m[paid].sum()),market_net_on_misses=float(m[miss].sum()),
             market_same_count_random_expected=expected,selection_component_vs_random=float(m[paid].sum()-expected),
             net_vs_same_count_random=float(a[paid].sum()-expected),paired_positive_center=int((m[paid]>0).sum()),
             common_markout_n=int(post_pair.sum()),signed_10s_passive=float(np.mean(post_a[post_pair])) if post_pair.any() else np.nan,
             signed_10s_same_signal_market=float(np.mean(post_m[post_pair])) if post_pair.any() else np.nan,
             signed_10s_fill_difference=float(np.mean(post_a[post_pair]-post_m[post_pair])) if post_pair.any() else np.nan,
             paid_delay_s_mean=float(age[paid].mean()) if paid.any() else np.nan,
             time_variation="same-date, same-side expected market return after randomly thinning to the observed count; diagnostic only")
    sub=[]
    for label,incl in (("fifo_proven",proven),("fallback_cross",fallback),("aggressive",paid&(pr==1))):
        k=incl&post_pair
        sub.append(dict(role=role,execution=label,common_fills=int(incl.sum()),
                        observed_markouts=int(k.sum()),entry_improvement=float(price[incl].sum()),
                        halfspread_improvement=float(hss[incl].sum()),timing=float(timing[incl].sum()),
                        delta_net=float((a[incl]-m[incl]).sum()),exit_component=float(exit_value[incl].sum()),
                        mean_post10=float(np.mean(post_a[k])) if k.any() else np.nan,
                        paired_market_post10=float(np.mean(post_m[k])) if k.any() else np.nan))
    return out,sub


def stats(x,y,action,role,always_cash,hurdle=.0):
    obs=x.gate.eq("OBSERVED").to_numpy()
    pnl=payoff(x,y,action,always_cash)
    fill=gather(y,"fill",action)
    paid=obs&(action>0)&(fill==1)&np.isfinite(pnl)
    if hurdle:pnl=pnl-hurdle*paid
    known=np.isfinite(pnl)
    menu_all=np.isfinite(y["net"][:,1:]).all(axis=1)
    full=obs&menu_all
    r=x.risk.to_numpy();dd=gather(y,"giveback",action);mae=gather(y,"mae",action)
    risk=mae+FEE+hurdle
    strict=paid&(pnl+1e-8>=.5*r)&(mae<=.75*r+1e-8)&(dd<=r+1e-8)
    fav=paid&(pnl>1e-8)&(mae<=1.5*r+1e-8)&(dd<=2*r+1e-8)
    mean,lo,hi=daily_ci(pnl,x.date)
    penalty=np.where(known,pnl,-r)
    d=dict(role=role,extra_fee=hurdle,scheduled=len(x),eligible=int(x.eligible.sum()),observed=int(obs.sum()),
           gate_unknown=int(x.gate.eq("UNOBSERVED").sum()),armed=int((obs&(action>0)).sum()),waiting_at_gate=int((obs&(action==0)).sum()),
           closed=int(paid.sum()),unknown=int((~known).sum()),known=int(known.sum()),
           seen_fills_unpriced=int(np.sum(obs&(action>0)&(fill==1)&~known)),all_methods_known_signals=int(full.sum()),
           net_known=float(pnl[known].sum()),net_allmenu_known_signals=float(np.nansum(pnl[full])),
           net_per_start_equal_days=mean,ci_lo=lo,ci_hi=hi,
           penalty_1R_per_start=daily_ci(penalty,x.date)[0],pnl_per_closed=float(pnl[paid].mean()) if paid.any() else np.nan,
           strict=int(strict.sum()),favorable=int(fav.sum()),positive_closed=int((pnl[paid]>1e-8).sum()),
           positive_dates=int((pd.Series(pnl).groupby(x.date).sum(min_count=1)>0).sum()),tail5_scheduled=expected_shortfall(pnl),
           tail5_paid=expected_shortfall(pnl[paid]),worst_known=float(np.nanmin(pnl)),
           p95_entry_to_low_with_fee=float(np.nanquantile(risk[paid],.95)) if paid.any() else np.nan,
           max_intratrade_giveback=float(np.nanmax(dd[paid])) if paid.any() else np.nan)
    return d,pnl


def paired(x,y,act,role,cash,extra=.0):
    obs=x.gate.eq("OBSERVED").to_numpy();active=act>0
    labels={"market_hard":np.where(obs,1,-1),"market_same_exit":np.where(obs,np.where(active,1+(act-1)%2,1),-1),
            "market_same_armed_exit":np.where(obs,np.where(active,1+(act-1)%2,0),-1)}
    av=payoff(x,y,act,cash);ap=obs&active&(gather(y,"fill",act)==1)&np.isfinite(av)
    av=av-extra*ap
    rows=[]
    for name,m in labels.items():
        mv=payoff(x,y,m,cash and name=="market_same_armed_exit")
        mp=obs&(m>0)&(gather(y,"fill",m)==1)&np.isfinite(mv)
        mv=mv-extra*mp
        diff=av-mv
        mean,lo,hi=daily_ci(diff,x.date)
        rows.append(dict(role=role,extra_fee=extra,benchmark=name,common_known=int(np.isfinite(diff).sum()),
                         paired_sum=float(np.nansum(diff)),delta_per_start=mean,lo=lo,hi=hi,
                         market_known_on_paired=float(mv[np.isfinite(diff)].sum()),
                         policy_known_on_paired=float(av[np.isfinite(diff)].sum())))
    return rows


def hour_support(dates):
    """Retrospective observation masks only, completely outside the actor's feature allowlist."""
    rows=[]
    for date in dates:
        day=episodes.load_native(date)
        zero=pd.Timestamp(date,tz="UTC").value
        for hh in range(21):
            start=zero+hh*3600*NS;end=start+3600*NS
            i=day.t_ns.searchsorted(start,"right")-1;j=day.t_ns.searchsorted(end,"right")-1
            ok=(i>=0 and j>=i and end<=day.t_ns[-1] and start-day.t_ns[i]<=5*NS and end-day.t_ns[j]<=5*NS
                and day.segment[i]>=0 and day.segment[i]==day.segment[j])
            rows.append((date,hh,bool(ok)))
    return pd.DataFrame(rows,columns=["date","utc_hour","raw_hour_complete"])


def evaluate(ev,out):
    sealed=json.loads((out/"actions_seal.json").read_text());fr=json.loads((out/"frozen.json").read_text())
    for f,key in (("eval_actions.parquet","selected"),("frozen.json","frozen"),("eval_forecasts.parquet","forecasts")):
        if sha256(out/f)!=sealed[key]:raise ValueError("Modified sealed input")
    dates=json.loads((out/"projection_protocol.json").read_text())["evaluation"]
    if min(dates)<"2026-03-01" or max(dates)>="2026-05-01":raise ValueError("Unexpected evaluation")
    x=features(out,dates);raw,y=rawlabels(ev,dates,x)
    actions=pd.read_parquet(out/"eval_actions.parquet");pred=pd.read_parquet(out/"eval_forecasts.parquet")
    rows=[];effects=[];econ=[];sub=[];counts=[];quality=[];cal=[];days=[];hours=[]
    observation=hour_support(dates)
    for mode in ("touch","return"):
        pick=x.entry_mode.eq(mode).to_numpy()
        xm=x[pick].reset_index(drop=True);ym=index_subset(y,pick)
        dec=actions[actions.entry_mode.eq(mode)].reset_index(drop=True)
        if not dec[["origin_id","entry_id","gate","gate_ns"]].equals(xm[["origin_id","entry_id","gate","gate_ns"]]):
            raise ValueError("Decisions shuffled")
        clocks=pd.DataFrame(dict(date=xm.date,utc_hour=(xm.origin_ns//(3600*NS))%24,
                                  all_actions_known=np.isfinite(ym["net"][:,1:]).all(axis=1),
                                  eligible=xm.eligible,signal=xm.gate.eq("OBSERVED"))).merge(
                                      observation,on=["date","utc_hour"],how="left",validate="many_to_one")
        gr=clocks.groupby(["date","utc_hour"])
        full_scan=gr.all_actions_known.transform("all").to_numpy()&(gr.date.transform("size").to_numpy()==5)
        hours_masks={"five_resolved_slots":full_scan,"continuous_native_hour_and_five_resolved_slots":full_scan&clocks.raw_hour_complete.to_numpy()}
        choices={"fixed_"+m+"_"+e:(fixed_action(xm,j),j==0) for j,(m,e) in enumerate(ARENA)}
        for family in FAMILIES:
            for role in ("chosen","active_probe","static","default"):
                key=family+"_"+role
                choices[key]=(dec[key].to_numpy(),bool(dec[key+"_always_cash"].iloc[0]))
        for role,(a,cash) in choices.items():
            for extra in (0.,.20):
                d,v=stats(xm,ym,a,role,cash,extra);rows.append(dict(mode=mode,**d))
                effects.extend(dict(mode=mode,**r) for r in paired(xm,ym,a,role,cash,extra))
                if extra==0.:
                    for date,ii in xm.groupby("date").indices.items():
                        q=np.isfinite(v[ii])
                        days.append(dict(mode=mode,role=role,date=date,scheduled=len(ii),unknown=int((~q).sum()),
                                         submitted=int((a[ii]>0).sum()),net_known=float(v[ii][q].sum())))
                for scope,hm in hours_masks.items():
                    covered=clocks.loc[hm,["date","utc_hour"]].drop_duplicates()
                    mu,lo,hi=daily_ci(v[hm],xm.date[hm]) if hm.any() else (np.nan,np.nan,np.nan)
                    hours.append(dict(mode=mode,role=role,extra_fee=extra,scope=scope,utc_hours=len(covered),dates=covered.date.nunique(),
                                      starts=int(hm.sum()),eligible=int(xm.eligible[hm].sum()),observed=int(xm.gate[hm].eq("OBSERVED").sum()),
                                      submitted=int((a[hm]>0).sum()),net=float(np.nansum(v[hm])),per_start=mu,lo=lo,hi=hi))
            d,parts=decomposition(xm,ym,a,role,cash)
            econ.append(dict(mode=mode,**d));sub.extend(dict(mode=mode,**q) for q in parts)
            if not role.startswith("fixed_"):
                for idx,n in zip(*np.unique(a,return_counts=True)):
                    counts.append(dict(mode=mode,role=role,method=ARENA[idx][0] if idx>=0 else "no_available_gate",
                                       exit=ARENA[idx][1] if idx>=0 else "",slots=int(n)))
        obs=xm.gate.eq("OBSERVED").to_numpy();nets=ym["net"][:,1:];r=xm.risk.to_numpy()[:,None]
        known=np.isfinite(nets);filled=ym["fill"][:,1:]==1
        strict=(nets+.00000001>=.5*r)&(ym["mae"][:,1:]<=.75*r+1e-8)&(ym["giveback"][:,1:]<=r+1e-8)&filled
        fav=(nets>1e-8)&(ym["mae"][:,1:]<=1.5*r+1e-8)&(ym["giveback"][:,1:]<=2*r+1e-8)&filled
        for scope,incl in (("all_observed",obs),("all_executions_known",obs&known.all(axis=1))):
            q=nets[incl]; best=np.max(np.where(np.isfinite(q),q,0.),axis=1)
            quality.append(dict(mode=mode,scope=scope,gates=int(incl.sum()),any_profitable=int((best>0).sum()),
                                any_strict=int(strict[incl].any(axis=1).sum()),any_favorable=int(fav[incl].any(axis=1).sum()),
                                retrospective_sum_with_cash=float(np.maximum(0.,best).sum())))
        for method_id,method in enumerate(MODES):
            j=1+method_id*2
            for f in (False,True):
                forecasts=pred[(pred.entry_mode==mode)&(pred.arm==j)&(pred.flow==f)].set_index("origin_id").loc[xm.loc[obs,"origin_id"]]
                prob=forecasts.p_fill.to_numpy();true=ym["fill"][obs,j];ok=np.isfinite(true)
                prior=fr["development_fill_rates"][mode][j]
                for section,mask in [("all",ok),("p_below_0.25",ok&(prob<.25)),("p_0.25_to_0.75",ok&(prob>=.25)&(prob<.75)),("p_above_0.75",ok&(prob>=.75))]:
                    cal.append(dict(mode=mode,method=method,flow=f,group=section,known=int(mask.sum()),
                                    predicted=float(np.mean(prob[mask])) if mask.any() else np.nan,
                                    realized=float(np.mean(true[mask])) if mask.any() else np.nan,
                                    brier=float(np.mean((prob[mask]-true[mask])**2)) if mask.any() else np.nan,
                                    constant_brier=float(np.mean((prior-true[mask])**2)) if mask.any() else np.nan))
    gate_ids=set(x.loc[x.gate=="OBSERVED","entry_id"])
    raw=raw[raw.entry_id.isin(gate_ids)]
    proof=raw.groupby(["entry_mode","method","fill_proof"],dropna=False).agg(rows=("entry_id","size"),ahead_known=("ahead","count"),
           ahead_median=("ahead","median")).reset_index()
    tables=dict(accounts=pd.DataFrame(rows),paired=pd.DataFrame(effects),execution_decomposition=pd.DataFrame(econ),
                fill_sources=pd.DataFrame(sub),paid_actions=pd.DataFrame(counts),hindsight_measures=pd.DataFrame(quality),
                proof_types=proof,fill_calibration=pd.DataFrame(cal),per_date=pd.DataFrame(days),
                fully_observed_hours=pd.DataFrame(hours),native_clock_support=observation)
    release=out/"report";release.mkdir(exist_ok=True)
    for name,d in tables.items():d.to_csv(release/(name+".csv"),index=False)
    write_json(release/"receipt.json",dict(status="COMPLETE",seal=sha256(out/"actions_seal.json"),evaluation=sha256(ev/"complete.json"),
                 code=sha256(Path(__file__)),tables={name:sha256(release/(name+".csv")) for name in tables}))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("stage",choices=("project","freeze","seal","evaluate","all"))
    cli.add_argument("study",type=Path);cli.add_argument("train",type=Path);cli.add_argument("eval",type=Path);cli.add_argument("out",type=Path)
    args=cli.parse_args()
    with threadpool_limits(limits=1):
        if args.stage in ("project","all"):project(args.study,args.train,args.eval,args.out)
        if args.stage in ("freeze","all"):freeze(args.train,args.out)
        if args.stage in ("seal","all"):seal_actions(args.out)
        if args.stage in ("evaluate","all"):evaluate(args.eval,args.out)
