"""Learn after-cost values at a first GC wall contact and at its subsequent confirmation."""
from pathlib import Path
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import roc_auc_score

OUT = Path("research_results/contact_player_v1")
EARLY = "2026-08-03"
CAL = "2026-08-26"
TEST = ("2026-08-27","2026-08-28")
# Primary uses the known alternative of no order. Active is a separate coverage diagnostic.
MODES = ("positive","active")


def fit_head(data, cols, y, seed):
    y=np.asarray(y)
    keep=np.isfinite(y)
    if not keep.any():
        raise ValueError("no observed values for this head")
    raw=data.loc[keep,cols].to_numpy(dtype=float)
    med=pd.DataFrame(raw).replace([np.inf,-np.inf],np.nan).median().fillna(0).to_numpy()
    x=np.where(np.isfinite(raw),raw,med)
    model=ExtraTreesRegressor(n_estimators=16,max_depth=4,min_samples_leaf=8,
                               max_features=.8,random_state=seed,n_jobs=1)
    model.fit(x,y[keep])
    return dict(cols=list(cols),med=med,model=model,n=int(keep.sum()))


def predict(head,data):
    if not len(data):
        return np.empty(0)
    x=data[head["cols"]].to_numpy(float)
    return head["model"].predict(np.where(np.isfinite(x),x,head["med"]))


def fit_response(data,cols):
    reached=data.wait_state.eq("confirmed")
    f=data.loc[reached]
    if not f.wait_net.notna().any():
        return None,None
    model=fit_head(f,cols,f.wait_net,1841)
    # One fixed conditional action recipe, calibrated only on the fit prefix in each fold.
    cutoffs={"active":float(np.median(predict(model,f))),"positive":0.}
    return model,cutoffs


def value_of_wait(data, acceptance):
    # A missing gate path may conceal a fill. Once the actual confirmation is declined,
    # the alternative is a known no-order even when a hypothetical fill was censored.
    s=data.wait_state
    if not s.isin(["confirmed","expired","invalidated","gap"]).all():
        raise ValueError("unknown confirmation state")
    return np.where(s.eq("gap"),np.nan,np.where(s.eq("confirmed") & acceptance,data.wait_net,0.))


def fit_actor(fit,cal,touch_cols,react_cols):
    fit=fit.sort_values("anchor_ns").reset_index(drop=True)
    y_wait={k:np.full(len(fit),np.nan) for k in MODES}
    folds=[]
    for date in sorted(fit.date.unique())[1:]:
        before=fit[fit.date<date]
        model,floors=fit_response(before,react_cols)
        if model is None:
            continue
        block=fit[fit.date.eq(date)]
        idx=block.index
        known=block.wait_state.eq("confirmed").to_numpy()
        scores=np.full(len(block),np.nan)
        scores[known]=predict(model,block.loc[known])
        for mode in MODES:
            y_wait[mode][idx]=value_of_wait(block,scores>floors[mode])
        folds.append(dict(date=date,prior_last=str(before.date.max()),response_fit=model["n"],
                          crossed_wait_known=int(np.isfinite(y_wait["active"][idx]).sum())))
    now=fit_head(fit,touch_cols,fit.now_net,411)
    wait={k:fit_head(fit,touch_cols,y,839) for k,y in y_wait.items()}
    response,response_floor=fit_response(fit,react_cols)
    if response is None:
        raise ValueError("complete confirmed trades required")
    cal_peak=np.maximum(predict(now,cal),predict(wait["active"],cal))
    return dict(now=now,wait=wait,response=response,response_floor=response_floor,folds=folds,
                # Target at most typical upper 50% calibration states; ties may affect turnout.
                touch_floor={"positive":0.,"active":float(np.quantile(cal_peak,.5))})


def choose_touch(actor,data,mode):
    """Consumes only touch features; a later response and all money can be entirely absent."""
    now=predict(actor["now"],data)
    wait=predict(actor["wait"][mode],data)
    action=np.where(now>wait,"now","wait")
    go=np.maximum(now,wait)>actor["touch_floor"][mode]
    return np.where(go,action,"skip"),now,wait


def choose_response(actor,reached_rows,mode):
    """Consumes only features from an already observed confirmation."""
    score=predict(actor["response"],reached_rows)
    return score>actor["response_floor"][mode],score


def policy_cash(data,action,accept):
    n=len(data)
    wait=np.asarray(action)=="wait"
    now=np.asarray(action)=="now"
    confirmed=data.wait_state.eq("confirmed").to_numpy()
    send=now|(wait & confirmed & accept)
    cash=np.where(now,data.now_net,np.where(wait,value_of_wait(data,accept),0.))
    return dict(cash=cash,order=send,known=np.isfinite(cash),
                filled=(send & np.isfinite(cash)),wait_gap=(wait & data.wait_state.eq("gap").to_numpy()))


def book_rows(data,name,action,accept,**kw):
    pf=policy_cash(data,action,accept)
    context={k:data[k].to_numpy() for k in ("side","b_id","c_id","touch_offset","response_offset") if k in data}
    return pd.DataFrame(dict(date=data.date.to_numpy(),anchor_ns=data.anchor_ns.to_numpy(),policy=name,
          action=action,accept=accept,wait_state=data.wait_state.to_numpy(),**context,**pf,**kw))


def strategy_book(data,actors):
    n=len(data)
    output=[]
    for name,arm in [("WAIT","skip"),("immediate","now"),("mechanical_wait","wait")]:
        output.append(book_rows(data,name,np.full(n,arm),np.ones(n,bool)))
    for tag,actor in actors.items():
        for mode in MODES:
            action,now,wait=choose_touch(actor,data,mode)
            response=np.full(n,np.nan)
            # Score even the unused confirmed rows for paired diagnostic controls. Only the
            # chosen wait path can consume this late score in the actual account.
            confirmed=data.wait_state.eq("confirmed").to_numpy()
            accept=np.zeros(n,bool)
            accept[confirmed],response[confirmed]=choose_response(actor,data.loc[confirmed],mode)
            base=tag+"_"+mode
            output.append(book_rows(data,base,action,accept,now_score=now,wait_score=wait,response_score=response))
            if tag!="rich":
                continue
            output.append(book_rows(data,base+"_same_touch_no_veto",action,np.ones(n,bool)))
            admitted=action!="skip"
            output.append(book_rows(data,base+"_same_touch_now",np.where(admitted,"now","skip"),np.zeros(n,bool)))
            output.append(book_rows(data,base+"_same_touch_wait",np.where(admitted,"wait","skip"),np.ones(n,bool)))
            output.append(book_rows(data,base+"_wait_all_veto",np.full(n,"wait"),accept))
    return pd.concat(output,ignore_index=True)


def periods():
    return {"cal":(CAL,),"aug":TEST,"fresh":("2026-08-31","2026-09-01"),"2026-08-31":("2026-08-31",),"2026-09-01":("2026-09-01",),**{d:(d,) for d in TEST},
            "feb":tuple(f"2026-02-0{n}" for n in range(2,7))}


def summarize(book):
    rows=[]
    pair=[]
    for label,days in periods().items():
        sample=book[book.date.isin(days)]
        refs={r:g.set_index("anchor_ns") for r,g in sample.groupby("policy")}
        for policy,g in refs.items():
            rows.append(dict(period=label,policy=policy,contacts=len(g),skip=(g.action=="skip").sum(),
                 now=(g.action=="now").sum(),wait=(g.action=="wait").sum(),
                 confirmed_wait=(g.action.eq("wait")&g.wait_state.eq("confirmed")).sum(),
                 post_accept=(g.action.eq("wait")&g.wait_state.eq("confirmed")&g.accept).sum(),
                 observed_orders=g.order.sum(),priced_trades=g.filled.sum(),unknown=(~g.known).sum(),
                 net=g.cash.sum(),fee005=(g.cash+.25*g.filled).sum(),fee060=(g.cash-.30*g.filled).sum()))
            controls=["immediate","mechanical_wait","WAIT","geometry_active","rich_active_same_touch_no_veto",
                      "rich_active_same_touch_now","rich_active_same_touch_wait"]
            for ref in controls:
                b=refs[ref]
                both=g.known&b.known
                dif=(g.cash-b.cash)[both]
                pair.append(dict(period=label,policy=policy,ref=ref,common=int(both.sum()),unknown=(~both).sum(),
                                 delta=dif.sum(),up=(dif>1e-8).sum(),down=(dif< -1e-8).sum()))
    return pd.DataFrame(rows),pd.DataFrame(pair)


def response_shuffle(book,data):
    """Diagnostic conditional randomization: freeze stage 1 and completed response cash paths.

    Shuffle only among priced wait-route confirmations, holding the day and the exact
    number of accepted trades fixed. Missing delayed outcomes remain outside this test.
    """
    truth=data.set_index("anchor_ns").wait_net
    rng=np.random.default_rng(311)
    rows=[]
    for label,days in periods().items():
        for name in ("geometry_active","rich_active","rich_positive","only_response_rich_active","only_touch_rich_active"):
            g=book[book.date.isin(days)&book.policy.eq(name)&book.action.eq("wait")
                   &book.wait_state.eq("confirmed")].copy()
            g["if_enter"]=g.anchor_ns.map(truth)
            priced=g[g.if_enter.notna()]
            draws=np.zeros(2000)
            actual=0.
            mixed=0
            for _,day in priced.groupby("date"):
                y=day.if_enter.to_numpy()
                n=int(day.accept.sum())
                actual+=y[day.accept].sum()
                if n==len(y):
                    draws+=y.sum()
                elif n:
                    mixed+=1
                    # Independent uniformly drawn subsets without replacement per date.
                    order=np.argsort(rng.random((len(draws),len(y))),axis=1)[:,:n]
                    draws+=y[order].sum(axis=1)
            rows.append(dict(period=label,policy=name,known=len(priced),censored=len(g)-len(priced),
                 accepted=int(priced.accept.sum()),mixed_days=mixed,actual=actual,random_mean=draws.mean(),
                 delta=actual-draws.mean(),random_q025=np.quantile(draws,.025),random_q975=np.quantile(draws,.975)))
    return pd.DataFrame(rows)

def select_cal(book):
    candidates=["WAIT","geometry_positive","rich_positive","geometry_active","rich_active"]
    c=book[book.date.eq(CAL)&book.policy.isin(candidates)]
    pnl=c.pivot(index="anchor_ns",columns="policy",values="cash").dropna()
    n=c[c.anchor_ns.isin(pnl.index)].groupby("policy").filled.sum()
    selected=max(candidates,key=lambda p:pnl[p].sum() if p=="WAIT" or n[p]>=5 else -np.inf)
    return selected,dict(common_cal=len(pnl),candidate_net=pnl.sum().to_dict(),candidate_priced=n.to_dict())


def run(path=OUT,early=EARLY,dest=None):
    from .tape import TOUCH_GROUPS,RESPONSE_GROUPS
    path=Path(path)
    dest=Path(dest or path)
    dest.mkdir(parents=True,exist_ok=True)
    data=pd.read_parquet(path/"opportunities.parquet").sort_values("anchor_ns").reset_index(drop=True)
    if data.anchor_ns.duplicated().any():
        raise ValueError("duplicate account slot")
    fit=data[(data.date>=early)&(data.date<CAL)]
    fit_dates=tuple(sorted(fit.date.unique()))
    cal=data[data.date.eq(CAL)]
    actors={}
    for tag,touch,react in [("geometry","geometry","geometry"),("rich","rich","rich"),
                            ("only_response_rich","geometry","rich"),("only_touch_rich","rich","geometry")]:
        actors[tag]=fit_actor(fit,cal,TOUCH_GROUPS[touch],RESPONSE_GROUPS[react])
    calbook=strategy_book(cal,actors)
    winner,receipt=select_cal(calbook)
    model_file=dest/"actors.joblib"
    joblib.dump(dict(actors=actors,winner=winner),model_file,compress=2)
    training=dict(**receipt,selected=winner,fit_dates=fit_dates,cal_date=CAL,
       model_sha=hashlib.sha256(model_file.read_bytes()).hexdigest(),support={tag:dict(
        fit_now=a["now"]["n"],fit_wait=a["wait"]["active"]["n"],fit_response=a["response"]["n"],folds=a["folds"],
        touch_floor=a["touch_floor"],response_floor=a["response_floor"]) for tag,a in actors.items()})
    (dest/"learner.json").write_text(json.dumps(training,indent=2),encoding="utf-8")
    persisted=joblib.load(model_file)
    data=data[(data.date>=CAL)|(data.date<EARLY)]
    book=strategy_book(data,persisted["actors"])
    book=pd.concat([book,book[book.policy.eq(winner)].assign(policy="selected")],ignore_index=True)
    book.to_parquet(dest/"policy_book.parquet",index=False)
    summary,paired=summarize(book)
    schedule=pd.read_parquet(path/"schedule.parquet")
    for period,days in periods().items():
        calendar=schedule[schedule.date.isin(days)]
        is_period=summary.period.eq(period)
        summary.loc[is_period,"calendar_slots"]=len(calendar)
        summary.loc[is_period,"eligible_slots"]=int(calendar.eligible.sum())
        summary.loc[is_period,"source_days"]=calendar.date.nunique()
    summary.to_csv(dest/"policy_summary.csv",index=False)
    paired.to_csv(dest/"policy_pairs.csv",index=False)
    response_shuffle(book,data).to_csv(dest/"response_shuffle.csv",index=False)
    head=[]
    for period,days in periods().items():
        d=data[data.date.isin(days)]
        for name,actor in actors.items():
            for gate in ["now","response"]:
                part=d if gate=="now" else d[d.wait_state.eq("confirmed")]
                y=part["now_net" if gate=="now" else "wait_net"]
                known=y.notna()
                p=predict(actor[gate],part)[known]
                y=y[known].to_numpy()
                head.append(dict(period=period,model=name,gate=gate,n=len(y),mean_actual=np.mean(y) if len(y) else np.nan,
                    mean_score=p.mean() if len(p) else np.nan,positive=(y>0).sum(),
                    auc=roc_auc_score(y>0,p) if len(np.unique(y>0))==2 else np.nan))
    pd.DataFrame(head).to_csv(dest/"head_diagnostics.csv",index=False)
    advantage=[]
    for period,days in periods().items():
        targets=data[data.date.isin(days)].set_index("anchor_ns")
        for name in ("geometry_active","rich_active","only_response_rich_active","only_touch_rich_active"):
            decisions=book[book.date.isin(days)&book.policy.eq(name)].set_index("anchor_ns")
            t=targets.reindex(decisions.index)
            realized=t.now_net.to_numpy()-value_of_wait(t,decisions.accept.to_numpy())
            forecast=(decisions.now_score-decisions.wait_score).to_numpy()
            ok=np.isfinite(realized)&np.isfinite(forecast)
            tied=np.abs(realized)<1.e-8
            non_tied=ok & ~tied
            truth=realized[non_tied]>0
            # Ranking a current immediate fill against the complete actual two-stage
            # alternative is a separate diagnostic from predicting positive cash on one arm.
            advantage.append(dict(period=period,policy=name,paired_known=ok.sum(),ties=(ok&tied).sum(),
                 now_better=truth.sum(),wait_better=(~truth).sum(),mean_forecast=forecast[ok].mean() if ok.any() else np.nan,
                 mean_realized=realized[ok].mean() if ok.any() else np.nan,
                 auc=roc_auc_score(truth,forecast[non_tied]) if np.unique(truth).size>1 else np.nan))
    pd.DataFrame(advantage).to_csv(dest/"action_advantage.csv",index=False)
    print("fit",len(fit),"cal",len(cal),"winner",winner,"sha",training["model_sha"][:12],flush=True)

if __name__=="__main__":
    run()





