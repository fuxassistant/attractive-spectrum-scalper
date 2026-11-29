"""Challenger: fit the existing three one-leg value targets *only* at legal opposing contacts."""
from time import perf_counter
from unittest.mock import patch
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from . import manager as m, state
from .run import FIT,CAL,CHECK,fit_day,OUT,cohorts,json_write,digest
from .audit import audit_slot


def outcomes(s,e,t,side,stop):
    k=m._exit_index(s,e,t,side,stop)
    hold=np.nan if k<0 else side*(s["opens"][k]-s["opens"][t])
    return np.array([0.,m._after_close(s,t),hold,m._leg(s,t,-side)])


def train():
    xs,ys,w=[],[],[]
    rng=np.random.default_rng(827)
    mask=np.arange(len(state.FEATURES))
    slot_count=0
    for y in FIT:
        for s in state.load_year(y):
            if not fit_day(s["episode_id"]):
                continue
            slot_count+=1
            candidates=np.flatnonzero(s["valid"][:112] & (s["touch"][:112]!=0))
            if len(candidates)>3:
                candidates=np.sort(rng.choice(candidates,3,replace=False))
            start=len(xs)
            for e in candidates:
                side=int(s["touch"][e])
                stop=m._stop(s,e,side)
                if not np.isfinite(s["opens"][e]):
                    continue
                for t in range(e+1,min(e+9,112)):
                    if (not np.isfinite(s["opens"][t]) or not s["valid"][t]
                            or side*(s["signal_close"][t]-stop)<=0):
                        break
                    if s["touch"][t]!=-side:
                        continue
                    target=outcomes(s,e,t,side,stop)[1:]/(1+m._width(s,t))
                    if np.isfinite(target).all():
                        xs.append(m._state(s,e,t,side,stop,mask))
                        ys.append(target)
            if len(xs)>start:
                w.extend([1./(len(xs)-start)]*(len(xs)-start))
    model=ExtraTreesRegressor(n_estimators=16,max_depth=9,min_samples_leaf=48,max_features=.8,random_state=827,n_jobs=3)
    model.fit(np.array(xs),np.array(ys),sample_weight=np.array(w))
    trees=[e.tree_ for e in model.estimators_]
    starts=np.r_[0,np.cumsum([v.node_count for v in trees])[:-1]]
    forest=(starts,np.concatenate([v.children_left+p for v,p in zip(trees,starts)]),
            np.concatenate([v.children_right+p for v,p in zip(trees,starts)]),
            np.concatenate([v.feature for v in trees]),np.concatenate([v.threshold for v in trees]),
            np.concatenate([v.value[:,:,0] for v in trees]))
    np.testing.assert_allclose(m._predict(forest,xs[0]),model.predict(xs[0][None])[0])
    dest=OUT/"manager_legal.joblib"
    joblib.dump(dict(mask=mask,forest=forest),dest,compress=2)
    json_write(OUT/"manager_legal_freeze.json",dict(samples=len(xs),slots=slot_count,model=digest(dest),fit=list(FIT),seed=827))
    print("frozen",len(xs),slot_count,flush=True)


def evaluate():
    from . import admission
    base=joblib.load(OUT/"manager_full.joblib")
    challenger=joblib.load(OUT/"manager_legal.joblib")
    admit=joblib.load(OUT/"admission_all.joblib")
    saved=pd.read_parquet(OUT/"slots.parquet")
    a=saved.query("role=='all_active_learned_full'").set_index("episode_id")
    h=saved.query("role=='all_active_hard_full'").set_index("episode_id")
    old_choose=m._choose
    rows,checks=[],[]
    for y in [*CAL,*CHECK]:
        slots=state.load_year(y)
        calibration=y in CAL
        if not calibration:
            slots=[s for s in slots if s["episode_id"] in a.index]
            starts=[a.at[s["episode_id"],"start"] for s in slots]
        else:
            _,starts=admission.decide(slots,admit,active=True)
        for slot,start in zip(slots,starts):
            eid=slot["episode_id"]
            common=dict(episode_id=eid,year=y,date=pd.Timestamp(eid,unit="m",tz="UTC").strftime("%Y-%m-%d"))
            results={}
            for name in ("old","legal"):
                legal_count=0
                def decide(s,t,e,side,stop,manager):
                    nonlocal legal_count
                    if t>111 or s["touch"][t]!=-side:
                        return old_choose(s,t,e,side,stop,manager)
                    legal_count+=1
                    feat=m._state(s,e,t,side,stop,base["mask"])
                    cash_scale=1+m._width(s,t)
                    first=np.r_[0.,m._predict(base["forest"],feat)]*cash_scale
                    new=np.r_[0.,m._predict(challenger["forest"],feat)]*cash_scale
                    p=first if name=="old" else new
                    choice=int(np.argmax(p))
                    realized=outcomes(s,e,t,side,stop)
                    checks.append(dict(**common,actor=name,entry=e,t=t,side=side,decision=m.NAMES[choice],
                        **{f"{arm}_{key}":v[j] for key,v in [("old",first),("legal",new),("target",realized)]
                           for j,arm in enumerate(m.NAMES)}))
                    return choice
                with patch.object(m,"_choose",decide):
                    r=m.replay(slot,start,base)
                audit_slot(slot,start,r,"learned")
                results[name]=r
                rows.append(dict(**common,start=start,policy=name,legal_contacts=legal_count,
                                 **{k:r[k] for k in ("n","net","unknown","close","reverse","hold","end")}))
            if not calibration:
                assert np.isclose(results["old"]["net"],a.at[eid,"net"],equal_nan=True)
                net=h.at[eid,"net"]
            else:
                net=m.replay(slot,start,None,"hard")["net"]
            rows[-1]["hard"]=net
            rows[-2]["hard"]=net
        print("replayed",y,flush=True)
    book=pd.DataFrame(rows)
    cases=pd.DataFrame(checks)
    book.to_parquet(OUT/"legal_slots.parquet",index=False)
    cases.to_parquet(OUT/"legal_contacts.parquet",index=False)
    groups=cohorts(book.date)
    groups["cal"]=set(book.loc[book.year.isin(CAL),"date"])
    metrics,forecasts=[],[]
    for label,dates in groups.items():
        bc=book[book.date.isin(dates)]
        baseline=bc[bc.policy=="old"].set_index("episode_id").net
        for name,g in bc.groupby("policy"):
            d=g.net-g.episode_id.map(baseline)
            metrics.append(dict(cohort=label,policy=name,slots=len(g),started=g.start.ge(0).sum(),net=g.net.sum(),hard_net=g.hard.sum(),
                missing=g.unknown.sum(),legal=g.legal_contacts.sum(),leg_slots=g.legal_contacts.gt(0).sum(),
                profitable_changes=d.gt(1e-8).sum(),losing_changes=d.lt(-1e-8).sum(),changed_delta=d.sum(),
                **{k:g[k].sum() for k in ["close","hold","reverse","end","n"]}))
        c=cases[cases.date.isin(dates)&cases.actor.eq("old")].copy()
        for arm in ["close","hold","reverse"]:
            forecasts.append(dict(cohort=label,arm=arm,n=len(c),known=c[arm+"_target"].count(),
                actual=c[arm+"_target"].mean(),original=c[arm+"_old"].mean(),challenger=c[arm+"_legal"].mean(),
                positive=c[arm+"_target"].gt(0).sum()))
    pd.DataFrame(metrics).to_csv(OUT/"legal_summary.csv",index=False)
    pd.DataFrame(forecasts).to_csv(OUT/"legal_calibration.csv",index=False)

if __name__=="__main__":
    train()
    evaluate()
