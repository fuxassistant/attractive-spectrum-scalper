"""Chronological action-value regressions. Only explicit observable columns enter X."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from .inputs import NS, OUT, offers


KEY=["id","relative"]
BASE=["relative","side","scale","family3","hour","spread","trend180","trend60","range60"]
MAP=["vw5","vw30","vwap_day","day_range","day_pos","prev_edge","prev_vwap","prev_range","prev_coverage",
     "poi_ahead","poi_behind","prev_ahead","prev_behind","poi_near","rate5","burst","wide","wiggle_eff",
     "local_qty","dwell","book_imb","print_rate","re100_side","re100_age","re500_side","re500_age",
     "past_n","past_cash","past_hit"]
LIVE=["elapsed","mark","low","high"]
ACTIONS={1:["floor","trail"],-1:["trail","close","flip"]}
WARM="2026-07-01"
TEST="2026-08-01"


def read_frames(name,out=OUT):
    files=sorted((out/"days").glob("*_"+name+".parquet"))
    return pd.concat([pd.read_parquet(p) for p in files],ignore_index=True)


def memory(x,y):
    m=x.merge(y[KEY+["small_cash","small_end","small_reason"]],on=KEY,validate="one_to_one")
    m["regime"]=np.sign(np.trunc(m.trend60.fillna(0).clip(-1,1)))
    result=np.zeros((len(m),3))
    result[:,1:]=np.nan
    for _,g in m.groupby(["symbol","relative","scale","regime"]):
        old=g[g.small_cash.notna()].sort_values(["small_end","id"])
        ts=old.small_end.to_numpy()
        cutoff=g.signal_ns.to_numpy()
        # Strictly before the new proposal, even for two signals on a tied publication.
        stop=ts.searchsorted(cutoff,"left")
        start=np.maximum(ts.searchsorted(cutoff-48*3600*NS,"left"),stop-64)
        n=stop-start
        result[g.index,0]=n
        for k,values in enumerate([old.small_cash,old.small_reason.eq(1)],1):
            prefix=np.r_[0.,values.cumsum()]
            result[g.index,k]=np.divide(prefix[stop]-prefix[start],n,out=np.full(len(n),np.nan),where=n>=5)
        used=stop>start
        assert (ts[stop[used]-1]<cutoff[used]).all()
    for j,name in enumerate(["past_n","past_cash","past_hit"]):
        x[name]=result[:,j]
    return x


def frame_data(out=OUT,expected=None):
    x,y,s=(read_frames(v,out) for v in ("entries","paths","states"))
    assert len(x)==2*(len(offers()) if expected is None else expected) and not x.duplicated(KEY).any()
    x=memory(x,y)
    s=s.merge(x[KEY+["past_n","past_cash","past_hit"]],on=KEY,validate="one_to_one")
    x=x.merge(y,on=KEY,validate="one_to_one")
    s=s.merge(y.drop(columns="stage"),on=KEY,validate="one_to_one")
    assert (s.clock==s.state_ns).all() and (s.clock>=s.entry_ns).all()
    return x,s


def fit_model(x,target,classifier=False,small=False):
    cls=HistGradientBoostingClassifier if classifier else HistGradientBoostingRegressor
    reg=cls(max_iter=50,max_leaf_nodes=7,min_samples_leaf=40 if small else 80,
            l2_regularization=5,early_stopping=False,random_state=147)
    seen=x.columns[x.notna().any()].tolist()
    if len(seen)<len(x.columns):
        reg=make_pipeline(ColumnTransformer([("observed","passthrough",seen)]),reg)
    return reg.fit(x,target)


def fit_heads(s,cols,before):
    result={}
    for phase,names in ACTIONS.items():
        d=s[s.day.lt(before)&s.stage.eq(phase)]
        for name in names:
            known=d.small_cash.notna()&d[name+"_cash"].notna()
            target=d.loc[known,name+"_cash"]-d.loc[known,"small_cash"]
            assert d.loc[known,["small_end",name+"_end"]].to_numpy().max()<pd.Timestamp(before,tz="UTC").value
            result[phase,name]=fit_model(d.loc[known,cols+LIVE],target)
    return result


def manage(x,s,cols,heads):
    choices=pd.Series("small",index=pd.MultiIndex.from_frame(x[KEY]),dtype=object)
    gain=pd.Series(0.,index=choices.index)
    for phase,names in ACTIONS.items():
        sub=s[s.stage.eq(phase)]
        if not len(sub):
            continue
        pred=np.column_stack([np.zeros(len(sub))]+[heads[phase,k].predict(sub[cols+LIVE]) for k in names])
        k=np.argmax(pred,axis=1)
        ids=pd.MultiIndex.from_frame(sub[KEY])
        choices.loc[ids]=np.array(["small",*names])[k]
        gain.loc[ids]=pred[np.arange(len(sub)),k]
    return choices.to_numpy(),gain.to_numpy()


def selected_values(frame,choice,field):
    out=np.full(len(frame),np.nan)
    for name in np.unique(choice):
        keep=choice==name
        out[keep]=frame.loc[keep,name+"_"+field]
    return out


def winner_rows(frame,forecast):
    pair=pd.DataFrame({"id":frame.id,"relative":frame.relative,"pred":forecast})
    matrix=pair.pivot(index="id",columns="relative",values="pred")
    sign=np.where(matrix[1]>=matrix[-1],1,-1)
    ranks=matrix.max(axis=1).rename("best")
    select=pd.DataFrame({"id":matrix.index,"pick":sign,"best":ranks.to_numpy()})
    return select


def entry_calibration(x,forecast,actual):
    cal=x.day.between(WARM,"2026-07-31") & x.signal_ok
    f=x.loc[cal,KEY].assign(actual=actual[cal])
    best=winner_rows(x[cal],forecast[cal])
    paired=best.merge(f,left_on=["id","pick"],right_on=KEY,validate="one_to_one").dropna(subset="actual")
    # Correct winner's mean July residual; never calibrate with a late payout.
    return float((paired.actual-paired.best).mean()),float(np.quantile(best.best,2/3))


def main(dest=OUT,expected=None,extra_depth=True):
    x,s=frame_data(dest,expected)
    all_models={}
    out=x[KEY+["day","signal_ns","signal_ok","scale","family3","priority","hour","side","stage"]].copy()
    calibration={}
    for tier,cols in [("geometry",BASE),("full",BASE+MAP)]:
        heads=fit_heads(s,cols,WARM)
        act,gain=manage(x,s,cols,heads)
        out[tier+"_act"]=act
        out[tier+"_gain"]=gain
        all_models[tier+"_manager"]=heads
        # Money of the earlier manager on the next month. No per-example oracle.
        oof=np.full(len(x),np.nan)
        for start,end in [("2026-05-01","2026-06-01"),("2026-06-01",WARM)]:
            test=x.day.ge(start)&x.day.lt(end)
            sub=s[s.day.ge(start)&s.day.lt(end)]
            choices,_=manage(x[test],sub,cols,fit_heads(s,cols,start))
            oof[test]=selected_values(x[test],choices,"cash")
        for tag,target,cal_y in [("joint",oof,selected_values(x,act,"cash")),
                                 ("fixed",x.small_cash.to_numpy(),x.small_cash.to_numpy())]:
            valid=x.day.lt(WARM)&x.signal_ok & np.isfinite(target)
            reg=fit_model(x.loc[valid,cols],target[valid])
            forecast=reg.predict(x[cols])
            bias,quantile=entry_calibration(x,forecast,cal_y)
            prefix=tier+"_"+tag
            out[prefix+"_ev"]=forecast+bias
            calibration[prefix]=dict(offset=bias,rank_cutoff=quantile+bias,
                                      n_train=int(valid.sum()))
            all_models[prefix]=reg
    # Side-free reachability is explicitly defined on the two independently executed arms.
    yf=x.pivot(index="id",columns="relative",values="small_reason")
    known=(yf.ne(0).all(axis=1)|yf.eq(1).any(axis=1))
    either=yf.eq(1).any(axis=1)
    base=x[x.relative.eq(1)].copy()
    base["reach"]=base.id.map(either)
    train=base.day.lt(WARM)&base.id.map(known)&base.signal_ok
    clf=fit_model(base.loc[train,BASE+MAP],base.reach[train],classifier=True)
    pred=pd.Series(clf.predict_proba(base[BASE+MAP])[:,1],index=base.id)
    out["p_either"]=out.id.map(pred)
    out["either"]=out.id.map(either.where(known))
    cal=base.day.between(WARM,"2026-07-31")&base.signal_ok
    calibration["reach_cutoff"]=float(np.quantile(base.loc[cal,"id"].map(pred),2/3))
    all_models["both_reach"]=clf
    if not extra_depth:
        out.to_parquet(dest/"decisions.parquet",index=False)
        joblib.dump(all_models,dest/"models.joblib",compress=3)
        (dest/"calibration.json").write_text(json.dumps(calibration,indent=2))
        return
    # Incremental 2-lot alternative. Score against the same small-take HOLD as all other actions.
    early=s.day.between("2026-09-02","2026-09-08")
    neg=s.stage.eq(-1)
    valid=early&neg&s.add_cash.notna()&s.small_cash.notna()
    add=fit_model(s.loc[valid,BASE+MAP+LIVE],(s.add_cash-s.small_cash)[valid],small=True)
    both=s[neg & s.day.gt("2026-09-01")]
    p=add.predict(both[BASE+MAP+LIVE])
    z=both[KEY+["day","add_cash","small_cash"]].copy().assign(add_gain=p)
    z=z.merge(out[KEY+["full_gain","full_act"]],on=KEY,validate="one_to_one")
    z["chosen_cash"]=selected_values(both,z.full_act.to_numpy(),"cash")
    check=z.day.between("2026-09-09","2026-09-11")&z.add_cash.notna()&z.chosen_cash.notna()
    wins=check & (z.add_gain>z.full_gain)
    ref=wins if wins.sum()>=30 else check
    bias=float(((z.add_cash-z.chosen_cash)-(z.add_gain-z.full_gain))[ref].mean())
    z["prefer_add"]=z.add_gain+bias>z.full_gain
    out=out.merge(z[KEY+["prefer_add"]],on=KEY,how="left",validate="one_to_one")
    out["augmented_act"]=np.where(out.prefer_add.eq(True),"add",out.full_act)
    all_models["add"]=add
    calibration["add"]=dict(n_train=int(valid.sum()),paired_cal=int(ref.sum()),relative_offset=bias)
    out.to_parquet(dest/"decisions.parquet",index=False)
    joblib.dump(all_models,dest/"models.joblib",compress=3)
    (dest/"calibration.json").write_text(json.dumps(calibration,indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
