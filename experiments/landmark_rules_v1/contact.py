"""Make the second decision at actual contact; the entry/target stays tied to the original B,C."""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from . import context,engine
from .reaction import starts
from .engine import OUT

ARMS=["center","far","protect"]
INDEX={k:j for j,k in enumerate(context.FEATURES)}
FAMILIES={"geometry":context.GROUPS["geometry"],"detailed":context.FEATURES}


def collect(directory):
    records=[]
    paths=sorted(directory.iterdir())
    for path in paths:
        if not path.is_dir() or not (path/"fast.parquet").exists(): continue
        day=context.load_day(path.resolve())
        times=day["t_ns"]
        origin=pd.Timestamp(path.name,tz="UTC").value
        for t in range(origin,origin+86400*engine.SECOND,540*engine.SECOND):
            i=times.searchsorted(t)
            if i>=len(times) or times[i]!=t or not day["inside"][i]: continue
            end=times.searchsorted(t+540*engine.SECOND)
            where=((times[i:end]-t)//engine.SECOND).astype(int)
            good=np.zeros(540,bool)
            good[where]=day["quote_valid"][i:end]&(day["epoch"][i:end]==day["epoch"][i])
            quote=[]
            for field in ["bid","ask","mid"]:
                arr=np.full(540,np.nan)
                arr[where]=day[field][i:end]
                quote.append(arr)
            lo,hi=day["B"][i],day["C"][i]
            entry=starts(quote[2],good,lo,hi).get("first_wall")
            if entry is None: continue
            j,side=entry
            ix=times.searchsorted(t+j*engine.SECOND)
            if not day["valid"][ix]: continue
            room=side*((lo+hi)/2-(quote[1][j] if side==1 else quote[0][j]))
            expense=engine.FEE+.5*(quote[1][j]-quote[0][j])
            meta=dict(anchor_ns=t+engine.SECOND,date=path.name,side=side,delay=j,width=hi-lo,
                      room=room,expense=expense,b_id=day["b_id"][i],c_id=day["c_id"][i],
                      near_stop=side*((quote[0][j] if side==1 else quote[1][j])-
                      (lo-.12*(hi-lo) if side==1 else hi+.12*(hi-lo))))
            meta.update(dict(zip(context.FEATURES,day["x"][ix])))
            for arm,frac,limit,lock in [("center",.5,120,False),("far",.78,240,False),("protect",.78,240,True)]:
                legs,u=engine.simulate(*quote,good,lo,hi,.22,False,frac,.12,limit,False,lock,j,side)
                meta[arm]=np.nan if u else sum(leg[8] for leg in legs)
            records.append(meta)
    return pd.DataFrame(records)


def run():
    aug=collect(context.ROOT)
    feb=collect(OUT/"feb_days")
    d=pd.concat([aug,feb],ignore_index=True)
    y=d[ARMS].to_numpy()
    complete=np.isfinite(y).all(axis=1)
    fit=d.date.between("2026-08-20","2026-08-25")&complete
    cal=d.date.eq("2026-08-26")
    fixed=int(y[fit].mean(0).argmax())
    outcomes={}
    shapes={}
    for name,cols in FAMILIES.items():
        features=["side","delay","width","room","expense","near_stop","b_id","c_id",*cols]
        model=ExtraTreesRegressor(n_estimators=16,min_samples_leaf=15,max_depth=4,random_state=428).fit(d.loc[fit,features],y[fit])
        joblib.dump(dict(model=model,features=features),OUT/f"contact_{name}.joblib")
        score=model.predict(d[features])
        best=score.max(axis=1)
        arm=score.argmax(axis=1)
        for key,allow in [("all",np.ones(len(d),bool)),("positive",best>0),("upper_quartile",best>=np.quantile(best[cal],.75))]:
            outcomes[name+"_"+key]=(arm,allow)
    same=np.full(len(d),fixed)
    outcomes["fixed"]=(same,np.ones(len(d),bool))
    outcomes["room_exceeds_cost"]=(same,(d.room>d.expense)&(d.near_stop>0))
    results=[]
    for s,(arm,allow) in outcomes.items():
        cash=np.where(allow,y[np.arange(len(d)),arm],0)
        d[s+"_action"]=np.where(allow,np.asarray(ARMS)[arm],"WAIT")
        d[s+"_cash"]=cash
        for period,test in [("aug",d.date>="2026-08-27"),("feb",d.date<"2026-03")]:
            known=test & allow & complete
            paired=(y[np.arange(len(d)),arm]-y[:,fixed])[known]
            results.append(dict(period=period,policy=s,contacts=test.sum(),chosen=(test&allow).sum(),
                       missing=(test&~np.isfinite(cash)).sum(),known_net=np.nansum(cash[test]),common_filled=known.sum(),
                       delta_vs_same_admissions_fixed=paired.sum(),changed_rule=(arm[known]!=fixed).sum(),
                       fixed=ARMS[fixed],n_fit=fit.sum()))
    d.to_parquet(OUT/"contact_values.parquet",index=False)
    pd.DataFrame(results).to_csv(OUT/"contact_decisions.csv",index=False)

if __name__=="__main__": run()
