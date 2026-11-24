"""Seal pre-origin decisions before loading later action outcomes; preserve separate clock accounts."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from . import corridor_learning as cl, place_learning as pl
from .build import write_json
from experiments.amplitude_oracle_v1.run import sha256


def ranked(root,branch):
    protocol=json.loads((root/"protocol.json").read_text())
    rows=[]
    for fn in sorted(root.glob("trial_*.parquet")):
        trial=int(fn.stem[-3:])
        spec=cl.candidates()[trial] if branch=="corridor" else dict(zip(["rep","seed","depth","target"],pl.schedule()[trial]))
        for margin,g in pd.read_parquet(fn).groupby("margin"):
            day=g.groupby("date").net.sum()/4
            active=int(g.attempt.sum());fills=int(g.fills.sum())
            if active==0:continue
            rows.append(dict(**spec,trial=trial,margin=float(margin),score=float(day.mean()-day.sem()),
                            net_account=float(day.sum()),days=len(day),attempt=active,fills=fills,unknown=int(g.unknown.sum()),
                            fill_days=int(g.groupby("date").fills.sum().gt(0).sum()),
                            net_excluding_best_two=float(day.sort_values().iloc[:-2].sum())))
    return pd.DataFrame(rows).sort_values(["score","trial","margin"],ascending=[False,True,False])


def freeze(training,search,out,branch):
    if (out/"freeze.json").exists():raise FileExistsError("Already frozen")
    out.mkdir(parents=True,exist_ok=True)
    ranks=ranked(search,branch)
    if branch=="corridor":
        valid=ranks[ranks.rep.ne("scrambled_life")]
        diagnostic=ranks[ranks.rep.eq("scrambled_life")]
        configs={"primary":valid.iloc[0].to_dict()}
        # Matched feature families have the same opening menu and flat action.
        for rep in ["geometry","life","clock_life","multi"]:
            if valid.rep.eq(rep).any():configs[rep]=valid[valid.rep.eq(rep)].iloc[0].to_dict()
        if len(diagnostic):diagnostic.head(1).to_csv(out/"scrambled_best.csv",index=False)
        support_pool=valid
    else:
        configs={}
        for rep in pl.FORMS[:-1]:
            sub=ranks[ranks.rep.eq(rep)]
            if len(sub):configs[rep]=sub.iloc[0].to_dict()
        if "true" not in configs or "none" not in configs:raise ValueError("Missing matched control")
        configs["primary"]=configs["true"]
        support_pool=ranks[ranks.rep.eq("true")]
        budget=ranks.groupby(["rep","seed"]).trial.transform("nunique")
        same=ranks[budget.eq(4)].groupby(["rep","seed"],sort=False).head(1)
        same.to_csv(out/"matched_development_null.csv",index=False)
    # A development diagnostic added after observing low fill counts in provisional rankings.
    # It leaves the original primary ranking and cash admission untouched.
    for minimum,days in [(30,10),(100,20)]:
        seen=support_pool[(support_pool.fills>=minimum)&(support_pool.fill_days>=days)]
        if len(seen):configs[f"support_{minimum}"]=seen.iloc[0].to_dict()
    ranks.to_csv(out/"ranking.csv",index=False)
    c=cl.load(training,True)
    if max(c.dates)>="2026-03-01":raise ValueError("Development period crossed")
    average=np.nanmean(c.y[:,:,1],axis=0)
    fixed=int(np.nanargmax(average if branch=="corridor" else np.where(np.isin(np.arange(len(average)),pl.CATALOG),average,np.nan)))
    write_json(out/"freeze.json",dict(branch=branch,train=sha256(training/"complete.json"),search=sha256(search/"protocol.json"),
        source=sha256(Path(__file__)),configs=configs,rank=sha256(out/"ranking.csv"),fixed=fixed,
        support_diagnostic="Added during development following sparse provisional cohorts; no later outcomes informed the cutoffs. Report alongside unchanged primary and WAIT.",
        active_primary=bool(configs["primary"]["score"]>0),primary_asset="GC",
        comparison="known subtotal plus exact count of unknown slots, four distinct accounts",
        same_frequency="999 permutations, within each test date, UTC 3h, and phase; preserve action frequencies. Unavailable proposals stay flat. Also repeat inside exact geometry availability profiles.",
        forced_role="forced retains the candidate's development entry margin while removing the portfolio admission veto. mandatory is an additional diagnostic removing the per-slot margin on the identical fitted model."))


def fit_models(training,out,place=None):
    cfg=json.loads((out/"freeze.json").read_text())
    c=cl.load(training,True); idx=np.arange(len(c.dates))
    p=pl.place_data(place,c) if place else None
    used={}
    for role,spec in cfg["configs"].items():
        tag=str(spec["trial"])
        if tag in used:continue
        m=(cl.train(c,idx,cl.candidates()[int(tag)]) if cfg["branch"]=="corridor" else
           pl.fit(c,p,idx,spec["rep"],spec["seed"],spec["depth"],spec["target"]))
        dest=out/("model_"+tag+".cbm");m.save_model(str(dest))
        used[tag]=sha256(dest)
    write_json(out/"fitted.json",dict(freeze=sha256(out/"freeze.json"),models=used))


def seal(test,out,place=None):
    from catboost import CatBoostRegressor
    if (out/"seal.json").exists():raise FileExistsError("Already sealed")
    cfg=json.loads((out/"freeze.json").read_text());fitted=json.loads((out/"fitted.json").read_text())
    if fitted["freeze"]!=sha256(out/"freeze.json") or cfg["source"]!=sha256(Path(__file__)):
        raise ValueError("Changed frozen policy")
    c=cl.load(test,False);idx=np.arange(len(c.dates))
    if min(c.dates)<"2026-03-01" or max(c.dates)>="2026-05-01":raise ValueError("Unexpected evaluation period")
    p=pl.place_data(place,c) if place else None
    d=pd.DataFrame({"date":c.dates,"stamp":c.stamps,"phase":((c.stamps//cl.NS-900)//180)%4})
    cached={}
    for role,spec in cfg["configs"].items():
        tag=str(spec["trial"])
        if tag not in cached:
            fn=out/("model_"+tag+".cbm")
            if sha256(fn)!=fitted["models"][tag]:raise ValueError("Model checksum mismatch")
            m=CatBoostRegressor();m.load_model(str(fn))
            cached[tag]=(cl.predict(c,idx,cl.candidates()[int(tag)],m) if cfg["branch"]=="corridor" else
                         pl.predict(c,p,idx,m,spec["rep"],spec["seed"],spec["target"]))
        fun=cl.actions if cfg["branch"]=="corridor" else pl.choose
        d[role]=fun(cached[tag],spec["margin"])
    d["forced"]=d.primary
    primary_spec=cfg["configs"]["primary"]
    d["mandatory"]=fun(cached[str(primary_spec["trial"])],-np.inf)
    if not cfg["active_primary"]:d["primary"]=-1
    fix=np.full(len(idx),cfg["fixed"],dtype=int)
    d["fixed"]=np.where(cl.feasible(c,idx,fix),fix,-1);d["wait"]=-1
    # Keep the conditional admission decision separate from action selection.
    d["fixed_on_selected"]=np.where(d.primary.ge(0),d.fixed,-1)
    dest=out/"sealed_decisions.parquet";d.to_parquet(dest,index=False)
    write_json(out/"seal.json",dict(decisions=sha256(dest),fit=sha256(out/"fitted.json"),slots=len(d),
        columns_read=["time","x"]+(["place"] if place else [])))


def summarize_daily(daily):
    rng=np.random.default_rng(79323)
    result=[]
    for role,g in daily.groupby("role"):
        day=g.groupby("date").net.sum()/4
        boots=day.to_numpy()[rng.integers(0,len(day),(20000,len(day)))].sum(1)
        phases=g.groupby("phase").net.sum().to_numpy()
        row=dict(role=role,account_net=float(day.sum()),low=float(np.quantile(boots,.025)),high=float(np.quantile(boots,.975)),
                 low_phase=float(phases.min()),high_phase=float(phases.max()),downside_day=float(np.quantile(day,.05)))
        row.update({k:int(g[k].sum()) for k in ["slots","attempt","fills","unknown","strict","favorable"]})
        result.append(row)
    return pd.DataFrame(result)


def account_shuffle(c,decisions,role,condition_geometry=False):
    a=decisions[role].to_numpy()
    h=c.stamps//(3600*cl.NS)%24
    strata=pd.DataFrame(dict(d=c.dates,phase=decisions.phase,bin=h//3))
    if condition_geometry:
        available=np.isfinite(c.x[:,:,:,0]).reshape(len(c.dates),-1)
        strata["availability"]=np.packbits(available,axis=1)[:,0]
    groups=strata.groupby(list(strata)).indices
    active=[i for i in groups.values() if np.any(a[i]>=0)]
    rng=np.random.default_rng(2234);row=np.arange(len(a))
    trials=[]
    for i in range(999):
        pick=a.copy()
        for ids in active:pick[ids]=rng.permutation(a[ids])
        if condition_geometry:
            sends=pick>=0
            if not cl.feasible(c,row[sends],pick[sends]).all():raise AssertionError("Matched donor assigned an unavailable geometry")
        ys=c.y[row,np.maximum(0,pick)]
        net=np.where(pick<0,0.,ys[:,1])
        trials.append((i,float(np.nansum(net)/4),int(np.isnan(net).sum()),
                       int(((pick>=0)&np.isfinite(ys[:,7])).sum())))
    return pd.DataFrame(trials,columns=["replicate","account_net","unknown","fills"])


def score(test,out,label):
    folder=out/label
    if folder.exists():raise FileExistsError(folder)
    cfg=json.loads((out/"seal.json").read_text());seals=out/"sealed_decisions.parquet"
    if sha256(seals)!=cfg["decisions"]:raise ValueError("Actions changed")
    d=pd.read_parquet(seals);c=cl.load(test,True);idx=np.arange(len(c.dates))
    if not np.array_equal(d.stamp,c.stamps):raise ValueError("Test clock differs from sealed clock")
    folder.mkdir()
    daily=[];ledgers=[]
    for role in d.columns[3:]:
        data=cl.ledger(c,idx,d[role].to_numpy())
        ledgers.append(data.assign(role=role))
        daily.append(cl.summary(data).assign(role=role))
    daily=pd.concat(daily,ignore_index=True)
    daily.to_csv(folder/"by_day.csv",index=False)
    summary=summarize_daily(daily);summary.to_csv(folder/"summary.csv",index=False)
    pd.concat(ledgers).to_parquet(folder/"ledger.parquet",index=False)
    if label=="native":
        shuffles=account_shuffle(c,d,"forced")
        shuffles.to_csv(folder/"same_budget_shuffle.csv",index=False)
        for role in ["forced","mandatory"]:
            account_shuffle(c,d,role,True).to_csv(folder/("same_feasible_"+role+".csv"),index=False)
    write_json(folder/"receipt.json",dict(seal=sha256(out/"seal.json"),data=sha256(test/"complete.json"),
               daily=sha256(folder/"by_day.csv"),summary=sha256(folder/"summary.csv")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["freeze","fit","seal","score"])
    for key in ["corpus","search","out"]:p.add_argument(key,type=Path)
    p.add_argument("--branch",choices=["corridor","place"],default="corridor")
    p.add_argument("--label",default="native");p.add_argument("--place",type=Path)
    a=p.parse_args()
    if a.stage=="freeze":freeze(a.corpus,a.search,a.out,a.branch)
    elif a.stage=="fit":fit_models(a.corpus,a.out,a.place)
    elif a.stage=="seal":seal(a.corpus,a.out,a.place)
    else:score(a.corpus,a.out,a.label)
