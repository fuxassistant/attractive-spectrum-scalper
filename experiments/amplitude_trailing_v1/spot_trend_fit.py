"""Calibrated annual risk forecasts, exact causal veto budgets and matched economic checks."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .build import sha256,write_json
from .spot_learn import SLOT_FEATURES,UTC_FEATURES,timing
from .spot_trend_risk import AMBIGUOUS,BASE,CANDLE,CENTER,ESCAPE,GAP,LIFE,NEITHER

CLOCK=UTC_FEATURES+SLOT_FEATURES
ALL=BASE+LIFE+CANDLE+CLOCK
FAMILIES=dict(geometry=BASE,geometry_clock=BASE+CLOCK,geometry_squeeze=BASE+LIFE[:4],
    geometry_visits=BASE+LIFE[4:],geometry_life=BASE+LIFE,full=ALL)
SEVERITIES=("soft","strong")


def load_year(src,yr):
    if yr not in range(2013,2023):raise ValueError("Wall-risk experiment ends 2022")
    folder=src/str(yr)
    while not (folder/"complete.json").exists():time.sleep(7)
    x=pd.read_parquet(folder/"states.parquet");y=pd.read_parquet(folder/"outcomes.parquet")
    if not x[["minute","action","event"]].equals(y[["minute","action","event"]]):raise ValueError("Paired gate mismatch")
    d=x[x.near_wall].merge(y.drop(columns=["event"]),on=["minute","action"],validate="1:1").reset_index(drop=True)
    c=timing(d.event.to_numpy())
    d=pd.concat([d,pd.DataFrame(c,columns=CLOCK)],axis=1)
    d["day"]=d.minute//1440;d["period"]=np.digitize(d.event%1440,[360,600,840,1020])
    d["band"]=np.digitize(d.width,[.75,1.5,3.]);d["month"]=pd.to_datetime(d.minute,unit="m",utc=True).dt.month
    return d


def raw_prob(m,x):
    p=np.full((len(x),4),1e-7);p[:,m.classes_.astype(int)]=m.predict_proba(x)
    return p/p.sum(1)[:,None]


def calibration(p,y):
    lp=np.log(np.clip(p,1e-7,1));hot=np.eye(4)[y.astype(int)]
    def objective(theta):
        factor=theta[0];b=np.r_[theta[1:],0.]
        pred=softmax(factor*lp+b,axis=1);res=(pred-hot)/len(hot)
        penalty=.001*((factor-1)**2+np.square(b).sum())
        loss=-np.mean(np.log(np.maximum(pred[np.arange(len(y)),y],1e-12)))+penalty
        grad=np.r_[(res*lp).sum()+.002*(factor-1),res.sum(0)[:3]+.002*b[:3]]
        return loss,grad
    ans=minimize(objective,[1.,0.,0.,0.],jac=True,method="L-BFGS-B",bounds=[(.25,4.)]+[(-4.,4.)]*3)
    if not ans.success:raise ValueError("Probability calibration failed: "+str(ans.message))
    return ans.x


def transform(p,theta):
    return softmax(np.log(np.clip(p,1e-7,1))*theta[0]+np.r_[theta[1:],0.],axis=1)


def thresholds(cal,score,te):
    keys=["phase","side","period","band"]
    a=cal[keys].copy();a["risk_score"]=score
    levels=a.groupby(keys).risk_score.agg(n="size",q=lambda z:z.quantile(.8))
    levels=levels[levels.n>=40][["q"]]
    fallback=a.groupby(["side","band"]).risk_score.quantile(.8).rename("coarse")
    base=te[keys].join(levels,on=keys).join(fallback,on=["side","band"])
    return base.q.fillna(base.coarse).fillna(float(np.quantile(score,.8))).to_numpy()


def prepare_blocks(d):
    k=["month","phase","side","period","band"]
    g=d.groupby(k,sort=False).cumcount().to_numpy(int)
    names=d[k].copy();names["within"]=g//5
    h=pd.util.hash_pandas_object(names,index=False).to_numpy(np.uint64)
    groups=pd.factorize(h,sort=False)[0]
    lengths=np.bincount(groups)
    return groups,g%5,lengths[groups]==5,h


def one_veto(score,cut,groups,pos):
    used=np.zeros(int(groups.max())+1,bool);choice=np.zeros(len(pos),bool)
    for i in range(len(pos)):
        b=groups[i]
        if not used[b] and (score[i]>=cut[i] or pos[i]==4):
            used[b]=True;choice[i]=True
    return choice


def safe_auc(y,p):
    return float(roc_auc_score(y,p)) if len(np.unique(y))>1 else np.nan


def daily_interval(cash,day,seed=8041):
    arr=pd.Series(cash,index=day).groupby(level=0).sum().to_numpy(float)
    if not len(arr):return [np.nan,np.nan]
    rng=np.random.default_rng(seed);boot=rng.choice(arr,(1200,len(arr)),replace=True).sum(axis=1)
    return np.quantile(boot,[.025,.975]).tolist()


def reliability(yr,sev,fam,d,proba):
    label=d[sev+"_class"].to_numpy(int);known=label<GAP;clear=label<AMBIGUOUS
    z=label[known];p=proba[known];event=z==ESCAPE
    resolved_probs=proba[:,ESCAPE]/np.maximum(1e-6,1-proba[:,AMBIGUOUS])
    supplied=label!=GAP;bins=np.digitize(p[:,ESCAPE],[.025,.05,.10,.20,.35,.50,.75])
    cal=[];ece=0.
    for b in np.unique(bins):
        use=bins==b
        observed=float(event[use].mean());pred=float(p[use,ESCAPE].mean())
        ece+=use.mean()*abs(observed-pred)
        cal.append(dict(year=yr,severity=sev,family=fam,bin=int(b),n=int(use.sum()),
            predicted_confirmed=pred,observed_confirmed=observed,
            predicted_possible=float((p[use,ESCAPE]+p[use,AMBIGUOUS]).mean()),
            observed_possible=float(((z[use]==ESCAPE)|(z[use]==AMBIGUOUS)).mean())))
    econ=d.ok.to_numpy();bad=d.net.to_numpy()< -np.maximum(1.,1.5*d.risk.to_numpy())
    esc=label==ESCAPE;post=esc&econ&(d[sev+"_upper_min"].to_numpy()>d.hold_min.to_numpy())
    row=dict(year=yr,severity=sev,family=fam,near=len(label),known=int(known.sum()),gaps=int((~known).sum()),
        escapes=int(esc.sum()),center=int((label==CENTER).sum()),neither=int((label==NEITHER).sum()),
        ambiguous=int((label==AMBIGUOUS).sum()),escape_given_known_lower=float(event.mean()),
        escape_given_known_upper=float(((z==ESCAPE)|(z==AMBIGUOUS)).mean()),
        predicted_lower=float(p[:,ESCAPE].mean()),predicted_upper=float((p[:,ESCAPE]+p[:,AMBIGUOUS]).mean()),
        brier_confirmed=float(np.mean((p[:,ESCAPE]-event)**2)),multiclass_brier=float(np.mean(np.sum((p-np.eye(4)[z])**2,axis=1))),
        logloss=float(-np.log(np.clip(p[np.arange(len(z)),z],1e-9,1)).mean()),ece=float(ece),
        auc_clear=float(safe_auc(label[clear]==ESCAPE,resolved_probs[clear])),
        auc_escape_vs_centre=float(safe_auc(label[clear&(label!=NEITHER)]==ESCAPE,resolved_probs[clear&(label!=NEITHER)])),
        auc_trade_tail=safe_auc(bad[econ],proba[econ,ESCAPE]),known_trade_escapes=int((esc&econ).sum()),escape_resolved_after_exit=int(post.sum()))
    return row,cal


def fit_year(src,store,yr,cfg,cache):
    fold=store/str(yr);fold.mkdir(exist_ok=True)
    if (fold/"complete.json").exists():return
    for y in range(yr-5,yr+1):
        if y not in cache:cache[y]=load_year(src,y)
    tr=pd.concat([cache[y] for y in range(yr-5,yr-1)],ignore_index=True)
    cal=cache[yr-1];te=cache[yr];groups,pos,full,h=prepare_blocks(te)
    keep=["minute","event","action","phase","day","side","period","band","width","atr10","u0_w","near_inward_shift","far_inward_shift",
          "ok","net","gross","risk","strict","favorable","mae","hold_min",
          *[sv+"_"+key for sv in SEVERITIES for key in ("class","lower_min","upper_min","unconfirmed_wick")]]
    preds=te[keep].copy();preds["block"]=groups;preds["block_pos"]=pos;preds["complete_block"]=full;preds["block_hash"]=h
    fits={};metrics=[];reliability_rows=[]
    for severity in SEVERITIES:
        target=severity+"_class";known=tr[target]<GAP;live=cal[target]<GAP
        for fam in cfg["models"]:
            cols=FAMILIES[fam];model=HistGradientBoostingClassifier(**cfg["model"])
            with threadpool_limits(limits=2):
                model.fit(tr.loc[known,cols].to_numpy("f4"),tr.loc[known,target].to_numpy(int))
                ca=raw_prob(model,cal[cols].to_numpy("f4"));p=raw_prob(model,te[cols].to_numpy("f4"))
                theta=calibration(ca[live],cal.loc[live,target].to_numpy(int))
                pc,pt=transform(ca,theta),transform(p,theta)
            pref=severity+"_"+fam
            lo=pt[:,ESCAPE];cut=thresholds(cal,pc[:,ESCAPE],te)
            veto=one_veto(lo,cut,groups,pos)
            if not np.all(np.bincount(groups[full],weights=veto[full],minlength=len(np.unique(groups)))[np.unique(groups[full])]==1):
                raise ValueError("Unequal decision budget")
            arr=pd.DataFrame({pref+"_p"+str(j):pt[:,j].astype("f4") for j in range(4)},index=preds.index)
            arr[pref+"_veto"]=veto;arr[pref+"_cut"]=cut.astype("f4")
            preds=pd.concat([preds,arr],axis=1);fits[pref]=dict(features=cols,calibration=theta.tolist())
            met,rr=reliability(yr,severity,fam,te,pt);metrics.append(met);reliability_rows.extend(rr)
        print("Competing risk",yr,severity,flush=True)
    preds.to_parquet(fold/"predictions.parquet",index=False,compression="zstd")
    pd.DataFrame(metrics).to_csv(fold/"metrics.csv",index=False);pd.DataFrame(reliability_rows).to_csv(fold/"reliability.csv",index=False)
    write_json(fold/"complete.json",dict(fit=list(range(yr-5,yr-1)),calibration=yr-1,test=yr,models=fits,
                        prediction_sha256=sha256(fold/"predictions.parquet")))
    del cache[yr-5]


def selection_stats(f,keep,mask):
    use=keep&mask;net=f.net.to_numpy()[use];mae=f.mae.to_numpy()[use];R=f.risk.to_numpy()[use]
    threshold=np.maximum(1.,1.5*R);deep=net< -threshold
    q=float(np.quantile(net,.05)) if len(net) else np.nan
    return dict(known=int(use.sum()),net=float(net.sum(dtype=float)),gross=float(f.gross.to_numpy()[use].sum(dtype=float)),
        deep_loss=int(deep.sum()),deep_rate=float(deep.mean()) if len(net) else np.nan,
        mae_tail=int((mae>threshold).sum()),excess_loss=float(np.maximum(-net-threshold,0.).sum(dtype=float)),
        worst5_mean=float(net[net<=q].mean()) if len(net) else np.nan,
        strict=int(f.strict.to_numpy()[use].sum()),favorable=int(f.favorable.to_numpy()[use].sum()))


def economic(f,yr,sev,cfg):
    # Each yearly block ID starts from zero, so this function is called separately per year.
    n=len(f);ok=f.ok.to_numpy();full=f.complete_block.to_numpy();groups=f.block.to_numpy();pos=f.block_pos.to_numpy()
    zero_missing=np.bincount(groups,weights=(~ok))[groups]==0
    common=full&zero_missing
    known=f.net.fillna(0).to_numpy(float);R=f.risk.to_numpy(float)
    tail=(known< -np.maximum(1.,1.5*R)).astype(float)
    excess=np.maximum(-known-np.maximum(1.,1.5*R),0.)
    plans={k:f[sev+"_"+k+"_veto"].to_numpy() for k in cfg["models"]}
    plans["no_veto"]=np.zeros(n,bool);days=f.day.to_numpy()
    rows=[];daily=[];draws=[];ledger=[]
    for p in (0,1):
        phase=f.phase.to_numpy()==p;use=common&phase
        for family,v in plans.items():
            take=~v
            rec=selection_stats(f,take,use);rec.update(year=yr,phase=p,severity=sev,family=family,eligible=int(use.sum()),
                                  veto=int((v&use).sum()),full_blocks=int(use.sum()//5))
            changed=plans["geometry"].astype(float)-v.astype(float)
            relative=(take.astype(float)-.8) if family!="no_veto" else np.zeros(n)
            xy=pd.DataFrame(dict(day=days[use],vs_random_net=relative[use]*known[use],
               vs_geometry_net=changed[use]*known[use],vs_random_deep_saved=-relative[use]*tail[use],
               vs_geometry_deep_saved=-changed[use]*tail[use],vs_random_excess_saved=-relative[use]*excess[use],
               vs_geometry_excess_saved=-changed[use]*excess[use],vs_no_veto_net=v[use]*(-known[use])))
            dg=xy.groupby("day",as_index=False).sum()
            dg["year"]=yr;dg["phase"]=p;dg["severity"]=sev;dg["family"]=family
            daily.append(dg);rows.append(rec)
            absolute=selection_stats(f,take,ok&phase)
            absolute.update(year=yr,phase=p,severity=sev,family=family,near=int(phase.sum()),veto=int((v&phase).sum()),
               economically_unknown_accepted=int((take&~ok&phase).sum()),all_in_complete_groups=int((full&phase).sum()))
            ledger.append(absolute)
        # Reference is uniform random one veto per complete comparable block, chosen independent of market outcomes.
        for seed in range(96):
            b=f.block_hash.to_numpy(np.uint64)+np.uint64(seed+13)*np.uint64(0x9e3779b1)
            b=(b^(b>>30))*np.uint64(0xbf58476d1ce4e5b9);b=(b^(b>>27))*np.uint64(0x94d049bb133111eb)
            idx=(b^(b>>31))%5
            k=pos!=idx;z=selection_stats(f,k,use);z.update(year=yr,phase=p,severity=sev,draw=seed);draws.append(z)
    return rows,daily,draws,ledger


def main():
    ap=argparse.ArgumentParser();ap.add_argument("source",type=Path);ap.add_argument("out",type=Path)
    ap.add_argument("--aggregate-only",action="store_true",help="Verify sealed yearly probabilities and rebuild only summary tables.");a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);cfg=json.loads((a.source/"protocol.json").read_text())["cfg"]
    identity=dict(source_protocol=sha256(a.source/"protocol.json"),code_sha256=sha256(Path(__file__)),
              classes=["CENTER","ESCAPE","NEITHER","AMBIGUOUS"],known_for_fit="All observed classes, including same-bar ambiguity; gaps excluded.")
    cache={};years=range(2018,2023)
    if a.aggregate_only:
        saved=json.loads((a.out/"protocol.json").read_text());archived=a.out/"learner_at_fit.py"
        if saved["source_protocol"]!=identity["source_protocol"] or saved["code_sha256"]!=sha256(archived):raise ValueError("Unverifiable model provenance")
        for yr in years:
            folder=a.out/str(yr);receipt=json.loads((folder/"complete.json").read_text())
            if receipt["test"]!=yr or sha256(folder/"predictions.parquet")!=receipt["prediction_sha256"]:raise ValueError("Unverifiable annual predictions")
    else:
        if (a.out/"protocol.json").exists() and json.loads((a.out/"protocol.json").read_text())!=identity:raise ValueError("Changed learner")
        write_json(a.out/"protocol.json",identity)
        for yr in years:fit_year(a.source,a.out,yr,cfg,cache)
    ss=[];ds=[];refs=[];led=[];briers=[]
    for yr in years:
        f=pd.read_parquet(a.out/str(yr)/"predictions.parquet")
        for sev in SEVERITIES:
            r,days,dr,al=economic(f,yr,sev,cfg);ss+=r;ds+=days;refs+=dr;led+=al
            known=f[sev+"_class"]<GAP;target=(f.loc[known,sev+"_class"]==ESCAPE).to_numpy()
            for name in cfg["models"]:
                err=(f.loc[known,sev+"_"+name+"_p1"].to_numpy()-target)**2
                b=(f.loc[known,sev+"_geometry_p1"].to_numpy()-target)**2
                delta=pd.DataFrame(dict(day=f.loc[known,"day"],error_saving=b-err,n=1)).groupby("day",as_index=False).sum()
                delta["severity"]=sev;delta["family"]=name;delta["year"]=yr;briers.append(delta)
    for name in ("metrics","reliability"):
        pd.concat([pd.read_csv(a.out/str(y)/(name+".csv")) for y in years]).to_csv(a.out/(name+".csv"),index=False)
    pd.DataFrame(ss).to_csv(a.out/"economics.csv",index=False);pd.DataFrame(led).to_csv(a.out/"all_near_ledger.csv",index=False)
    pd.DataFrame(refs).to_csv(a.out/"random_one_in_five.csv",index=False)
    by=pd.concat(ds,ignore_index=True);by.to_parquet(a.out/"paired_daily.parquet",index=False)
    br=pd.concat(briers,ignore_index=True);br.to_parquet(a.out/"paired_brier_daily.parquet",index=False)
    report=[]
    for (sev,family,p),grp in by.groupby(["severity","family","phase"]):
        row=dict(severity=sev,family=family,phase=int(p))
        for k in ("vs_random_net","vs_geometry_net","vs_random_deep_saved","vs_geometry_deep_saved",
                                     "vs_random_excess_saved","vs_geometry_excess_saved","vs_no_veto_net"):
            row[k]=float(grp[k].sum());row[k+"_lo"],row[k+"_hi"]=daily_interval(grp[k],grp.day)
        report.append(row)
    pd.DataFrame(report).to_csv(a.out/"paired_intervals.csv",index=False)
    write_json(a.out/"complete.json",dict(status="PRE_2023_TREND_RISK_COMPLETE",years=list(years),
              source_receipt_sha256=sha256(a.source/"complete.json"),code_sha256=sha256(Path(__file__))))


if __name__=="__main__":main()
