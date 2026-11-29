"""Same wall and causal veto budget, but a direct loss-tail target for the actual position."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit,logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .build import sha256,write_json
from .spot_trend_fit import FAMILIES,load_year,one_veto,prepare_blocks,thresholds
from .spot_trend_review import interval
from .spot_trend_risk import ESCAPE,GAP


def target(d):
    return (d.net.to_numpy()<=-np.maximum(1.,1.5*d.risk.to_numpy())).astype(int)


def calibrate(p,y):
    x=logit(np.clip(p,1e-7,1-1e-7))
    def loss(theta):
        q=expit(theta[0]*x+theta[1]);res=q-y
        nll=-np.mean(y*np.log(q.clip(1e-9,1))+(1-y)*np.log((1-q).clip(1e-9,1)))
        val=nll+.001*((theta[0]-1)**2+theta[1]**2)
        grad=[np.mean(res*x)+.002*(theta[0]-1),res.mean()+.002*theta[1]]
        return val,grad
    fit=minimize(loss,[1.,0.],jac=True,method="L-BFGS-B",bounds=[(.25,4.),(-4.,4.)])
    if not fit.success:raise ValueError("Binary risk calibration failed")
    return fit.x


def transform(p,theta):
    return expit(theta[0]*logit(np.clip(p,1e-7,1-1e-7))+theta[1])


def fold(src,primary,out,yr,cfg,cache):
    for year in range(yr-5,yr+1):
        if year not in cache:cache[year]=load_year(src,year)
    train=pd.concat([cache[k] for k in range(yr-5,yr-1)],ignore_index=True)
    cal=cache[yr-1];test=cache[yr];tr=train[train.ok];tc=cal.ok.to_numpy();tk=test.ok.to_numpy()
    prior=pd.read_parquet(primary/str(yr)/"predictions.parquet",
            columns=["minute","block","block_pos","complete_block","soft_geometry_veto","soft_full_veto","strong_geometry_veto","strong_full_veto",
                 "strong_geometry_p1","strong_full_p1","soft_full_p1","strong_class","soft_class"])
    groups,pos,complete,_=prepare_blocks(test)
    if not np.array_equal(test.minute,prior.minute) or not np.array_equal(groups,prior.block) or not np.array_equal(complete,prior.complete_block):
        raise ValueError("Direct target cannot change the predetermined risk population or blocks")
    result=prior.copy();keep=["year","phase","day","risk","net","gross","mae","ok","strict","favorable"]
    result[keep]=test[keep].to_numpy()
    for col in ("year","phase","day"):result[col]=result[col].astype(int)
    for col in ("ok","strict","favorable"):result[col]=result[col].astype(bool)
    for col in ("net","gross","mae","risk"):result[col]=result[col].astype(float)
    rows=[];calrows=[];metadata={}
    for family in ("geometry","full"):
        cols=FAMILIES[family];key="direct_"+family
        mo=HistGradientBoostingClassifier(**cfg["model"])
        with threadpool_limits(limits=1):
            mo.fit(tr[cols].to_numpy("f4"),target(tr))
            pc=mo.predict_proba(cal[cols].to_numpy("f4"))[:,1];pt=mo.predict_proba(test[cols].to_numpy("f4"))[:,1]
            coef=calibrate(pc[tc],target(cal)[tc])
        pc=transform(pc,coef);pt=transform(pt,coef)
        cut=thresholds(cal,pc,test);v=one_veto(pt,cut,groups,pos)
        result[key+"_p"]=pt.astype("f4");result[key+"_veto"]=v
        y=target(test)[tk];p=pt[tk]
        for competitor,score in ((key,p),("strong_"+family,prior["strong_"+family+"_p1"].to_numpy()[tk])):
            # Escape probability is not intended as a calibrated trade-tail probability; only its ranking is compared here.
            rows.append(dict(year=yr,family=competitor,n=len(y),severe=int(y.sum()),auc_actual_trade_tail=roc_auc_score(y,score),
                     brier_if_direct=np.mean((score-y)**2) if competitor==key else np.nan,
                     mean_forecast_if_direct=p.mean() if competitor==key else np.nan,mean_observed=y.mean()))
        quant=np.unique(np.quantile(p,np.arange(.1,1.,.1)));bn=np.searchsorted(quant,p,side="right")
        for b in np.unique(bn):
            mask=bn==b;calrows.append(dict(year=yr,family=key,bin=int(b+1),n=int(mask.sum()),pred=p[mask].mean(),observed=y[mask].mean()))
        metadata[key]=dict(cols=cols,calibration=coef.tolist())
    fld=out/str(yr);fld.mkdir(exist_ok=True);result.to_parquet(fld/"predictions.parquet",index=False,compression="zstd")
    pd.DataFrame(rows).to_csv(fld/"scores.csv",index=False);pd.DataFrame(calrows).to_csv(fld/"reliability.csv",index=False)
    write_json(fld/"receipt.json",dict(train=list(range(yr-5,yr-1)),calibration=yr-1,test=yr,models=metadata,
                       primary_predictions_sha256=sha256(primary/str(yr)/"predictions.parquet")))
    del cache[yr-5];print("Direct economic risk",yr,flush=True)


def economics(f):
    groups=pd.factorize(pd.MultiIndex.from_frame(f[["year","block"]]))[0]
    common=f.complete_block.to_numpy()&(np.bincount(groups,weights=f.ok)[groups]==5)
    net=f.net.fillna(0).to_numpy();limit=np.maximum(1.,1.5*f.risk.to_numpy());tail=net<=-limit
    excess=np.maximum(-net-limit,0.);mae=f.mae.fillna(0).to_numpy()>=limit
    n=len(f);arms={name:1.-f[name+"_veto"].to_numpy().astype(float) for name in ("soft_full","strong_full","strong_geometry","direct_full","direct_geometry")}
    arms["uniform_in_block"]=np.full(n,.8);arms["no_veto"]=np.ones(n)
    rows=[];matched=[];annual=[];led=[]
    for ph in (0,1):
        group=f.phase.to_numpy()==ph;ok=common&group;day=f.day.to_numpy()[ok]
        for name,w in arms.items():
            retained=w[ok];num=float(retained.sum())
            q05=np.quantile(net[ok&(w>0)],.05)
            worst=net[ok&(w>0)&(net<=q05)]
            rows.append(dict(phase=ph,policy=name,common=int(ok.sum()),retained=num,net=float(np.sum(w[ok]*net[ok])),
              tail_count=float(np.sum(retained*tail[ok])),tail_per_1000=1000*np.sum(retained*tail[ok])/num,
              excess_loss=float(np.sum(retained*excess[ok])),mae_tail=float(np.sum(retained*mae[ok])),
              worst5_mean=float(worst.mean()),strict=float(np.sum(retained*f.strict[ok])),favorable=float(np.sum(retained*f.favorable[ok]))))
            if name.startswith("direct"):
                for ref in ("uniform_in_block","strong_full","strong_geometry","direct_geometry","no_veto"):
                    dv=retained-arms[ref][ok];row=dict(phase=ph,policy=name,comparator=ref)
                    for k,x in (("cash",dv*net[ok]),("tail_trades_avoided",-dv*tail[ok]),("excess_loss_avoided",-dv*excess[ok]),("mae_tail_avoided",-dv*mae[ok])):
                        row[k],row[k+"_lo"],row[k+"_hi"]=interval(x,day)
                    row["changed_choices"]=float(np.sum(abs(dv)));matched.append(row)
                for yr in range(2018,2023):
                    z=ok&(f.year.to_numpy()==yr);dref=w[z]-.8
                    annual.append(dict(year=yr,phase=ph,policy=name,n=int(z.sum()),retained=int(w[z].sum()),net=float(np.sum(w[z]*net[z])),
                        net_vs_random=float(np.sum(dref*net[z])),tail_saved_vs_random=float(np.sum(-dref*tail[z]))))
                    orig=group&(f.year.to_numpy()==yr);veto=orig&(w==0)
                    led.append(dict(year=yr,phase=ph,policy=name,near=int(orig.sum()),vetoed=int(veto.sum()),vetoed_unknown=int((veto&~f.ok).sum()),
                      accepted_unknown=int((orig&(w>0)&~f.ok).sum()),cash_change_vs_mechanical=-float(net[veto].sum())))
    return [pd.DataFrame(x) for x in (rows,matched,annual,led)]


def main():
    ap=argparse.ArgumentParser()
    for k in ("source","primary","out"):ap.add_argument(k,type=Path)
    a=ap.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    cfg=json.loads((a.source/"protocol.json").read_text())["cfg"]
    identity=dict(status="DEVELOPMENTAL_TARGET_CONTROL",target="net <= -max(1.00 USD/oz, 1.50R) for the predetermined actual order, same 0.50 cost",
      timing="Added after the first 2018 trajectory-risk diagnostic; no 2023 or later data opened. Same four learning years, fifth calibration year, annual forecast, one-veto-per-five chronology and block population. Two feature sets distinguish width/risk from full information.",
      source_sha256=sha256(a.source/"protocol.json"),code_sha256=sha256(Path(__file__)))
    if (a.out/"protocol.json").exists() and json.loads((a.out/"protocol.json").read_text())!=identity:raise ValueError("Changed direct-risk control")
    write_json(a.out/"protocol.json",identity)
    while not (a.primary/"complete.json").exists():time.sleep(12)
    cache={};years=range(2018,2023)
    for y in years:
        if not (a.out/str(y)/"receipt.json").exists():fold(a.source,a.primary,a.out,y,cfg,cache)
    f=pd.concat([pd.read_parquet(a.out/str(y)/"predictions.parquet") for y in years],ignore_index=True)
    for file,df in zip(("economics","paired_intervals","yearly","all_near_ledger"),economics(f)):df.to_csv(a.out/(file+".csv"),index=False)
    for file in ("scores","reliability"):
        pd.concat([pd.read_csv(a.out/str(y)/(file+".csv")) for y in years]).to_csv(a.out/(file+".csv"),index=False)
    write_json(a.out/"complete.json",dict(status="PRE_2023_SAME_BUDGET_DIRECT_RISK",years=list(years),primary_sha256=sha256(a.primary/"complete.json"),
              code_sha256=sha256(Path(__file__))))


if __name__=="__main__":main()
