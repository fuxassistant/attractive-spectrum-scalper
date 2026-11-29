"""Recognize existence of viable XAUUSD tactics and test admission of a fixed action book."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .build import HERE,sha256,write_json
from .spot_learn import COLUMNS,GEOM_FEATURES,config,executed,make_x,phase,read_year,sample_slots,summary

TARGET=["any_favorable","fraction_favorable","any_strict","any_joint_favorable"]


def measures(x,y,fee):
    geom=x.reshape(len(x),6,-1)
    risk=np.maximum(.20,.25*geom[:,:,0])[:,:,None];ok=np.isfinite(geom).all(2)
    status=y[:,:,:,0];filled=status==1
    net=y[:,:,:,1]-fee;mae=y[:,:,:,2];give=y[:,:,:,3]
    good=filled&(net>1e-7)&(mae<=1.5*risk)&(give<=2*risk)
    strict=filled&(net>=.5*risk)&(mae<=.75*risk)&(give<=risk)
    sl=y[:,:,:,8]-fee;sm=y[:,:,:,11];robust=good&(sl>1e-7)&(sm<=1.5*risk)
    common=ok&((status==1)|(status==0)).all(2)&np.isfinite(y[:,:,:,8]).all(2)&np.isfinite(y[:,:,:,9]).all(2)
    return np.stack([good.any(2),good.mean(2),strict.any(2),robust.any(2)],axis=-1).astype("f4"),common


def get_data(src,cache,year,div,fee):
    path=cache/f"{year}.npz"
    if path.exists():return
    m,x,y,_=read_year(src,year,"fit");sel=sample_slots(m,div);m,x,y=m[sel],x[sel],y[sel]
    target,ok=measures(x,y,fee);X,_,_=make_x(m,x);i,g=np.where(ok)
    np.savez_compressed(path,X=X[ok],Y=target[ok],geometry=g,weight=(1/ok.sum(1)[i]).astype("f4"),
                width=x.reshape(len(m),6,-1)[i,g,0],minute=m[i])


def combine(cache,year):
    by={k:[] for k in ("X","Y","geometry","weight","width")}
    for yy in range(year-5,year):
        with np.load(cache/f"{yy}.npz",allow_pickle=False) as z:
            for k in by:by[k].append(z[k])
    return {k:np.concatenate(v) for k,v in by.items()}


def feature_groups(cfg):
    risk=cfg["risk_features"]
    return {"risk_width":[COLUMNS.index(n) for n in risk],
            "risk_clock":[COLUMNS.index(n) for n in risk+COLUMNS[len(GEOM_FEATURES):]],
            "full":list(range(len(COLUMNS)))}


def models_and_thresholds(data,cfg):
    fits={};p={}
    for name,cols in feature_groups(cfg).items():
        model=ExtraTreesRegressor(**cfg["tree"])
        with threadpool_limits(limits=1):
            model.fit(data["X"][:,cols],data["Y"],sample_weight=data["weight"])
            p[name]=model.predict(data["X"][:,cols])[:,0]
        fits[name]=(model,cols)
    p["residual"]=p["full"]-p["risk_clock"]
    bands={};cuts={name:{} for name in p};g=data["geometry"];width=data["width"]
    for gi in range(6):
        keep=g==gi;bands[gi]=np.quantile(width[keep],[.25,.50,.75]).tolist()
        bi=np.searchsorted(bands[gi],width,side="right")
        for b in range(4):
            ok=keep&(bi==b)
            for name,v in p.items():cuts[name][(gi,b)]=float(np.quantile(v[ok],.8))
    return fits,bands,cuts


def predict(fits,m,x):
    out={k:np.zeros((len(m),6,len(TARGET)),np.float32) for k in fits}
    for pos in range(0,len(m),2048):
        block=m[pos:pos+2048];D,_,_=make_x(block,x[pos:pos+len(block)]);v=D.reshape(-1,len(COLUMNS))
        for k,(model,cols) in fits.items():
            with threadpool_limits(limits=1):pred=model.predict(v[:,cols])
            out[k][pos:pos+len(block)]=pred.reshape(len(block),6,len(TARGET))
    return out


def prediction_scores(year,targ,ok,pred):
    slot,geo=np.where(ok);w=1/ok.sum(1)[slot];rows=[];cal=[]
    for name,P in pred.items():
        for j,label in enumerate(TARGET):
            t=targ[ok][:,j];p=P[ok][:,j]
            mse=np.average((p-t)**2,weights=w)
            auc=float(roc_auc_score(t,p,sample_weight=w)) if label!="fraction_favorable" and t.min()<t.max() else np.nan
            rows.append(dict(year=year,model=name,target=label,geometries=len(t),origins=len(np.unique(slot)),
                      mse=mse,auc=auc,observed=np.average(t,weights=w),predicted=np.average(p,weights=w)))
            # Bins describe held-out ordering without making policy cutoffs from future scores.
            sep=np.unique(np.quantile(p,np.arange(.1,.99,.1)));bucket=np.searchsorted(sep,p,side="right")
            for bb in np.unique(bucket):
                use=bucket==bb;cal.append(dict(year=year,model=name,target=label,bin=int(bb),
                    n=int(use.sum()),predicted=np.average(p[use],weights=w[use]),observed=np.average(t[use],weights=w[use])))
    return rows,cal


def gated_books(year,minute,x,y,pred,bands,cuts,plans,fee):
    width=x.reshape(len(x),6,-1)[:,:,0]
    full={k:p[:,:,0] for k,p in pred.items()};full["residual"]=full["full"]-full["risk_clock"]
    slots=np.arange(len(minute));ph=phase(minute);day=minute//1440
    rows=[];daily=[];nulls=[]
    for organizer,a in plans.items():
        g=np.maximum(a,0)//18;placed=a>=0
        # Each candidate is the same action at the same origin as the reference book.
        band=np.zeros(len(g),int)
        for gi in range(6):
            use=g==gi;band[use]=np.searchsorted(bands[gi],width[slots[use],gi],side="right")
        z=executed(y,x,a,fee);known=~z["unknown"]
        df=pd.DataFrame(dict(day=day,phase=ph,window=minute%1440//180,geometry=g,band=band,placed=placed))
        groups=[v for v in df.groupby(["day","phase","window","geometry","band","placed"]).indices.values() if placed[v[0]] and len(v)>1]
        for k,v in full.items():
            threshold=np.array([cuts[k][(int(gg),int(bb))] for gg,bb in zip(g,band)])
            admit=placed&(v[slots,g]>threshold)
            for phase_idx in (0,1):
                subset=ph==phase_idx;pair=subset&known;keep=pair&admit
                rows.append(dict(year=year,phase=phase_idx,organizer=organizer,gate=k,origins=int(subset.sum()),
                     proposals=int((placed&subset).sum()),admitted=int((admit&subset).sum()),base_missing=int((~known&subset).sum()),
                     admitted_missing=int((~known&admit&subset).sum()),baseline_fills=int(z["fill"][pair].sum()),
                     admitted_fills=int(z["fill"][keep].sum()),base_cash=float(z["cash"][pair].sum()),
                     admitted_cash=float(z["cash"][keep].sum()),base_favorable=int(z["favorable"][pair].sum()),
                     admitted_favorable=int(z["favorable"][keep].sum()),admitted_strict=int(z["strict"][keep].sum())))
                px=pd.DataFrame(dict(day=day[subset],base=np.where(known,z["cash"],0.)[subset],
                       cash=np.where(known&admit,z["cash"],0.)[subset])).groupby("day").sum().reset_index()
                px["phase"]=phase_idx;px["year"]=year;px["organizer"]=organizer;px["gate"]=k;daily.append(px)
            rng=np.random.default_rng(219+year)
            useful=[v for v in groups if admit[v].any() and not admit[v].all()]
            for replicate in range(64):
                ctl=admit.copy()
                for ix in useful:ctl[ix]=rng.permutation(admit[ix])
                for phase_idx in (0,1):
                    subset=(ph==phase_idx)&known
                    nulls.append(dict(year=year,phase=phase_idx,organizer=organizer,gate=k,draw=replicate,
                        actual=float(z["cash"][subset&admit].sum()),control=float(z["cash"][subset&ctl].sum()),
                        actual_fills=int(z["fill"][subset&admit].sum()),control_fills=int(z["fill"][subset&ctl].sum()),
                        different_slots=int(((ctl!=admit)&subset).sum())))
    return rows,pd.concat(daily,ignore_index=True),nulls


def main():
    p=argparse.ArgumentParser();p.add_argument("tapes",type=Path);p.add_argument("policy",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();cfg=json.loads((HERE/"spot_opportunity_protocol.json").read_text());base=config()
    a.out.mkdir(parents=True,exist_ok=True);cache=a.out/"cache";cache.mkdir(exist_ok=True);fee=base["primary_fee"]
    iden=dict(protocol=cfg,source_protocol_sha256=sha256(a.tapes/"protocol.json"),code_sha256=sha256(Path(__file__)))
    if (a.out/"protocol.json").exists() and json.loads((a.out/"protocol.json").read_text())!=iden:raise ValueError("Changed teacher")
    write_json(a.out/"protocol.json",iden)
    for yy in range(2013,2023):get_data(a.tapes,cache,yy,base["fit_divisor"],fee)
    for yy in base["validation_years"]:
        out=a.out/str(yy);out.mkdir(exist_ok=True)
        if (out/"complete.json").exists():continue
        data=combine(cache,yy);fits,bands,cuts=models_and_thresholds(data,cfg);del data
        m,x,y,_=read_year(a.tapes,yy,"fit");target,ok=measures(x,y,fee);pred=predict(fits,m,x)
        sc,cal=prediction_scores(yy,target,ok,pred)
        packed={};ix,gi=np.where(np.isfinite(x.reshape(len(m),6,-1)).all(axis=2))
        packed.update(minute=m[ix],geometry=gi,known=ok[ix,gi],width=x.reshape(len(m),6,-1)[ix,gi,0])
        for j,t in enumerate(TARGET):
            packed[t]=np.where(ok[ix,gi],target[ix,gi,j],np.nan)
            for k,v in pred.items():packed[k+"_"+t]=v[ix,gi,j]
        pd.DataFrame(packed).to_parquet(out/"predictions.parquet",index=False,compression="zstd")
        pd.DataFrame(sc).to_csv(out/"prediction_scores.csv",index=False);pd.DataFrame(cal).to_csv(out/"calibration.csv",index=False)
        source=a.policy/"folds"/str(yy)/"decisions.parquet"
        # The source model's locked OOF choices originate strictly before the forecast year.
        import time
        while not (source.parent/"complete.json").exists():time.sleep(15)
        prior=json.loads((source.parent/"complete.json").read_text())
        if prior["fit_years"]!=list(range(yy-5,yy)) or prior["choices_sha256"]!=sha256(source):raise ValueError("OOF organizer contract changed")
        prev=pd.read_parquet(source,columns=["minute","mechanical_24m","tree_full/forced"])
        if not np.array_equal(prev.minute,m):raise ValueError("OOF clock mismatch")
        plans={c:prev[c].to_numpy() for c in prev if c!="minute"}
        er,dy,pl=gated_books(yy,m,x,y,pred,bands,cuts,plans,fee)
        pd.DataFrame(er).to_csv(out/"economics.csv",index=False);pd.DataFrame(pl).to_csv(out/"matched.csv",index=False)
        dy.to_parquet(out/"daily.parquet",index=False)
        write_json(out/"complete.json",dict(train=list(range(yy-5,yy)),tested=yy,source_sha256=sha256(a.tapes/f"{yy}.npz"),
               known_geometry_rows=int(ok.sum()),organizer_sha256=sha256(source),features=feature_groups(cfg),
               width_bands=bands,cutoffs={k:{str(i):v for i,v in s.items()} for k,s in cuts.items()}))
        print("Teacher",yy,flush=True)
    years=base["validation_years"]
    for name in ("prediction_scores","calibration","economics","matched"):
        pd.concat([pd.read_csv(a.out/str(y)/(name+".csv")) for y in years],ignore_index=True).to_csv(a.out/(name+".csv"),index=False)
    dy=pd.concat([pd.read_parquet(a.out/str(y)/"daily.parquet") for y in years],ignore_index=True);rows=[]
    for (org,k,ph),g in dy.groupby(["organizer","gate","phase"]):
        for metric in ("cash","increment_vs_book"):
            frame=g.copy()
            if metric=="increment_vs_book":frame["cash"]=frame.cash-frame.base
            rows.append(dict(organizer=org,gate=k,phase=ph,metric=metric,**summary(frame)))
    pd.DataFrame(rows).to_csv(a.out/"cash_intervals.csv",index=False)
    write_json(a.out/"complete.json",dict(status="PRE_2023_DIAGNOSTIC_COMPLETE",folds=years,
                              protocol_sha256=sha256(a.out/"protocol.json")))


if __name__=="__main__":main()
