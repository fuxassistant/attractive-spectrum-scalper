"""Three-way, same-contact wave-shape evaluation and a single-position executable comparison."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .features import OUT,NS
from .first_waves import WAVES,KEYS,SCALES
from .organizer import DEST
from .models import encode,forecasts,partition,TRAIN_END
from .event_eval import expand,hash_coin
from .evaluate import ledger
from .attribution import interval


def read():
    parts=[pd.read_parquet(p) for p in sorted(WAVES.glob("*.parquet"))]
    f=pd.concat([p for p in parts if len(p)],ignore_index=True).sort_values(["date","decision_ns","uid"]).reset_index(drop=True)
    assert f.uid.is_unique
    f["split"]=f.date.map(partition);f["week"]=pd.to_datetime(f.date).dt.to_period("W").astype(str)
    f["london"]=f.phase.eq("London").astype(int);f["overlap"]=f.phase.eq("Overlap").astype(int)
    f["log_age"]=np.log1p(f.phase_age);f["log_remaining"]=np.log1p(f.phase_remaining)
    for sc in SCALES:
        arr=f[f"r{sc}_retreat_change"];reach=f[f"r{sc}_reach_change"]
        f[f"s{sc}"]=np.select([arr.isna(),arr<=-1+1e-7,arr>=1-1e-7],["missing","compressed","expanded"],default="flat")
        f[f"a{sc}"]=np.select([reach.isna(),reach>=1-1e-7,reach<=-1+1e-7],["missing","closer","further"],default="flat")
    return f


def masks(p,sc):
    r=p[f"s{sc}"];a=p[f"a{sc}"]
    cuts={"all":np.ones(len(p),bool),"unknown_face":p.toward==0,"missing_retreat":r=="missing",
           "initial":p.initial==1,"after_open":p.initial==0,"prior_jump":p.skipped_before>0,"from_inside":p.from_inside==1,
           "compressed":r=="compressed","expanded":r=="expanded","flat":r=="flat","closer":a=="closer","further":a=="further",
           "closer_and_compressed":(a=="closer")&(r=="compressed"),"further_and_expanded":(a=="further")&(r=="expanded")}
    if 'exact_dwell_s' in p:
        cuts.update(extreme_under_one_second=p.exact_dwell_s.lt(1),extreme_one_second_plus=p.exact_dwell_s.ge(1))
    return cuts


def distributions(f):
    rows=[];controls=[]
    for (kind,split),g in f.groupby(["kind","split"]):
        for sc in SCALES:
            for state,sel in masks(g,sc).items():
                x=g[sel]
                for bank in ("real","mirror","equal"):
                    y=x[bank+"_class"];n=y.count()
                    rows.append(dict(kind=kind,split=split,scale=sc,state=state,bank=bank,candidates=len(x),dates=x.date.nunique(),
                        known=n,unknown=len(x)-n,n_pass=sum(y==1),n_reflect=sum(y==-1),n_timer=sum(y==0),
                        pass_rate=sum(y==1)/n if n else np.nan,reflect_rate=sum(y==-1)/n if n else np.nan,timer_rate=sum(y==0)/n if n else np.nan,
                        pass_cash=x[bank+"_pass"].mean(),reflect_cash=x[bank+"_reflect"].mean(),initial=x.initial.sum(),jumps=x.skipped_before.gt(0).sum()))
                for col in ("class","pass","reflect"):
                    ok=x.real_class.notna()&x.mirror_class.notna() if col=="class" else x["real_"+col].notna()&x["mirror_"+col].notna()
                    a=x.loc[ok,"real_"+col];b=x.loc[ok,"mirror_"+col]
                    if col=="class":a=a.eq(1).astype(float);b=b.eq(1).astype(float)
                    by=(a-b).groupby(x.loc[ok,"week"]).mean();lo,hi,mn,mx=interval(by)
                    controls.append(dict(kind=kind,split=split,scale=sc,state=state,response=col,n=len(a),weeks=len(by),
                                    delta=(a-b).mean(),mean_week=by.mean(),lo=lo,hi=hi,loo_min=mn,loo_max=mx))
    pd.DataFrame(rows).to_csv(OUT/"first_wave_counts.csv",index=False)
    pd.DataFrame(controls).to_csv(OUT/"first_wave_mirrors.csv",index=False)


def compare_groups(f):
    rows=[];f=f.copy();f["offset_band"]=np.searchsorted([-.7,-.4,.1],f.offset)
    cut=f.loc[f.date<TRAIN_END,"unit"].median();f["unit_band"]=(f.unit>=cut).astype(int)
    for (kind,split),g in f.groupby(["kind","split"]):
        for sc in SCALES:
            for attribute,col,first,second in (("retreat",f"s{sc}","compressed","expanded"),("reach",f"a{sc}","closer","further")):
                z=g[g[col].isin([first,second])].copy()
                z["pass_real"]=z.real_class.eq(1).astype(float).where(z.real_class.notna())
                z["pass_mirror"]=z.mirror_class.eq(1).astype(float).where(z.mirror_class.notna())
                z["pass_delta"]=z.pass_real-z.pass_mirror;z["cash_delta"]=z.real_pass-z.mirror_pass
                for target in ("pass_real","pass_mirror","pass_delta","real_pass","cash_delta"):
                    for tab,groups in (("unadjusted",[]),("geometry",["phase","from_inside","offset_band","unit_band"])):
                        a=z.groupby([*groups,col])[target].agg(["mean","count"])
                        if a.empty:effective=0;diff=np.nan
                        elif not groups:
                            m=a["mean"];n=a["count"];effective=min(n.get(first,0),n.get(second,0))
                            diff=m.get(first,np.nan)-m.get(second,np.nan)
                        else:
                            a=a.unstack(col).dropna()
                            if not {first,second}.issubset(a["mean"].columns) or not len(a):effective=0;diff=np.nan
                            else:
                                w=a["count"].min(axis=1);effective=w.sum()
                                diff=np.average(a["mean"][first]-a["mean"][second],weights=w) if effective else np.nan
                        rows.append(dict(kind=kind,split=split,scale=sc,attribute=attribute,target=target,control=tab,
                                         first=first,second=second,first_total=sum(z[col]==first),second_total=sum(z[col]==second),
                                         effective=effective,difference=diff))
    pd.DataFrame(rows).to_csv(OUT/"first_wave_contrasts.csv",index=False)


def fit(f):
    g=f[(f.kind=="edge")&(f.toward!=0)].sort_values(["date","decision_ns"]).copy().reset_index(drop=True)
    z=g.real_class;classes=(-1,0,1);valid=z.notna().to_numpy()
    y=np.column_stack([z.eq(c).astype(float).where(z.notna()) for c in classes]);base=["london","overlap","from_inside","outward","initial","offset","unit","spread","log_age","log_remaining"]
    dims={"geometry":base,"wave50":base+["r50_"+c for c in KEYS],"wave100":base+["r100_"+c for c in KEYS],
          "both":base+[f"r{sc}_{c}" for sc in SCALES for c in KEYS]}
    if 'exact_dwell_s' in g:
        g['prior_dwell']=np.log1p(g.exact_dwell_s);g['prior_shift']=(g.center-g.sampled_center).abs()
        extra=['prior_dwell','prior_shift','previous_coverage']
        dims['level_history']=base+extra;dims['both_history']=dims['both']+extra
    output={};stats=[];ref={}
    for tier,cols in dims.items():
        x=encode(g,cols);allp=np.stack([forecasts(x,g,y[:,j]) for j in range(3)],axis=1)
        allp=np.clip(allp,.005,1.);allp/=np.sum(allp,axis=1,keepdims=True)
        pred_cash={arm:forecasts(x,g,g["real_"+arm].clip(-15,15).to_numpy()) for arm in ("pass","reflect")}
        for j,fitmode in enumerate(("frozen","day","week")):
            p=allp[:,:,j];loss=np.sum((p-y)**2,axis=1)
            if tier=="geometry":ref[fitmode]=loss
            for i,name in enumerate(("reflect","timer","pass")):g[f"{tier}_{fitmode}_{name}_prob"]=p[:,i]
            for name,a in pred_cash.items():g[f"{tier}_{fitmode}_{name}_cash"]=a[:,j]
            for split in ("cal","test","sep"):
                m=(g.split==split).to_numpy()&valid&np.isfinite(loss);w=g.loc[m,"week"]
                dif=pd.Series(ref[fitmode][m]-loss[m]).groupby(w.to_numpy()).mean();lo,hi,mn,mx=interval(dif)
                stats.append(dict(tier=tier,fit=fitmode,split=split,n=m.sum(),weeks=len(dif),brier3=loss[m].mean(),
                                     logloss=-np.sum(y[m]*np.log(p[m]),axis=1).mean(),
                                     observed_pass=y[m,2].mean(),observed_timer=y[m,1].mean(),observed_reflect=y[m,0].mean(),
                                     gain_mean_week=dif.mean(),lo=lo,hi=hi,loo_min=mn,loo_max=mx))
    pd.DataFrame(stats).to_csv(OUT/"first_wave_forecasts.csv",index=False)
    g[g.date>=TRAIN_END].to_parquet(OUT/"first_wave_predictions.parquet",index=False,compression="zstd")
    return g[g.date>=TRAIN_END].reset_index(drop=True)


def accounts(g):
    dates=[p.stem for p in sorted(DEST.glob("*.parquet")) if p.stem>=TRAIN_END]
    n=len(g);allrows=[];wk=[];ts=g.decision_ns.to_numpy();anytime=np.ones(n,bool);none=np.zeros(n,bool);coin=hash_coin(ts)
    specs={"wait":(none,none),"pass_all":(anytime,anytime),"reflect_all":(none,anytime),"coin_all":(coin,anytime)}
    for sc in SCALES:
        cls=masks(g,sc);push=cls["compressed"].to_numpy();fade=cls["expanded"].to_numpy()
        strong=cls["closer_and_compressed"].to_numpy();weak=cls["further_and_expanded"].to_numpy()
        for tag,side,mask in (("compressed_pass",anytime,push),("expanded_reflect",none,fade),
                               ("both_rules",push,push|fade),("joint_pressure",strong,strong|weak)):
            for control,s in (("rule",side),("opposite",~side),("coin",coin)):
                specs[f"r{sc}_{tag}_{control}"]=(s,mask)
    available_tiers=[k for k in ("geometry","wave50","wave100","both","level_history","both_history") if k+'_day_pass_cash' in g]
    for tier in available_tiers:
        for cadence in ("day","week","frozen"):
            p=g[f"{tier}_{cadence}_pass_cash"].to_numpy();q=g[f"{tier}_{cadence}_reflect_cash"].to_numpy()
            eligible=np.maximum(p,q)>0;side=p>=q
            specs[tier+"_"+cadence]=(side,eligible)
            if tier=="both" and cadence=="day":specs["both_day_opposite"]=(~side,eligible);specs["both_day_coin"]=(coin,eligible)
    for name,(side,admit) in specs.items():
        for bank in ("real","mirror","equal"):
            p=g[["uid","date","decision_ns"]].copy();co=g[[f"{v}_{a}" for v in ("real","mirror","equal") for a in ("pass","reflect")]].notna().all(axis=1)
            p["cash"]=np.where(side,g[bank+"_pass"],g[bank+"_reflect"]);p.loc[~co,"cash"]=np.nan
            p["release"]=np.maximum(g.deadline,g.decision_ns+NS//10)+NS//10
            dd,tr=ledger(p,admit.astype(float),"cash","release",dates);dd["split"]=dd.date.map(partition);tr["split"]=tr.date.map(partition)
            rr,ww=expand(dd,tr,dict(model=name,fit="first",arm=bank,lat=100,control="same_clock"));allrows.extend(rr);wk.extend(ww)
    pd.DataFrame(allrows).to_csv(OUT/"first_wave_accounts.csv",index=False);pd.concat(wk).to_csv(OUT/"first_wave_weeks.csv",index=False)


def run():
    f=read();distributions(f);compare_groups(f);g=fit(f);accounts(g)


if __name__=="__main__":
    with threadpool_limits(1):run()
