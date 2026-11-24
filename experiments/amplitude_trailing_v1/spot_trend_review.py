"""Inclusive registered trade tails, calibrated risk profiles and attrition of the actual book."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .build import write_json,sha256
from .spot_trend_fit import FAMILIES
from .spot_trend_risk import AMBIGUOUS,CENTER,ESCAPE,GAP,NEITHER


def interval(x,day,denom=None,seed=912141):
    if denom is None:denom=np.zeros(len(x))
    g=pd.DataFrame({"x":np.asarray(x),"n":np.asarray(denom),"day":np.asarray(day)}).groupby("day")[["x","n"]].sum().to_numpy()
    rng=np.random.default_rng(seed);draw=rng.integers(len(g),size=(1000,len(g)))
    v=g[draw].sum(1);raw=g.sum(axis=0);ratio=raw[1]>0
    stat=raw[0]/raw[1] if ratio else raw[0]
    boot=v[:,0]/np.maximum(v[:,1],1e-12) if ratio else v[:,0]
    return float(stat),float(np.quantile(boot,.025)),float(np.quantile(boot,.975))


def get_cases(src,run,benchmark):
    records=[];coverage=[]
    for year in range(2018,2023):
        pred=pd.read_parquet(run/str(year)/"predictions.parquet");z=pd.read_parquet(src/str(year)/"states.parquet",
                          columns=["minute","action","resolved_return","resolved_failure","near_arrivals"])
        pred=pred.merge(z,on=["minute","action"],validate="1:1");pred["year"]=year
        orig=pd.read_parquet(benchmark/f"benchmark_{year}.parquet",columns=["minute","phase","gate","net","ok"])
        for pf,g in orig.groupby("phase"):
            f=pred[pred.phase==pf];groups=f.groupby("block",sort=False).ok.agg(["sum","count"])
            common=groups[(groups["sum"]==5)&(groups["count"]==5)]
            coverage.append(dict(year=year,phase=pf,scheduled=len(g),original_signals=int((g.gate>0).sum()),
               missing_trigger=int((g.gate==-1).sum()),no_prefix=int((g.gate==-2).sum()),known_fills=int(g.ok.sum()),
               original_net=float(g.net.sum()),near=len(f),known_near=int(f.ok.sum()),complete_quota_blocks=int(f.complete_block.sum()//5),
               complete_economic_blocks=len(common)))
        records.append(pred)
    f=pd.concat(records,ignore_index=True);f["group_key"]=pd.factorize(pd.MultiIndex.from_frame(f[["year","block"]]))[0]
    sums=f.groupby("group_key").ok.transform("sum")
    f["common"]=f.complete_block&(sums==5)
    return f,pd.DataFrame(coverage)


def economic(f,coverage):
    common=f.common.to_numpy();valid=f.ok.to_numpy();net=f.net.fillna(0).to_numpy(float)
    gross=f.gross.fillna(0).to_numpy(float);risk=f.risk.to_numpy(float)
    threshold=np.maximum(1.,1.5*risk);tail=net<=-threshold;mae=f.mae.fillna(0).to_numpy()>=threshold
    excess=np.maximum(0,-net-threshold);day=f.day.to_numpy();rows=[];diff=[];led=[]
    for sev in ("soft","strong"):
        baseline=~f[sev+"_geometry_veto"].to_numpy()
        for name in ["no_veto","random_expected",*FAMILIES]:
            deterministic=name!="random_expected"
            keep=np.ones(len(f),float) if name=="no_veto" else np.full(len(f),.8) if not deterministic else (~f[sev+"_"+name+"_veto"]).to_numpy().astype(float)
            for p in (0,1):
                group=f.phase.to_numpy()==p;ok=common&group;w=keep[ok]
                # Random expectation uses each complete block's known 4/5 retention exactly.
                chosen=ok&(keep>0) if deterministic else ok
                chosen_n=round(w.sum());known_net=float(np.sum(w*net[ok]));n_tail=float(np.sum(w*tail[ok]))
                vals=net[chosen];q=np.quantile(vals,.05)
                rows.append(dict(severity=sev,family=name,phase=p,common=int(ok.sum()),accepted=chosen_n,net=known_net,gross=float(np.sum(w*gross[ok])),
                    vetoed=int(ok.sum()-chosen_n),net_per_accepted=known_net/chosen_n,deep_loss=n_tail,
                    deep_per_1000=1000*n_tail/chosen_n,mae_tail=float(np.sum(w*mae[ok])),
                    excess_loss=float(np.sum(w*excess[ok])),worst5_mean=float(vals[vals<=q].mean()),
                    strict=float(np.sum(w*f.strict[ok])),favorable=float(np.sum(w*f.favorable[ok]))))
                if name not in ("no_veto","random_expected"):
                    for ref,ref_keep in (("uniform_in_block",np.full(ok.sum(),.8)),("geometry",baseline[ok]),("no_veto",np.ones(ok.sum()))):
                        dw=keep[ok]-ref_keep;d=dict(severity=sev,family=name,phase=p,reference=ref)
                        for k,z in (("cash",dw*net[ok]),("gross",dw*gross[ok]),("tail_trades_avoided",-dw*tail[ok]),
                                       ("mae_tail_avoided",-dw*mae[ok]),("excess_loss_avoided",-dw*excess[ok])):
                            d[k],d[k+"_lo"],d[k+"_hi"]=interval(z,day[ok])
                        diff.append(d)
                if deterministic:
                    for yr in range(2018,2023):
                        mask=group&(f.year.to_numpy()==yr);cp=coverage[(coverage.phase==p)&(coverage.year==yr)].iloc[0]
                        skip=mask&(keep==0);unknown=int((skip&~valid).sum())
                        delta=-float(net[skip&valid].sum())
                        led.append(dict(year=yr,phase=p,severity=sev,family=name,all_slots=int(cp.scheduled),all_signals=int(cp.original_signals),
                           near=int(mask.sum()),vetoed=int(skip.sum()),vetoed_unknown=unknown,known_kept_all=int(cp.known_fills-(skip&valid).sum()),
                           all_unknown_kept=int(cp.original_signals-cp.known_fills-unknown),
                           unfiltered_cash=cp.original_net,entire_policy_cash=cp.original_net+delta,all_cash_change=delta))
    return pd.DataFrame(rows),pd.DataFrame(diff),pd.DataFrame(led)


def risk_diagnostics(f):
    rows=[];cal=[];reg=[];error=[]
    year=f.year.to_numpy();net=f.net.to_numpy(float);economic=f.ok.to_numpy()
    tail=net<=-np.maximum(1.,1.5*f.risk.to_numpy());day=f.day.to_numpy()
    near=f.near_inward_shift.to_numpy()>=.15;far=f.far_inward_shift.to_numpy()>=.15
    squeeze=np.select([near&far,near&~far,far&~near],["both_inward","defended_wall_inward","opposite_wall_inward"],default="neither_inward")
    tags={"squeeze":squeeze,"resolved_rebounds":np.minimum(f.resolved_return.fillna(0).to_numpy(),2).astype(int).astype(str),
          "entries_from_side":np.where(f.side==1,"long","short")}
    for sev in ("soft","strong"):
        target=f[sev+"_class"].to_numpy(int);known=target<GAP;clear=target<AMBIGUOUS;event=target==ESCAPE
        p_base=f[sev+"_geometry_p1"].to_numpy(float);p_full=f[sev+"_full_p1"].to_numpy(float)
        for fam in FAMILIES:
            p=f[sev+"_"+fam+"_p1"].to_numpy(float);amb=f[sev+"_"+fam+"_p3"].to_numpy(float)
            cond=p/np.maximum(1-amb,1e-6);u=clear&(target!=NEITHER)
            for yr in [0,2018,2019,2020,2021,2022]:
                mask=np.ones(len(f),bool) if yr==0 else year==yr
                k=mask&known;resolved=mask&clear;ec=mask&economic
                qs=np.quantile(p[mask],[.2,.8]);lo=k&(p<=qs[0]);hi=k&(p>=qs[1])
                rows.append(dict(year=yr,severity=sev,family=fam,n=int(mask.sum()),gap=int((mask&~known).sum()),ambiguous=int((mask&(target==AMBIGUOUS)).sum()),
                    observed_lower=event[k].mean(),observed_upper=(event[k]|(target[k]==AMBIGUOUS)).mean(),forecast_lower=p[k].mean(),
                    forecast_upper=(p[k]+amb[k]).mean(),brier=np.mean((p[k]-event[k])**2),
                    auc_clear=roc_auc_score(event[resolved],cond[resolved]),auc_center_escape=roc_auc_score(event[u&mask],cond[u&mask]),
                    auc_actual_loss_tail=roc_auc_score(tail[ec],p[ec]),bottom_quintile_observed=event[lo].mean(),top_quintile_observed=event[hi].mean(),
                    mean_risk_top=p[hi].mean()))
            k=known;gain=(p_base[k]-event[k])**2-(p[k]-event[k])**2
            point,l,h=interval(gain,day[k],np.ones(k.sum()))
            error.append(dict(severity=sev,family=fam,mean_brier_improvement_over_geometry=point,ci_lo=l,ci_hi=h))
            cuts=np.unique(np.quantile(p[k],np.arange(.1,1.,.1)));bn=np.searchsorted(cuts,p,"right")
            for i in range(len(cuts)+1):
                z=k&(bn==i)
                cal.append(dict(severity=sev,family=fam,decile=i+1,n=int(z.sum()),pred=p[z].mean(),actual=event[z].mean(),
                      observed_possible=(event[z]|(target[z]==AMBIGUOUS)).mean(),pred_possible=(p[z]+amb[z]).mean()))
        for label,values in tags.items():
            for val in np.unique(values):
                k=known&(values==val);ec=economic&(values==val)
                reg.append(dict(severity=sev,group=label,value=val,n=int(k.sum()),observed=event[k].mean(),geometry_predicted=p_base[k].mean(),
                        full_predicted=p_full[k].mean(),mean_width=float(f.width[k].mean()),cash_mean=float(np.mean(net[ec]))))
    return [pd.DataFrame(i) for i in (rows,cal,reg,error)]


def ceilings(f):
    rows=[];tax=[]
    for sev in ("soft","strong"):
        y=f[sev+"_class"].to_numpy();confirmed=y==ESCAPE;amb=y==AMBIGUOUS
        g=f.group_key.to_numpy(int);ph=f.phase.to_numpy()
        known=f.common.to_numpy()&(np.bincount(g,weights=(y>=GAP))[g]==0)
        net=f.net.fillna(0).to_numpy(float);risk=f.risk.to_numpy(float);tail=net<=-np.maximum(1.,1.5*risk)
        for name,score in (("future_escape_class",confirmed.astype(float)+.5*amb),("future_worst_trade",-net)):
            best=np.full(g.max()+1,-np.inf);np.maximum.at(best,g,score);is_best=abs(score-best[g])<1e-8
            n=np.bincount(g,weights=is_best);prob=is_best/n[g]
            for p in (0,1):
                use=known&(ph==p)
                rows.append(dict(severity=sev,diagnostic=name,phase=p,common=int(use.sum()),cash_vs_uniform=float(((.2-prob[use])*net[use]).sum()),
                          deep_loss_avoided_vs_uniform=float(((prob[use]-.2)*tail[use]).sum())))
        for status,label in [(CENTER,"center"),(ESCAPE,"escape"),(NEITHER,"neither"),(AMBIGUOUS,"ambiguous"),(GAP,"gap")]:
            mask=y==status
            for relation,z in (("all",mask),("resolved_by_mechanical_exit",mask&(f[sev+"_upper_min"]<=f.hold_min).to_numpy()),
                          ("resolved_after_mechanical_exit",mask&(f[sev+"_upper_min"]>f.hold_min).to_numpy())):
                ok=z&f.ok.to_numpy()
                if not ok.any():continue
                tax.append(dict(severity=sev,status=label,relative_to_exit=relation,paths=int(z.sum()),known_trade=int(ok.sum()),
                    net_mean=float(net[ok].mean()),gross_mean=float(f.gross[ok].mean()),tail_fraction=float(tail[ok].mean()),
                    mae_mean=float(f.mae[ok].mean()),median_resolution_upper=float(f.loc[ok,sev+"_upper_min"].median())))
    return pd.DataFrame(rows),pd.DataFrame(tax)


def timing_and_clusters(f):
    sub=[];ci=[]
    net=f.net.fillna(0).to_numpy(float);tail=net<=-np.maximum(1.,1.5*f.risk.to_numpy())
    dates=f.day.to_numpy();weeks=(dates+3)//7
    for sev in ("soft","strong"):
        p=f[sev+"_full_p1"].to_numpy();cut=f[sev+"_full_cut"].to_numpy()
        veto=f[sev+"_full_veto"].to_numpy();base=f[sev+"_geometry_veto"].to_numpy()
        target=f[sev+"_class"].to_numpy();valid=target<GAP
        for ph in (0,1):
            o=f.common.to_numpy()&(f.phase.to_numpy()==ph)
            for label,m in (("kept",~veto),("recognized_at_threshold",veto&(p>=cut)),
                         ("quota_forced_without_crossing",veto&(p<cut))):
                use=o&m;k=use&valid
                sub.append(dict(severity=sev,phase=ph,category=label,n=int(use.sum()),
                     average_probability=p[use].mean(),known_market_paths=int(k.sum()),
                     confirmed_risk=(target[k]==ESCAPE).mean(),known_mean_net=net[use].mean(),net_tail=tail[use].mean()))
            for ref,delta in (("uniform_in_block",(.2-veto[o].astype(float))),("geometry",base[o].astype(float)-veto[o].astype(float))):
                values=delta*net[o];day_sums=pd.Series(values,index=dates[o]).groupby(level=0).sum().to_numpy()
                pt,lo,hi=interval(values,weeks[o])
                ci.append(dict(severity=sev,phase=ph,reference=ref,cash=pt,weekly_ci_lo=lo,weekly_ci_hi=hi,
                               without_two_best_days=np.sort(day_sums)[:-2].sum(),weeks=len(np.unique(weeks[o]))))
    return pd.DataFrame(sub),pd.DataFrame(ci)


def check_probability_coherence(f):
    audit=[]
    for name in FAMILIES:
        for sev in ("soft","strong"):
            p=f[[sev+"_"+name+"_p"+str(i) for i in range(4)]].to_numpy()
            if not np.isfinite(p).all() or (p<0).any() or np.max(abs(p.sum(1)-1))>2e-6:
                raise ValueError("Non-probability OOF output")
        lo_soft=f["soft_"+name+"_p1"].to_numpy();soft_upper=lo_soft+f["soft_"+name+"_p3"].to_numpy()
        strong=f["strong_"+name+"_p1"].to_numpy()
        for yr in range(2018,2023):
            use=f.year==yr
            audit.append(dict(year=yr,family=name,gates=int(use.sum()),
                strong_above_soft_confirmed=int(((strong>lo_soft+1e-7)&use).sum()),
                strong_above_possible_soft=int(((strong>soft_upper+1e-7)&use).sum()),
                max_strong_minus_possible_soft=float(np.maximum(0,strong[use]-soft_upper[use]).max())))
    return pd.DataFrame(audit)


def price_vs_trade_risk(f):
    records=[];comparisons=[]
    for yr in range(2018,2023):
        d=f[(f.year==yr)&f.ok].copy()
        threshold=np.maximum(1.,1.5*d.risk.to_numpy());d["trade_tail"]=d.net.to_numpy()<=-threshold
        d["atr_band"]=np.digitize(d.atr10,[.25,.5,1.,2.])
        for sv in ("soft","strong"):
            label=d[sv+"_class"].to_numpy();p=d[sv+"_full_p1"].to_numpy()
            dec=np.searchsorted(np.quantile(p,np.arange(.1,1.,.1)),p,"right")
            for i in np.unique(dec):
                k=dec==i;known=k&(label<GAP);esc=known&(label==ESCAPE)
                records.append(dict(year=yr,severity=sv,risk_decile=int(i)+1,n=int(k.sum()),
                    predicted=p[k].mean(),confirmed_rate=esc.sum()/known.sum(),mean_width=d.width[k].mean(),
                    mean_atr=d.atr10[k].mean(),mean_risk=d.risk[k].mean(),mean_hold=d.hold_min[k].mean(),
                    trade_tail_rate=d.trade_tail[k].mean(),mean_net=d.net[k].mean(),
                    mean_mae=d.mae[k].mean()))
            pair_count=0;weighted=0.
            for _,z in d.groupby(["phase","side","band","atr_band"],sort=False):
                y=z.trade_tail.to_numpy();pairs=int(y.sum())*int((~y).sum())
                if not pairs:continue
                weighted+=pairs*roc_auc_score(y,z[sv+"_full_p1"]);pair_count+=pairs
            comparisons.append(dict(year=yr,severity=sv,tail_auc_global=roc_auc_score(d.trade_tail,p),
                   tail_auc_within_same_side_phase_width_atr=weighted/pair_count,comparable_pairs=pair_count))
    return pd.DataFrame(records),pd.DataFrame(comparisons)


def main():
    ap=argparse.ArgumentParser()
    for k in ("src","run","benchmark","out"):ap.add_argument(k,type=Path)
    a=ap.parse_args();a.out.mkdir(exist_ok=False,parents=True);f,cov=get_cases(a.src,a.run,a.benchmark)
    cov.to_csv(a.out/"coverage.csv",index=False)
    for file,frame in zip(("portfolio","paired_economic_intervals","whole_book"),economic(f,cov)):frame.to_csv(a.out/(file+".csv"),index=False)
    for file,frame in zip(("risk_scores","reliability_deciles","state_groups","incremental_brier"),risk_diagnostics(f)):frame.to_csv(a.out/(file+".csv"),index=False)
    for file,frame in zip(("hindsight_capacity","path_classes_and_exits"),ceilings(f)):frame.to_csv(a.out/(file+".csv"),index=False)
    for file,frame in zip(("recognized_vs_quota","weekly_sensitivity"),timing_and_clusters(f)):frame.to_csv(a.out/(file+".csv"),index=False)
    check_probability_coherence(f).to_csv(a.out/"probability_coherence.csv",index=False)
    for file,frame in zip(("risk_deciles_trade_economics","within_price_risk_auc"),price_vs_trade_risk(f)):frame.to_csv(a.out/(file+".csv"),index=False)
    write_json(a.out/"complete.json",dict(status="PRE_2023_WALL_RISK_REVIEW",registered_tail="net <= -max(1.00,1.50R); MAE >= max(1.00,1.50R)",
               worst5="Empirical average of known retained trades at/below their sample 5th percentile. Uniform-group expectation uses unconditional empirical tail as distribution reference.",
               learning_receipt=sha256(a.run/"complete.json"),source_receipt=sha256(a.src/"complete.json"),code_sha256=sha256(Path(__file__))))


if __name__=="__main__":main()
