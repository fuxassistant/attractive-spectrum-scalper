"""Price of veto intensity, using the frozen pre-2023 OOF scores with prior-year thresholds."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .build import sha256,write_json
from .spot_trend_direct import target,transform as binary_transform
from .spot_trend_fit import FAMILIES,load_year,raw_prob,transform as multi_transform
from .spot_trend_review import interval
from .spot_trend_risk import GAP


FAMILIES_USED=("direct_full","direct_geometry","strong_full","mechanical")
BUDGETS=(10,5,3)
STRATA=["month","phase","side","period","band"]
PERIOD=["phase","side","period","band"]


def known_stop_risk(d):
    distance=np.maximum(0.,(d.u0_w+d.stop_w)*d.width)
    return ((distance+.50)/np.maximum(1.,1.50*d.risk)).to_numpy()


def cutoffs(cal,score,test,fraction):
    c=cal[PERIOD].copy();c["score"]=score
    g=c.groupby(PERIOD).score;tab=g.quantile(1-fraction).rename("q").to_frame();tab["n"]=g.size();tab=tab[tab.n>=40]
    coarse=c.groupby(["side","band"]).score.quantile(1-fraction).rename("coarse")
    z=test[PERIOD].join(tab.q,on=PERIOD).join(coarse,on=["side","band"])
    return z.q.fillna(z.coarse).fillna(np.quantile(score,1-fraction)).to_numpy()


def block_coordinates(d,k):
    g=d.groupby(STRATA,sort=False).cumcount().to_numpy(int);keys=d[STRATA].copy();keys["batch"]=g//k
    group=pd.factorize(pd.MultiIndex.from_frame(keys),sort=False)[0]
    return group,g%k,np.bincount(group)[group]==k


def veto(score,cut,group,pos,k):
    used=np.zeros(group.max()+1,bool);v=np.zeros(len(group),bool)
    for i,b in enumerate(group):
        if not used[b] and (score[i]>=cut[i] or pos[i]==k-1):
            v[i]=True;used[b]=True
    return v


def fit_reference(x,y,cols,cfg,cal,test,coef,multi):
    model=HistGradientBoostingClassifier(**cfg)
    model.fit(x[cols].to_numpy("f4"),y)
    def apply(d):
        f=d[cols].to_numpy("f4")
        if multi:return multi_transform(raw_prob(model,f),coef)[:,1]
        return binary_transform(model.predict_proba(f)[:,1],coef)
    return apply(cal),apply(test)


def one_year(work,out,cfg,yr,cache):
    for y in range(yr-5,yr+1):
        if y not in cache:cache[y]=load_year(work,y)
    tr=pd.concat([cache[y] for y in range(yr-5,yr-1)],ignore_index=True);cal=cache[yr-1];te=cache[yr]
    primary=work/"rolling"/str(yr);direct=work/"direct_loss"/str(yr)
    original=pd.read_parquet(direct/"predictions.parquet",columns=["minute","strong_full_p1","strong_full_veto","direct_full_p","direct_full_veto","direct_geometry_p","direct_geometry_veto"])
    if not np.array_equal(original.minute,te.minute) or not te.event.is_monotonic_increasing:raise ValueError("Changed event chronology")
    pcfg=json.loads((primary/"complete.json").read_text());bcfg=json.loads((direct/"receipt.json").read_text())
    filt=tr.ok.to_numpy();y=target(tr)[filt];valid=tr.strong_class<GAP
    scores={"mechanical":(known_stop_risk(cal),known_stop_risk(te))};max_error={}
    with threadpool_limits(limits=1):
        for n in FAMILIES_USED[:3]:
            features=FAMILIES[n.split("_")[1]];multi=n=="strong_full"
            if multi:cols=pcfg["models"][n];x=tr[valid];z=tr.loc[valid,"strong_class"].to_numpy(int)
            else:cols=bcfg["models"][n];x=tr[filt];z=y
            c,t=fit_reference(x,z,features,cfg,cal,te,np.array(cols["calibration"]),multi)
            frozen=original[n+("_p1" if multi else "_p")].to_numpy()
            err=float(np.max(abs(t-frozen)));max_error[n]=err
            if err>3.1e-8:raise ValueError(("Frozen score differs",n,yr,err))
            scores[n]=(c,t)
    # Keep choices and classes physically distinct. Features and stored OOF probabilities set all action masks.
    decisions=te[["year","minute","event","day","phase","side","period","band","month"]].copy()
    for k in (*BUDGETS,30):
        gr,pos,full=block_coordinates(te,k);decisions[f"group_{k}"]=gr;decisions[f"pos_{k}"]=pos;decisions[f"complete_{k}"]=full
        if k==30:continue
        for n,(pc,pt) in scores.items():
            cut=cutoffs(cal,pc,te,1/k);v=veto(pt,cut,gr,pos,k)
            if not np.all(np.bincount(gr,weights=v)[np.unique(gr[full])]==1):raise ValueError("Incorrect quota")
            if k==5 and n!="mechanical" and not np.array_equal(v,original[n+"_veto"]):raise ValueError(("Changed registered veto",yr,n))
            decisions[f"veto_{n}_{k}"]=v
    d=out/str(yr);d.mkdir(exist_ok=True)
    decisions.to_parquet(d/"decisions.parquet",compression="zstd",index=False)
    write_json(d/"receipt.json",dict(year=yr,gates=len(te),fit=list(range(yr-5,yr-1)),cal=yr-1,original_direct_predictions=sha256(direct/"predictions.parquet"),
        original_competing_predictions=sha256(primary/"predictions.parquet"),max_score_discrepancy=max_error,decisions=sha256(d/"decisions.parquet")))
    del cache[yr-5];print("Price of protection",yr,flush=True)


def score(work,out):
    parts=[]
    for y in range(2018,2023):
        x=pd.read_parquet(out/str(y)/"decisions.parquet");econ=pd.read_parquet(work/"direct_loss"/str(y)/"predictions.parquet",
                columns=["minute","net","risk","mae","ok","strict","favorable"])
        parts.append(x.merge(econ,on="minute",validate="1:1"))
    d=pd.concat(parts,ignore_index=True);rows=[];effects=[];summaries=[];ledgers=[]
    for k in BUDGETS:
        eligible=d[f"complete_{k}"]&d.groupby(["year",f"group_{k}"]).ok.transform("sum").eq(k)
        shared=d.complete_30&d.groupby(["year","group_30"]).ok.transform("sum").eq(30)
        if (shared&~eligible).any():raise ValueError("Shared multiples must contain full economic blocks at each intensity")
        for (yr,phase),roster in d.groupby(["year","phase"]):
            for name in FAMILIES_USED:
                v=roster[f"veto_{name}_{k}"]
                ledgers.append(dict(year=yr,phase=phase,k=k,family=name,all_near=len(roster),unknown=int((~roster.ok).sum()),
                    all_veto=int(v.sum()),veto_unknown=int((v&~roster.ok).sum()),complete_k=int(roster[f"complete_{k}"].sum()),
                    known_cash_after=float(roster.loc[~v&roster.ok,"net"].sum()),known_cash_before=float(roster.loc[roster.ok,"net"].sum())))
        for cohort,mask in (("native",eligible),("same_30",shared)):
            for phase,f in d[mask].groupby("phase"):
                day=f.day.to_numpy(int);net=f.net.to_numpy(float);th=np.maximum(1.,1.5*f.risk.to_numpy());tail=net<=-th;bigwin=net>=th
                mae=f.mae.to_numpy()>=th;excess=np.maximum(0,-net-th)
                arms={n:1.-f[f"veto_{n}_{k}"].to_numpy(float) for n in FAMILIES_USED};arms["uniform"]=np.full(len(f),1.-1/k);arms["no_veto"]=np.ones(len(f))
                for n,w in arms.items():
                    kept=w.sum();ident=dict(cohort=cohort,k=k,phase=phase,family=n)
                    chosen=net[w>0];p05=np.quantile(chosen,.05)
                    rows.append(dict(**ident,common=len(f),kept=kept,veto=len(f)-kept,known_cash=w@net,
                        losses=w@tail,great_wins=w@bigwin,mae_tails=w@mae,absolute_loss=w@np.minimum(net,0),
                        wins_value=w@np.maximum(net,0),losses_per_1000=1000*(w@tail)/kept,excess_loss=w@excess,
                        strict=w@f.strict,favorable=w@f.favorable,worst5_mean=chosen[chosen<=p05].mean()))
                    if n not in FAMILIES_USED:continue
                    for ref in (("uniform","mechanical","direct_geometry","strong_full") if n=="direct_full" else ("uniform",)):
                        delta=w-arms[ref];changes={"cash":delta*net,"deep_losses_prevented":-delta*tail,
                            "large_wins_missed":-delta*bigwin,"all_wins_missed":-delta*(net>0),"excess_loss_saved":-delta*excess,
                            "positive_net_missed":-delta*np.maximum(net,0),"absolute_negative_net_saved":delta*np.minimum(net,0)}
                        record=dict(**ident,comparator=ref)
                        # Daily grouped effects for all metrics. Draw once per comparator and measure to preserve exact pairing.
                        metrics=list(changes);daycash=pd.DataFrame(changes).groupby(day,sort=False).sum().to_numpy()
                        rng=np.random.default_rng(814601);draw=rng.multinomial(len(daycash),np.full(len(daycash),1/len(daycash)),1000)
                        boot=draw@daycash;low,high=np.quantile(boot,[.025,.975],axis=0)
                        for j,m in enumerate(metrics):record[m]=float(daycash[:,j].sum());record[m+"_lo"]=float(low[j]);record[m+"_hi"]=float(high[j])
                        effects.append(record)
                        if n=="direct_full" and ref=="uniform":
                            for year,group in f.groupby("year"):
                                ix=f.index.get_indexer(group.index);summaries.append(dict(**ident,year=year,common=len(ix),kept=float(w[ix].sum()),
                                    cash=float(changes["cash"][ix].sum()),deep_losses_prevented=float(changes["deep_losses_prevented"][ix].sum()),
                                    large_wins_missed=float(changes["large_wins_missed"][ix].sum())))
    for file,records in (("portfolio",rows),("paired_effects",effects),("yearly",summaries),("all_near_ledger",ledgers)):
        pd.DataFrame(records).to_csv(out/(file+".csv"),index=False)


def main():
    p=argparse.ArgumentParser();p.add_argument("work",type=Path);p.add_argument("out",type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((a.work/"protocol.json").read_text())["cfg"]["model"]
    ident=dict(scope="Post-hoc development-only intensities after original 1/5 outcome; 2018-22 only.",budgets=list(BUDGETS),
        arms=list(FAMILIES_USED),calibration="Last pre-evaluation year score quantile 1-1/K, >=40 phase/side/period/width records; fallback side/width then all. First crossing or forced Kth.",
        mechanical="max(0,(u0/W+stop_W)*W)+0.50 divided by max(1.00,1.5R), all available at price of confirmation close, before next open.",
        strict_gain_loss="Large positive net >= max(1USD,1.50R); large negative net <= -max(1USD,1.50R). Paired bootstrap intervals by UTC day.",
        cohorts="Native complete K-sized blocks; shared economic 30-sized blocks aligned within calendar month, phase, side, UTC period and width. Non-filled decisions reported separately.",
        code=sha256(Path(__file__)),source=sha256(a.work/"rolling"/"complete.json"),direct=sha256(a.work/"direct_loss"/"complete.json"))
    protocol=a.out/"protocol.json"
    if protocol.exists() and json.loads(protocol.read_text())!=ident:raise ValueError("Changed budget protocol")
    write_json(protocol,ident);cache={}
    for yr in range(2018,2023):
        if not (a.out/str(yr)/"receipt.json").exists():one_year(a.work,a.out,cfg,yr,cache)
    with threadpool_limits(limits=1):score(a.work,a.out)
    write_json(a.out/"complete.json",dict(status="PRE2023_POST_HOC_BUDGET_CURVE",folds=[sha256(a.out/str(y)/"receipt.json") for y in range(2018,2023)],protocol=sha256(protocol)))


if __name__=="__main__":main()
