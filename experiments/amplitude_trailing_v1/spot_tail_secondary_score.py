"""Evaluate only the two pre-registered secondary tail vetoes after the three-year seal."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .build import sha256,write_json
from .spot_learn import read_year
from .spot_tail_secondary_freeze import MODELS,PROTOCOL
from .spot_trend_review import interval


def verified_choices(freeze,source):
    seal=source/"all_years_sealed.json";doc=json.loads(seal.read_text());model=json.loads((freeze/"freeze.json").read_text())
    if doc["freeze"]!=sha256(freeze/"freeze.json") or doc["protocol"]!=sha256(PROTOCOL) or doc["protocol"]!=model["protocol"]:raise ValueError("Freeze and three-year seal mismatch")
    years=[d["year"] for d in doc["years"]]
    if years!=[2023,2024,2025]:raise ValueError("Only a complete 2023–25 seal opens outcomes")
    choices={}
    for rec in doc["years"]:
        path=source/(str(rec["year"])+".parquet")
        if sha256(path)!=rec["decisions"]:raise ValueError("Decision hashes must all verify before any outcome is opened")
        choices[rec["year"]]=pd.read_parquet(path)
    return choices,doc,model


def attach_results(path,year,decisions):
    minute,x,outcomes,meta=read_year(path,year,"apply")
    if meta["fee"]!=.50:raise ValueError("Secondary study has only the frozen .50 cost")
    idx=np.searchsorted(minute,decisions.minute.to_numpy());a=decisions.action.to_numpy(int)
    if not np.array_equal(minute[idx],decisions.minute):raise ValueError("Sealed decisions left their source slot")
    r=outcomes.reshape(len(minute),108,-1)[idx,a];del outcomes,x
    status=r[:,0];fill=status==1;known_direction=np.isfinite(r[:,4]);side=decisions.side.to_numpy()
    if not np.isin(status,[1,2]).all() or not np.array_equal(side[known_direction],r[known_direction,6]):raise ValueError("Observed order direction unsupported by release tape")
    if not np.array_equal((decisions.event-decisions.minute).to_numpy()[known_direction],r[known_direction,4]):raise ValueError("Unexpected admission time")
    f=decisions.copy();f["ok"]=fill;f["net"]=np.where(fill,r[:,1]-.5,np.nan);f["mae"]=np.where(fill,r[:,2],np.nan)
    R=f.risk.to_numpy();f["strict"]=fill&(f.net>=.5*R)&(f.mae<=.75*R)&(r[:,3]<=R)
    f["favorable"]=fill&(f.net>0)&(f.mae<=1.5*R)&(r[:,3]<=2*R);f["day"]=f.minute//1440
    return f


def economic(g,weights):
    net=g.net.to_numpy(float);R=g.risk.to_numpy(float);T=np.maximum(1.,1.5*R);w=weights
    selected=net[w>0];chosen=w.sum();loss=net<=-T;win=net>=T
    return dict(eligible=len(g),retained=chosen,skipped=len(g)-chosen,net=w@net,net_per_trade=w@net/chosen,
          deep_loss=w@loss,loss_per_1000=1000*(w@loss)/chosen,large_win=w@win,positive_value=w@np.maximum(net,0),
          negative_value=w@np.minimum(net,0),excess_loss=w@np.maximum(-net-T,0),mae_tail=w@(g.mae.to_numpy()>=T),
          worst5_mean=selected[selected<=np.quantile(selected,.05)].mean(),strict=w@g.strict,favorable=w@g.favorable)


def score(f,model,out):
    rows=[];cal=[];metrics=[];paired=[];ledger=[];transfer=[]
    near=f[f.near_wall].copy();near["common"]=near.complete&near.groupby(["year","group"]).ok.transform("sum").eq(5)
    for y,g in [(0,near)]+list(near.groupby("year")):
        known=g[g.ok];threshold=np.maximum(1.,1.5*known.risk.to_numpy());obs=known.net.to_numpy()<=-threshold
        for k in ("width","atr10","risk"):
            ref=model["calibration_range"][k];u=float(ref["0.99"])
            transfer.append(dict(year=y,feature=k,cal_2022_q99=u,test_q50=g[k].median(),test_q99=g[k].quantile(.99),share_above_2022_q99=(g[k]>u).mean()))
        for name in MODELS:
            p=known[name+"_p"].to_numpy();bound=np.unique(np.quantile(p,np.arange(.1,1.,.1)));bins=np.searchsorted(bound,p,"right");ece=0.
            for b in np.unique(bins):
                mask=bins==b;observed=obs[mask].mean();pred=p[mask].mean();ece+=abs(observed-pred)*mask.mean()
                cal.append(dict(year=y,family=name,decile=int(b)+1,n=int(mask.sum()),pred=pred,observed=observed))
            metrics.append(dict(year=y,family=name,gates=len(g),known=len(known),unknown=len(g)-len(known),observed=obs.mean(),predicted=p.mean(),
                brier=np.mean((obs-p)**2),auc=roc_auc_score(obs,p),decile_ece=ece))
        for ph,z in g[g.common].groupby("phase"):
            n=len(z);net=z.net.to_numpy();dd=z.day.to_numpy();weeks=(dd+3)//7;T=np.maximum(1.,1.5*z.risk.to_numpy());bad=net<=-T;win=net>=T
            arms={name:1.-z[name+"_veto"].to_numpy(float) for name in MODELS};arms["uniform"]=np.full(n,.8);arms["unfiltered"]=np.ones(n)
            for name,w in arms.items():
                rec=economic(z,w);rec.update(year=y,phase=int(ph),policy=name);rows.append(rec)
                if name not in MODELS:continue
                for ref in (("uniform","geometry") if name=="full" else ("uniform",)):
                    d=w-arms[ref];row=dict(year=y,phase=ph,policy=name,reference=ref)
                    values=dict(cash=d*net,deep_losses_prevented=-d*bad,large_wins_missed=-d*win,
                        positive_net_missed=-d*np.maximum(net,0),absolute_negative_net_saved=d*np.minimum(net,0),
                        excess_loss_saved=-d*np.maximum(-net-T,0),mae_tails_avoided=-d*(z.mae.to_numpy()>=T))
                    for name2,val in values.items():
                        row[name2],row[name2+"_lo"],row[name2+"_hi"]=interval(val,dd)
                        if y==0 and name2 in ("cash","deep_losses_prevented"):
                            _,row[name2+"_weekly_lo"],row[name2+"_weekly_hi"]=interval(val,weeks)
                            ag=pd.Series(val,index=dd).groupby(level=0).sum().to_numpy();row[name2+"_excluding_2_best_days"]=np.sort(ag)[:-2].sum()
                    paired.append(row)
    for (yr,ph),g in f.groupby(["year","phase"]):
        live=g.near_wall.to_numpy();ok=g.ok.to_numpy();common=near.loc[near.year.eq(yr)&near.phase.eq(ph),"common"].sum()
        for n in MODELS:
            v=g[n+"_veto"].to_numpy(bool)
            if (v&~live).any():raise ValueError("Cannot change a non-wall trade")
            ledger.append(dict(year=yr,phase=ph,policy=n,original_orders=len(g),original_unknown=int((~ok).sum()),
                 near=int(live.sum()),near_unknown=int((live&~ok).sum()),full_quota_slots=int(g.complete.sum()),common_slots=int(common),
                 all_skips=int(v.sum()),unknown_skipped=int((v&~ok).sum()),retained_known=int((~v&ok).sum()),retained_unknown=int((~v&~ok).sum()),
                 total_known_unfiltered=g.net.sum(),total_known_policy=g.loc[~v,"net"].sum()))
    for n,items in (("economic",rows),("paired_differences",paired),("risk_scores",metrics),("risk_reliability",cal),("coverage",ledger),("transfer",transfer)):
        pd.DataFrame(items).to_csv(out/(n+".csv"),index=False)


def main():
    p=argparse.ArgumentParser()
    for s in ("frozen","decisions","tapes","out"):p.add_argument(s,type=Path)
    a=p.parse_args();choices,sel,model=verified_choices(a.frozen,a.decisions)
    a.out.mkdir(parents=True,exist_ok=False);source=json.loads((a.tapes/"complete.json").read_text());records=[]
    for y,df in choices.items():
        if sha256(a.tapes/(str(y)+".npz"))!=source[str(y)]:raise ValueError("Changed source tape")
        records.append(attach_results(a.tapes,y,df))
    f=pd.concat(records,ignore_index=True);f.to_parquet(a.out/"evaluated_orders.parquet",compression="zstd",index=False);score(f,model,a.out)
    write_json(a.out/"complete.json",dict(status="SECONDARY_ALREADY_STUDIED_MARKET_FIXED_2023_25_RISK_TEST",seal=sha256(a.decisions/"all_years_sealed.json"),
      tape=sha256(a.tapes/"complete.json"),orders=sha256(a.out/"evaluated_orders.parquet"),code=sha256(Path(__file__))))


if __name__=="__main__":main()
