"""Audit the original GRU's first-zone head, and price a bounded second tranche on its trades."""
import argparse
from datetime import datetime,timezone
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .legacy import RESULT,SCRATCH
from .legacy_gc import upstream
from .weekly import scores


def forecasts(key):
    import torch
    from poi_strategy.learner import ActionValue,embeddings
    out=RESULT/key
    src=SCRATCH/key
    data=upstream(key)
    fields=data.manifest["feature_names"]
    norm=json.loads((src/"normalizer.json").read_text())
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model=ActionValue(fields,range(len(fields)),data.manifest["ordered_visit_features"],
            np.array(norm["mean"],np.float32),np.array(norm["std"],np.float32)).to(device).eval()
    rec=[]
    for folder in sorted((src/"weeks").iterdir()):
        if not folder.is_dir():
            continue
        z=pd.read_parquet(folder/"enriched_adaptive_decisions.parquet",columns=[
            "available_ms","position","previous_position","equity_before","predicted_advantage",
            "intended_position","fill_price","fill_ms","phase"])
        ids=data.time.searchsorted(z.available_ms.to_numpy())
        assert np.array_equal(data.time[ids],z.available_ms.to_numpy())
        model.load_state_dict(torch.load(folder/"adaptive.pt",weights_only=True,map_location=device))
        enc=embeddings(model,data,ids)
        with torch.no_grad():
            e=torch.as_tensor(enc,device=device)
            p=torch.as_tensor(z.previous_position.to_numpy(),device=device)
            eq=torch.as_tensor(z.equity_before.to_numpy(),dtype=torch.float32,device=device)
            q=model.account_q(e,p,eq,10000.).cpu().numpy()
            route=model.route_head(e).softmax(1)[:,1].cpu().numpy()
        idx=np.arange(len(z))
        check=q[idx,z.intended_position.to_numpy(int)+1]-q[idx,z.previous_position.to_numpy(int)+1]
        assert np.max(abs(check-z.predicted_advantage))<.02
        z["q_hold_flat_usd"]=(q[idx,z.previous_position.to_numpy(int)+1]-q[:,1])*z.equity_before/10000.
        z["q_long"]=q[:,2];z["q_flat"]=q[:,1];z["q_short"]=q[:,0]
        z["route_up"]=route
        z["target"]=data.route_label[ids]
        z["target_reason"]=data.route_reason[ids]
        z["target_known"]=data.route_known[ids]
        z["close"]=data.close[ids];z["atr"]=data.atr[ids]
        for side in ("above","below"):
            z[side]=data.X[ids,fields.index("poi_"+side+"_distance_atr")]*z.atr
        z["week"]=folder.name
        rec.append(z)
    f=pd.concat(rec,ignore_index=True)
    f.to_parquet(out/"value_forecasts.parquet",index=False)
    return f


def route_skill(f,out):
    values=[]
    f=f[f.phase>0].copy()
    f["year"]=pd.to_datetime(f.available_ms,unit="ms").dt.year
    f["geometry"]=f.below/(f.above+f.below)
    for scope,g in [("all",f)]+list(f.groupby("year"))+[(f"phase_{k}",h) for k,h in f.groupby("phase")]:
        ok=g.target.isin([-1,1])&g.geometry.notna()
        a=g.loc[ok]
        y=a.target.eq(1).to_numpy()
        for method,v in (("geometry",a.geometry.to_numpy()),("auxiliary",a.route_up.to_numpy())):
            p=np.clip(v,.000001,.999999)
            values.append(dict(period=scope,method=method,all_decisions=len(g),resolved=len(a),
                actual_up=y.mean(),brier=np.mean((p-y)**2),auc=roc_auc_score(y,p),
                correct_side=np.mean((p>.5)==y),mean_prediction=p.mean(),
                calibration_high=y[p>=np.quantile(p,.75)].mean(),calibration_low=y[p<=np.quantile(p,.25)].mean()))
    pd.DataFrame(values).to_csv(out/"route_head_scores.csv",index=False)


def tranches(f,out,fee):
    dates=pd.DatetimeIndex(pd.to_datetime(f.available_ms,unit="ms").dt.normalize().unique())
    t=f.available_ms.to_numpy();fill_time=f.fill_ms.to_numpy()
    fill=f.fill_price.to_numpy();close=f.close.to_numpy()
    reserve=.5
    cf=.225
    changes=np.flatnonzero(f.position.to_numpy()!=f.previous_position.to_numpy())
    rec=[]
    for i,j in zip(changes[:-1],changes[1:]):
        direction=int(f.position.iat[i])
        if not direction:
            continue
        base=direction*(fill[j]-fill[i])-2*cf
        atr=f.atr.iat[i]
        ahead=f.above.iat[i] if direction>0 else f.below.iat[i]
        candidates=np.arange(i+1,j)
        # The virtual parent supplies the actual exit instruction. Eligibility
        # for an additional tranche is assessed from that clock's visible state.
        path=direction*(close[candidates]-fill[i])
        strength=f.q_hold_flat_usd.to_numpy()[candidates]>.225
        possible=(fill_time[candidates]==t[candidates]) & (fill_time[candidates]<fill_time[j])
        day=pd.Timestamp(fill_time[j],unit="ms").normalize()
        start=pd.Timestamp(fill_time[i],unit="ms").normalize()
        for tag,gate in (("reserve",np.zeros(len(path),bool)),("adverse",-path>=atr),
                         ("adverse_value",(-path>=atr)&strength),("progress",path>=atr),
                         ("progress_value",(path>=atr)&strength),("past_level",(path>=ahead)&strength)):
            loc=np.flatnonzero(gate&possible)
            # One extra order per complete initial campaign.
            extra=0.
            extra_minutes=0.
            if len(loc):
                k=candidates[loc[0]]
                extra=(1-reserve)*(direction*(fill[j]-fill[k])-2*cf)
                extra_minutes=(fill_time[j]-fill_time[k])/60000.*(1-reserve)
            rec.append(dict(day=day,start_day=start,policy=tag,net=reserve*base+extra,base=reserve*base,extra=extra,
                            added=bool(len(loc)),minutes=reserve*(fill_time[j]-fill_time[i])/60000.+extra_minutes))
        for tag,fraction in (("upfront075",.75),("upfront1",1.)):
            rec.append(dict(day=day,start_day=start,policy=tag,net=fraction*base,base=fraction*base,extra=0.,
                            added=False,minutes=fraction*(fill_time[j]-fill_time[i])/60000.))
    ledger=pd.DataFrame(rec)
    full=ledger[ledger.policy=="upfront1"]
    audit=json.loads((out/"account_audit.json").read_text())["policies"]["enriched_adaptive"]
    assert len(full)==audit["closed_trades"]
    assert abs(full.net.sum()+2*(cf-fee)*len(full)-audit["closed_trade_pnl"])<1e-5
    ledger.to_parquet(out/"tranche_ledger.parquet",index=False)
    rows=[]
    for name,data in ledger.groupby("policy"):
        cash=data.groupby("day").net.sum().reindex(dates,fill_value=0)
        orders=data.groupby("start_day").size().reindex(dates,fill_value=0)
        for split,period in (("all",dates),("2025",dates[dates.year==2025]),("2026",dates[dates.year==2026])):
            sub=data[data.day.isin(period)]
            rows.append(dict(policy=name,year=split,admitted_adds=sub.added.sum(),incremental=sub.extra.sum(),
                worst_campaign=sub.net.min(),oz_minutes=sub.minutes.sum(),**scores(cash.loc[period],orders.loc[period])))
    pd.DataFrame(rows).to_csv(out/"tranche_scores.csv",index=False)


def run(key,fee):
    out=RESULT/key
    if (out/"tranche_scores.csv").exists():
        return
    upstream(key)
    p=out/"value_forecasts.parquet"
    f=pd.read_parquet(p) if p.is_file() else forecasts(key)
    route_skill(f,out)
    tranches(f,out,fee)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--until",required=True)
    due=datetime.fromisoformat(p.parse_args().until)
    for key,fee in (("seed31_oneway0.1",.1),("seed31_oneway0.225",.225),("correctday_seed31_oneway0.225",.225)):
        while not (RESULT/key/"metrics.csv").is_file() and datetime.now(timezone.utc)<due:
            time.sleep(30)
        if datetime.now(timezone.utc)<due:
            run(key,fee)
