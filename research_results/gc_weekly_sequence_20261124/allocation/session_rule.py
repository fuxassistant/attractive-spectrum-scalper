"""Can recent known session outcomes decide where to raise an entry threshold or invert?"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
RUN=HERE.parent
sys.path.insert(0,str(RUN/"evaluation"))
sys.path.insert(0,str(RUN/"anchor"))
import evaluate
import release


def data():
    z=pd.read_parquet(RUN/"evaluation/ledger.parquet")
    d=pd.read_parquet(RUN/"race/predictions.parquet",columns=["variant","origin_id","p_follow","fold_id"])
    z=z.merge(d[d.variant=="race_tree"].drop(columns="variant"),on="origin_id",validate="one_to_one")
    z=z[(z.p_follow>=.55)|(z.p_follow<=.45)].copy()
    z["act"]=np.where(z.p_follow>=.55,1,-1)
    z["forward"]=np.where(z.act==1,z.follow,z.opp)
    z["back"]=np.where(z.act==1,z.opp,z.follow)
    times=pd.to_datetime(z.signal_ns,utc=True,unit="ns")
    london=times.dt.tz_convert("Europe/London").dt.hour
    ny=times.dt.tz_convert("America/New_York").dt.hour
    z["phase"]=np.select([ny.eq(8),ny.eq(16),london.eq(8)],
                          ["NY open","NY close","London open"],z.session_bucket)
    z["vwap"]=np.where(z.o_day_vwap_dist.isna(),-1,z.o_day_vwap_dist.ge(0).astype(int))
    assert len(z)==2500
    return z.sort_values(["signal_ns","priority","origin_id"]).reset_index(drop=True)


def allocate(d):
    for rule in ["original","clock_threshold","clock_flip","context_threshold","context_flip"]:
        d[rule]=d.act
    history=[]
    for j in range(4,44):
        now=d[d.fold_id==j]
        if now.empty:continue
        past=d[d.fold_id.between(max(0,j-8),j-1)&d.exit_ns.ge(0)&d.exit_ns.lt(now.signal_ns.min())].copy()
        if past.empty:continue
        for name,keys in [("clock",["phase"]),("context",["phase","base","act","vwap"])]:
            f=np.zeros(len(now));r=np.zeros(len(now))
            n=np.zeros(len(now))
            # Only mature counterfactual fills, including on formerly skipped proposals.
            for k in range(1,len(keys)+1):
                groups=past.groupby(keys[:k],dropna=False).agg(n=("forward","count"),sf=("forward","sum"),sr=("back","sum"))
                ref=now[keys[:k]].merge(groups.reset_index(),on=keys[:k],how="left",sort=False)
                n=ref.n.fillna(0).to_numpy()
                f=(ref.sf.fillna(0).to_numpy()+40*f)/(40+n)
                r=(ref.sr.fillna(0).to_numpy()+40*r)/(40+n)
            support=n>=12
            stricter=support&(f<0)&((now.p_follow-.5).abs().to_numpy()<.075)
            invert=support&(r>0)&(r>f)
            d.loc[now.index,name+"_threshold"]=np.where(stricter,0,now.act)
            d.loc[now.index,name+"_flip"]=np.where(invert,-now.act,now.act)
            history.append(dict(fold=j,scope=name,past=len(past),n=len(now),eligible=support.sum(),
                                tightened=stricter.sum(),inverted=invert.sum()))
    pd.DataFrame(history).to_csv(HERE/"session_history.csv",index=False)
    return d


def totals(d,a):
    selected=release.queue(d.signal_ns.to_numpy(),d.exit_ns.to_numpy(),a)
    k=d.loc[selected].copy()
    k["cash"]=np.where(a[selected]==1,k.follow,k.opp)
    week=k.groupby("fold_id").cash.sum().reindex(range(44),fill_value=0.)
    return week,k


def main():
    d=allocate(data())
    out=[];phases=[]
    baseline,_=totals(d,d.act.to_numpy())
    assert np.isclose(baseline.sum(),82.5)
    for name in ["original","clock_threshold","clock_flip","context_threshold","context_flip"]:
        a=d[name].to_numpy()
        w,k=totals(d,a)
        lo,hi=evaluate.ci(w-baseline)
        cl,ch=evaluate.ci(w)
        out.append(dict(rule=name,proposed=np.count_nonzero(a),filled=len(k),known=k.cash.count(),
            net=w.sum(),diff=(w-baseline).sum(),diff_lo=lo,diff_hi=hi,lo=cl,hi=ch,exbest=w.sum()-w.max(),
            dd=evaluate.max_dd(k.cash.dropna().to_numpy())))
        phases.append(k.groupby("phase").agg(filled=("origin_id","size"),known=("cash","count"),
                       money=("cash","sum")).reset_index().assign(rule=name))
    pd.DataFrame(out).to_csv(HERE/"session_outcomes.csv",index=False)
    pd.concat(phases).to_csv(HERE/"session_phases.csv",index=False)


if __name__=="__main__":main()
