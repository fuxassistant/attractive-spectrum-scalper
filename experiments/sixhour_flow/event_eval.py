"""Sequential high-cadence accounts and same-origin/size/clock sign controls."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from .features import OUT
from .models import partition
from .event_models import read,TIERS
from .evaluate import ledger,weeks,metrics
from .attribution import interval


def hash_coin(t,salt=41):
    x=t.astype("uint64")^np.uint64(salt)
    x^=x>>np.uint64(30)
    x*=np.uint64(0xbf58476d1ce4e5b9)
    x^=x>>np.uint64(27)
    x*=np.uint64(0x94d049bb133111eb)
    x^=x>>np.uint64(31)
    return (x%2).astype(bool)


def expand(d,tr,meta):
    rows=[]; weekly=[]
    for split,part in d.groupby("split"):
        tx=tr[tr.split==split]
        w=weeks(part)
        v=w.net.dropna().to_numpy()
        remain=np.array([np.median(np.delete(v,i)) for i in range(len(v))]) if len(v)>1 else np.array([np.nan])
        row=metrics(part,tx)
        row.update(q25_count=part.known_trades.quantile(.25),median_count=part.known_trades.median(),
                   q75_count=part.known_trades.quantile(.75),max_count=part.known_trades.max(),
                   worst_date=part.loc[part.net.idxmin(),"date"] if part.net.notna().any() else None,
                   worst_wk=w.net.idxmin() if len(v) else None,loo_median_min=remain.min(),loo_median_max=remain.max(),
                   known_week_sum=v.sum(),day_without_entries=(part.attempts==0).sum())
        rows.append(dict(meta,split=split,**row))
        weekly.append(w.reset_index().assign(split=split,**meta))
    return rows,weekly


def scored(f,withside,arm,lat,rank,days,lock=False):
    table=f[["date","decision_ns","uid"]].copy()
    p=f"y_with_{arm}_{lat}_"
    q=f"y_against_{arm}_{lat}_"
    table["pay"]=np.where(withside,f[p+"cash"],f[q+"cash"])
    table["end"]=np.where(withside,f[p+"end"],f[q+"end"])
    if lock:
        # All controls wait for the ex-ante event clock plus the largest tested lag.
        # An interrupted horizon on either side stops *all* comparators when realized.
        unsupported=(f[p+"cash"].isna()|f[q+"cash"].isna()).to_numpy()
        table["pay"]=table.pay.mask(unsupported)
        table["end"]=np.maximum(f.y_deadline,f.decision_ns+350_000_000)+350_000_000
    d,tr=ledger(table,rank,"pay","end",days)
    d["split"]=d.date.map(partition); tr["split"]=tr.date.map(partition)
    return d,tr


def forecast(f,model,fit):
    rows=[]
    for tag,y in (("favourable",(f.y_with_fixed_100_status==1).astype(float).where(f.y_with_fixed_100_status>=0)),
                  ("adverse",(f.y_with_fixed_100_status==2).astype(float).where(f.y_with_fixed_100_status>=0)),
                  ("signed_cash",f.y_with_fixed_100_cash-f.y_against_fixed_100_cash)):
        if tag=="signed_cash":
            p=f[f"{model}_with_fixed_{fit}"]-f[f"{model}_against_fixed_{fit}"]
        else:
            p=f[f"{model}_{tag}_{fit}"].clip(0,1)
        for split in ("cal","test","sep"):
            keep=(f.split==split)&y.notna()&p.notna()
            x=p[keep];yy=y[keep]
            if tag=="signed_cash":
                loss=(yy-x).abs(); correct=(np.sign(yy)==np.sign(x)).mean()
            else:
                loss=(yy-x)**2;correct=np.nan
            rows.append(dict(model=model,fit=fit,target=tag,split=split,n=len(x),score=loss.mean(),
                             spearman=spearmanr(yy,x).statistic,accuracy=correct,mean_obs=yy.mean(),mean_pred=x.mean()))
    return rows


def run():
    f=read()
    f=f.merge(pd.read_parquet(OUT/"event_ridge.parquet"),on="uid",validate="one_to_one")
    f["split"]=f.date.map(partition)
    models={tier:("frozen","day","week") for tier in TIERS}
    tree_path=OUT/"event_trees.parquet"
    if tree_path.exists():
        f=f.merge(pd.read_parquet(tree_path),on="uid",validate="one_to_one")
        models.update({f"tree{tier}":("frozen","week") for tier in ("geometry","flow_null","full")})
    raw_tree=OUT/"event_raw_trees.parquet"
    if raw_tree.exists():
        f=f.merge(pd.read_parquet(raw_tree),on="uid",validate="one_to_one")
        models["rawtreefull"]=("frozen","week")
    days=sorted(f.date.unique())
    all_rows=[];weekly=[];detailed=[];deal_rows=[];scores=[]
    ts=f.decision_ns.to_numpy()
    coin=hash_coin(ts)
    for model,fits in models.items():
        for fit in fits:
            scores.extend(forecast(f,model,fit))
            for arm in ("fixed","runner"):
                a=f[f"{model}_with_{arm}_{fit}"].to_numpy()
                b=f[f"{model}_against_{arm}_{fit}"].to_numpy()
                side=a>=b
                rank=np.maximum(a,b)
                for lat in (0,100,350):
                    meta=dict(model=model,fit=fit,arm=arm,lat=lat,control="forecast")
                    d,tr=scored(f,side,arm,lat,rank,days)
                    rr,ww=expand(d,tr,meta)
                    all_rows.extend(rr); weekly.extend(ww)
                    if lat==100:
                        detailed.append(d.assign(**meta))
                        deal_rows.append(tr.assign(**meta))
                if (model not in ("full","treefull") or fit=="frozen"): continue
                # Exact frozen opportunities, side counterfactuals at matching activity.
                matched={"selected":side,"mirror":~side,"continue":np.ones(len(side),bool),"fade":np.zeros(len(side),bool),
                         **{f"coin{i:02}":hash_coin(ts,41+53*i) for i in range(12)}}
                for control,vector in matched.items():
                    meta=dict(model=model,fit=fit,arm=arm,lat=100,control="same_"+control)
                    d,tr=scored(f,vector,arm,100,rank,days,lock=True)
                    rr,ww=expand(d,tr,meta);all_rows.extend(rr);weekly.extend(ww)
    for arm in ("fixed","runner"):
        for side,label in ((np.ones(len(f),bool),"always_continue"),(np.zeros(len(f),bool),"always_fade"),(coin,"always_coin")):
            meta=dict(model="mechanical",fit="fixed",arm=arm,lat=100,control=label)
            d,tr=scored(f,side,arm,100,np.ones(len(f)),days)
            rr,ww=expand(d,tr,meta);all_rows.extend(rr);weekly.extend(ww)
            detailed.append(d.assign(**meta))
    pd.DataFrame(all_rows).to_csv(OUT/"event_accounts.csv",index=False)
    pd.concat(weekly,ignore_index=True).to_csv(OUT/"event_weeks.csv",index=False)
    pd.concat(detailed,ignore_index=True).to_parquet(OUT/"event_daily.parquet",index=False)
    pd.concat([d for d in deal_rows if len(d)],ignore_index=True).to_parquet(OUT/"event_deals.parquet",index=False)
    pd.DataFrame(scores).to_csv(OUT/"event_scores.csv",index=False)


if __name__=="__main__":
    run()
