"""Pair forecasts on identical rows, match range/distance, and compare timing at equal counts."""
import numpy as np
import pandas as pd
from .features import OUT
from .models import TRAIN_END,partition


def interval(values,seed=778):
    v=np.asarray(values,dtype="float64")
    v=v[np.isfinite(v)]
    if len(v)<2: return np.nan,np.nan,np.nan,np.nan
    rng=np.random.default_rng(seed)
    boot=rng.choice(v,(4000,len(v)),replace=True).mean(axis=1)
    leave=(v.sum()-v)/(len(v)-1)
    return *np.quantile(boot,[.025,.975]),leave.min(),leave.max()


def pred_loss(y,p,target):
    if target in ("reached","first"): return (y-p.clip(0,1))**2
    if target in ("room","loss"): y=np.log1p(y)
    return (y-p).abs()


def cross(f,g,split,name):
    e=f[f.split==split].copy()
    out=[]
    cols={"reached":"reached","first":"target_first","cash":"pay"}
    if name.startswith("grid"): cols.update(room="room",loss="mae")
    for tag,col in cols.items():
        for base,rich in (("geometry","renko"),("geometry","flow"),("geometry","both"),("renko","both"),("both","signed")):
            l=pred_loss(e[col],e[f"{base}_{tag}_day"],tag)
            r=pred_loss(e[col],e[f"{rich}_{tag}_day"],tag)
            dif=l-r
            block=dif.groupby(e.week).mean().dropna()
            lo,hi,loo_min,loo_max=interval(block)
            out.append(dict(panel=name,split=split,target=tag,base=base,rich=rich,obs=dif.count(),
                            n_weeks=len(block),mean_week_gain=block.mean(),lo=lo,hi=hi,loo_min=loo_min,loo_max=loo_max))
    return out


def cuts(series,train,qs):
    bins=np.unique(np.quantile(series[train].dropna(),qs))
    return np.where(series.notna(),np.searchsorted(bins,series,side="right"),-1)


def matched_profile(g,name):
    if name=="return": return []
    train=g.date<TRAIN_END
    features=["f120_volume","f120_eff","f120_impact","f120_zone_share","f120_zone_effort",
              "f120_spread","f120_spread_churn","f120_flips","f120_flow","f120_volume_per_brick100"]
    controls=[]
    for key in ("g_reward","g_risk","g_range60","g_hour"):
        c="c_"+key; g[c]=cuts(g[key],train,[1/3,2/3]); controls.append(c)
    controls.append("side")
    result=[]
    for feat in features:
        g["q"]=cuts(g[feat],train,[1/3,2/3])
        for split in ("cal","test","sep"):
            rows=g[(g.split==split)&(g.q.isin([0,2]))]
            for tag in ("reached","target_first","pay","room","mae"):
                val=rows.groupby([*controls,"q"])[tag].agg(["mean","count"]).unstack("q")
                if ("mean",0) not in val or ("mean",2) not in val:continue
                v=val["mean"][2]-val["mean"][0]
                n=val["count"].min(axis=1,skipna=False)
                ok=(n>=3)&v.notna()
                result.append(dict(panel=name,split=split,feature=feat,target=tag,matched_weight=n[ok].sum(),
                                   strata=ok.sum(),high_minus_low=np.average(v[ok],weights=n[ok]) if ok.sum() else np.nan))
    return result


def equal_count_timing(f,name):
    deals=pd.read_parquet(OUT/"deals.parquet")
    actual=deals[(deals.panel==name)&(deals.arm=="base")&(deals.tier=="both")&(deals.fit=="day")]
    result=[]
    rng=np.random.default_rng(45279)
    for split in ("cal","test","sep"):
        sel=actual[actual.split==split]
        pool=f[(f.split==split)&(f.pay.notna())]
        known=sel[sel.cash.notna()].merge(f[["uid","hour"]],on="uid",validate="many_to_one")
        # Resample within the same UTC date and 3-hour bin at equal opportunity count.
        # Shadow cash only: future daily counts are descriptive matching, never an admission rule.
        samples=np.zeros(400)
        available=pool.groupby(["date","hour"]).pay
        for key,part in known.groupby(["date","hour"]):
            v=available.get_group(key).to_numpy()
            samples+=rng.choice(v,(400,len(part)),replace=True).sum(axis=1)
        result.append(dict(panel=name,split=split,known=len(known),unknown=int(sel.cash.isna().sum()),
                           observed=known.cash.sum(),sim_median=np.median(samples),
                           sim_lo=np.quantile(samples,.025),sim_hi=np.quantile(samples,.975),
                           percentile=np.mean(samples<known.cash.sum())))
    return result


def run():
    pairs=[]; profiles=[]; timing=[]
    for name in ("grid9","grid60","return"):
        pred=pd.read_parquet(OUT/(name+"_predictions.parquet"))
        pred["week"]=pd.to_datetime(pred.date).dt.to_period("W").astype(str)
        pred["hour"]=pd.to_datetime(pred.decision_ns,utc=True).dt.hour//3
        raw=pd.read_parquet(OUT/(name+".parquet"))
        raw["split"]=raw.date.map(partition)
        for split in ("cal","test","sep"):
            pairs.extend(cross(pred,raw,split,name))
        profiles.extend(matched_profile(raw,name))
        timing.extend(equal_count_timing(pred,name))
    pd.DataFrame(pairs).to_csv(OUT/"paired_prediction.csv",index=False)
    pd.DataFrame(profiles).to_csv(OUT/"distance_matched_features.csv",index=False)
    pd.DataFrame(timing).to_csv(OUT/"equal_count_shadow.csv",index=False)


if __name__=="__main__":
    run()
