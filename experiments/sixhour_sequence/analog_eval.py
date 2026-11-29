"""Put each local prediction and its support-matched global control into one-position accounts."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .dataset import OUT,RES
from .mirror_eval import trade_row
from .robust_summary import adjacent_bootstrap


def run():
    preds=pd.read_parquet(OUT/"analog_predictions.parquet")
    f=pd.read_parquet(OUT/"mirror_paths.parquet").merge(pd.read_parquet(OUT/"mirror_first.parquet"),on="id",validate="one_to_one")
    cal=pd.read_csv(RES/"session_poi_profile/sessions.csv")[["day","split"]]
    ext=pd.read_parquet(RES/"sixhour_forward/inputs/origin_slots.parquet",columns=["day"]).drop_duplicates().assign(split="forward")
    dates=pd.concat([cal,ext],ignore_index=True)
    merged=preds.merge(f,on=["id","day","split"],validate="many_to_one")
    rows=[];quality=[];weekly=[]
    for (freq,source,split),g in merged.groupby(["freq","source","split"]):
        support=g.supported.to_numpy();keys=dict(freq=freq,source=source,split=split)
        z=g[support]
        distances=g.distance.dropna()
        q=dict(**keys,proposed=len(g),supported=len(z),typical_distance=distances.median() if len(distances) else np.nan,
               same_kind=g.same_kind.mean(),same_clock=g.same_clock.mean(),gap_goal=g.gap_goal.mean(),
               gap_minutes=g.gap_minutes.mean(),mean_days=g.distinct_days.mean())
        for head,target in [("first",z.physical_first.map({"toward":1.,"away":0.})),
                            ("visit",z.kind_inf.eq(1).astype(float).where(z.kind_inf.ge(0)))]:
            ok=target.notna();actual=target[ok]
            q[head+"_n"]=ok.sum()
            for tag in ["base","q"]:
                p=z.loc[ok,tag+"_"+head]
                q[head+"_"+tag+"_brier"]=np.mean((p-actual)**2)
                q[head+"_"+tag+"_auc"]=roc_auc_score(actual,p) if actual.nunique()==2 else np.nan
        quality.append(q)
        for cap in [4,8]:
            local=g[[f"q_toward{cap}",f"q_away{cap}"]].to_numpy()
            base=g[[f"base_toward{cap}",f"base_away{cap}"]].to_numpy()
            local_choice=np.where(local[:,0]>=local[:,1],1,-1)
            base_choice=np.where(base[:,0]>=base[:,1],1,-1)
            local_positive=local.max(1)>0;base_positive=base.max(1)>0
            local_action=np.where(local_positive,local_choice,0)
            base_action=np.where(base_positive,base_choice,0)
            rules=dict(local_strict=np.where(support,local_action,0),
                       global_strict=np.where(support,base_action,0),
                       global_direction_same_entries=np.where(support&local_positive,base_choice,0),
                       toward_same_entries=(support&local_positive).astype(int),
                       local_fallback=np.where(support,local_action,base_action))
            if source.startswith("random_"): rules={k:v for k,v in rules.items() if k=="local_strict"}
            for name,action in rules.items():
                st,w=trade_row(g,action,cap,dates[dates.split.eq(split)].day)
                row=dict(**keys,cap=cap,rule=name)
                rows.append(dict(**row,**st))
                if not source.startswith("random_") and name in ["local_strict","global_strict","global_direction_same_entries","toward_same_entries"]:
                    weekly.append(w.rename_axis("week").reset_index().assign(**row))
    a=pd.DataFrame(rows);w=pd.concat(weekly,ignore_index=True)
    a.to_csv(OUT/"analog_accounts.csv",index=False)
    w.to_csv(OUT/"analog_weekly.csv",index=False)
    pd.DataFrame(quality).to_csv(OUT/"analog_quality.csv",index=False)
    contrasts=[]
    for (freq,source,split,cap),z in w[w.full_calendar].groupby(["freq","source","split","cap"]):
        p=z.pivot(index="week",columns="rule",values="cash")
        for control in ["global_strict","global_direction_same_entries","toward_same_entries"]:
            v=p[["local_strict",control]].dropna().sort_index()
            idx=pd.to_datetime(v.index.astype(str).str.slice(0,10))
            contrasts.append(dict(freq=freq,source=source,split=split,cap=cap,control=control,**adjacent_bootstrap(v.to_numpy(),idx)))
    pd.DataFrame(contrasts).to_csv(OUT/"analog_paired.csv",index=False)
    random=a[a.source.str.startswith("random_")].groupby(["freq","split","cap"])
    summary=[]
    for (freq,split,cap),z in random:
        r=dict(freq=freq,split=split,cap=cap,draws=len(z))
        for col in ["median_week","known_sum","orders","away_orders","settled_days","settled_full_weeks"]:
            for q in [.05,.5,.95]:r[f"{col}_q{int(q*100)}"]=z[col].quantile(q)
        summary.append(r)
    pd.DataFrame(summary).to_csv(OUT/"analog_random_controls.csv",index=False)


if __name__=="__main__":run()
