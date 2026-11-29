"""Split directional reach, tail contributions, and action deltas on identical live states."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from .accounts import period
from .inputs import OUT
from .learn import KEY, read_frames, selected_values


def describe(dest):
    p=pd.read_parquet(dest/"decisions.parquet")
    x=read_frames("entries",dest)
    y=read_frames("paths",dest)
    s=read_frames("states",dest)
    df=p.merge(y.drop(columns="stage"),on=KEY,validate="one_to_one")
    df=df.merge(x[KEY+["trend180","trend60","range60","prev_edge","prev_range","prev_coverage","spread",
                       "poi_ahead","poi_behind","wide","wiggle_eff"]],on=KEY,validate="one_to_one")
    df["period"]=df.day.map(period)
    q=df[df.relative.eq(1)].copy()
    q["regime"]=np.select([q.prev_edge.ge(0),q.range60.le(1),q.trend60.lt(0),q.trend180.gt(0)&q.trend60.gt(0)],
                          ["beyond_previous_extreme","range60_le_1","short_term_countermove","aligned_trend"],default="other")
    scopes=q.groupby(["period","regime"]).agg(n=("id","size"),known=("small_cash","count"),
                 small_per_offer=("small_cash","mean"),runner_per_offer=("trail_cash","mean"),
                 wide_time_fraction=("wide","mean"))
    scopes.to_csv(dest/"regimes.csv")
    outcomes=[]
    by_day=[]
    for tier,g in q.groupby("period"):
        if tier=="development":
            continue
        opp=df[df.period.eq(tier)&df.relative.eq(-1)].set_index("id").loc[g.id]
        for arm in ["tight60","tight","wide60","small","tiny","large"]:
            follow=g[arm+"_reason"].to_numpy()
            fade=opp[arm+"_reason"].to_numpy()
            known=(follow!=0)&(fade!=0)
            won,rev=follow[known]==1,fade[known]==1
            outcomes.append(dict(period=tier,arm=arm,offered=len(g),both_known=known.sum(),
                                 follow_hit=won.mean(),opposite_hit=rev.mean(),either=(won|rev).mean(),
                                 both=(won&rev).mean(),neither=(~(won|rev)).mean(),
                                 follow_cash=g.loc[known,arm+"_cash"].mean()))
        for stage,arms in [(1,["small","floor","trail"]),(-1,["small","close","trail","flip","add"])]:
            st=g[g.stage.eq(stage)].copy()
            trained=selected_values(st,st.full_act.to_numpy(),"cash")
            st["managed_cash"]=trained
            for arm in [*arms,"managed"]:
                ok=st.small_cash.notna()&st[arm+"_cash"].notna()
                if not ok.any():
                    continue
                actual=st.loc[ok,arm+"_cash"]
                delta=actual-st.loc[ok,"small_cash"]
                daily=st.loc[ok,["day"]].assign(delta=delta).groupby("day").delta.mean()
                by_day.append(dict(period=tier,stage=stage,arm=arm,n=len(actual),mean_cash=actual.mean(),
                                   avg_small=st.loc[ok,"small_cash"].mean(),mean_improvement=delta.mean(),
                                   better=delta.gt(0).mean(),worse=delta.lt(0).mean(),
                                   positive_delta_days=(daily>1e-9).sum(),days=len(daily)))
    pd.DataFrame(outcomes).to_csv(dest/"directional_reach.csv",index=False)
    pd.DataFrame(by_day).to_csv(dest/"paired_states.csv",index=False)
    predictions=[]
    g0=q[q.day.between("2026-07-01","2026-07-31") & q.signal_ok]
    limits=np.quantile(g0.p_either,[1/3,2/3])
    for tier,g in q[q.period.ne("development") & q.signal_ok & q.either.notna()].groupby("period"):
        for group,part in [("all",g)]+[(str(k),z) for k,z in g.groupby(np.searchsorted(limits,g.p_either))]:
            actual=part.either.astype(float)
            predictions.append(dict(period=tier,group=group,n=len(part),actual=actual.mean(),
                                    predicted=part.p_either.mean(),small_per_offer=part.small_cash.mean(),
                                    auc=roc_auc_score(actual,part.p_either) if actual.nunique()>1 else np.nan,
                                    brier=brier_score_loss(actual,part.p_either)))
    pd.DataFrame(predictions).to_csv(dest/"reach_calibration.csv",index=False)
    clock=[]
    for tier,g in df[df.period.ne("development")].groupby("period"):
        sides=g.pivot(index="id",columns="relative",values=["wide60_cash","small_cash"]).dropna()
        fast=np.sign(sides["wide60_cash"][1]-sides["wide60_cash"][-1])
        slow=np.sign(sides["small_cash"][1]-sides["small_cash"][-1])
        strict=fast.ne(0)&slow.ne(0)
        clock.append(dict(period=tier,known=len(sides),distinct=strict.sum(),
                          best_side_changes=int(((fast!=slow)&strict).sum())))
    pd.DataFrame(clock).to_csv(dest/"side_by_timeout.csv",index=False)
    # Whole-date account comparisons: only dates fully known for both policies.
    daily=pd.read_csv(dest/"daily.csv")
    rng=np.random.default_rng(511)
    contrasts=[]
    for (tier,name),g in daily.groupby(["period","policy"]):
        for control in ["small","wait"]:
            base=daily[daily.period.eq(tier)&daily.policy.eq(control)]
            paired=g.merge(base,on="day",suffixes=("","_base"))
            paired=paired[(paired.unknown==0)&(paired.unknown_base==0)]
            if paired.empty:
                continue
            delta=(paired.net_known-paired.net_known_base).to_numpy()
            draws=rng.choice(delta,(2000,len(delta))).mean(axis=1)
            contrasts.append(dict(period=tier,policy=name,control=control,complete_days=len(delta),
                                  cash=paired.net_known.sum(),base=paired.net_known_base.sum(),
                                  daily_delta=delta.mean(),lo=np.quantile(draws,.025),hi=np.quantile(draws,.975)))
    pd.DataFrame(contrasts).to_csv(dest/"complete_pairs.csv",index=False)
    counts=dict(offers=len(q),days=q.day.nunique(),train_offers=int(q.day.lt("2026-07-01").sum()),
                cal_offers=int(q.day.between("2026-07-01","2026-07-31").sum()),
                stage_rows=len(s),previous_available=float(q.prev_range.notna().mean()),
                periods=q.groupby("period").id.count().to_dict())
    (dest/"coverage.json").write_text(json.dumps(counts,indent=2))


def chart():
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout="constrained")
    a=pd.read_csv(OUT/"accounts.csv")
    names=["tight","small","tiny","floor","trail","manage_all","reach_only","rank_joint"]
    labels=["+1 / −1","+1 / −4","+0,60 / −4","Защита +0,20","Трейлинг +0,30","Модель после входа",
            "Фильтр достижимости","Отбор по выгоде¹"]
    for ax,tier,title in zip(axes,["archive","september_late"],["22 архивных дня","4 поздних сентябрьских дня"]):
        z=a[a.period.eq(tier)].set_index("policy").loc[names]
        ax.barh(np.arange(len(z)),z.net_known,color=["#71829a"]*3+["#31767c"]*2+["#866182"]*3)
        ax.set_yticks(np.arange(len(z)),labels)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel("Сумма известных выплат, USD/oz")
        for j,row in enumerate(z.itertuples()):
            ax.annotate(f"{row.net_known:.0f}",(row.net_known,j),xytext=(-4,0),textcoords="offset points",
                        va="center",ha="right",fontsize=9)
        ax.set_xlim(z.net_known.min()*1.19,0)
        ax.grid(axis="x",alpha=.15)
    fig.suptitle("Один счёт на политику, нативное исполнение GC\n"
                 "¹ Порог верхней трети за июль. Число сделок у стратегий различается.",fontsize=13)
    fig.savefig(OUT/"accounts.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    describe(OUT)
    describe(OUT/"range")
    chart()
