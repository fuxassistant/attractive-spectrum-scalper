"""Independent calibration, entry-score comparison and held-out loss audit."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from model import ROOT, OUT, SETS, FULL, PARAMS, MATURITY_NS


def interval_by_week(weekly):
    values = weekly.reindex(range(44),fill_value=0).to_numpy()
    rng=np.random.default_rng(428)
    ix=((rng.integers(0,44,size=(2500,11))[:,:,None]+np.arange(4))%44).reshape(2500,44)
    return np.quantile(values[ix].sum(1),[.025,.975]).tolist()


def diagnose(period, origins, pfile, from_entry):
    df=origins.merge(pd.read_parquet(OUT/pfile).drop(columns=["fold_id","decision_ns"]),
                     on="origin_id",validate="one_to_one")
    entry=pd.read_parquet(from_entry)
    df=df.merge(entry[["origin_id","expected","p_win"]], on="origin_id",validate="one_to_one")
    df=df[df.eligible].copy()
    df["y"]=df.close_cash-df.hold_cash
    df["entry_score"]=df.mark-df.expected
    known=df[df.y.notna()].copy()
    assert df.entry_score.notna().all()
    loss=np.square(known.score_full-known.y)
    bounds=known.y.abs().quantile([.95,.99,.995]).to_dict()
    models={}
    for key in ["score_intercept","score_timer","score_position","score_shuffle","entry_score"]:
        other=known[key]
        # Positive gain = lower squared error using full model.
        gain=np.square(other-known.y)-loss
        comparable=pd.DataFrame({"fold":known.fold_id, "gain":gain})
        metrics=dict(mean_mse_gain=float(gain.mean()),
                     close_fraction=float((other>0).mean()),
                     top_tail_contribution=float(gain[known.y.abs()>bounds[.99]].sum()),
                     gain_below_p99=float(gain[known.y.abs()<=bounds[.99]].mean()),
                     full_vs_control_action_changes=int(((known.score_full>0)!=(other>0)).sum()))
        if period=="weekly":
            ci=interval_by_week(comparable.groupby("fold").gain.sum())
            metrics["block_mean_mse_gain_interval"]=[v/len(known) for v in ci]
        models[key]=metrics
    positive=known[known.score_full>0].y
    bins=np.minimum(np.ceil(known.groupby("fold_id").score_full.rank(method="average",pct=True)*4),4)
    decomposition=[]
    for bin_id, rows in known.groupby(bins):
        close_slip=rows.close_cash-rows.mark
        continuation=rows.hold_cash-rows.mark
        assert np.allclose(close_slip-continuation,rows.y)
        decomposition.append(dict(quartile=int(bin_id), paired=len(rows), mark=float(rows.mark.mean()),
                                  close_fill_minus_mark=float(close_slip.mean()),
                                  hold_fill_minus_mark=float(continuation.mean()),
                                  realized_advantage=float(rows.y.mean())))
    geometry={col:dict(median=float(df[col].median()),p10=float(df[col].quantile(.1)),
                       p90=float(df[col].quantile(.9)),unique=int(df[col].nunique()),
                       zero_rate=float((df[col]==0).mean()),missing=int(df[col].isna().sum()))
              for col in FULL}
    return dict(n=len(df),k=len(known),known_y_quantiles={str(k):float(v) for k,v in bounds.items()},
                features=geometry,
                decomposition=decomposition,
                contact_before_seconds={str(v):float((df.elapsed_s<=v).mean()) for v in [.1,1,5,15,60]},
                best_outcome=float(known.y.max()),worst_outcome=float(known.y.min()),
                score_gt_zero_positive_fraction=float((positive>0).mean()) if len(positive) else None,
                gain_if_positive=float(positive[positive>0].mean()) if (positive>0).any() else None,
                harm_if_negative=float(positive[positive<0].mean()) if (positive<0).any() else None,
                expected_from_entry_mean=float(known.expected.mean()), entry_pwin_mean=float(known.p_win.mean()),
                full_score_to_entry_anchor_rank=float(spearmanr(known.entry_score,known.score_full).statistic),
                other_models=models)


def draw():
    metrics=pd.read_csv(OUT/"model_metrics.csv")
    quartiles=pd.read_csv(OUT/"model_quartiles.csv")
    pp=pd.read_csv(OUT/"model_permutations.csv")
    fig,ax=plt.subplots(1,3,figsize=(13.4,4.6),layout="constrained")
    for period,color,marker,title in [("weekly","#19637b","o","44 недели"),("forward","#bd6049","s","Сентябрь")]:
        q=quartiles[(quartiles.model=="full")&(quartiles.period==period)]
        ax[0].plot(q.quartile,q.observed,marker=marker,color=color,label=title)
        ax[0].plot(q.quartile,q.predicted,ls=":",color=color)
        part=metrics[metrics.period==period].set_index("model")
        ax[1].plot(range(5),part.loc[list(SETS),"mse"],color=color,marker=marker,label=title)
    ax[0].axhline(0,color="#888",lw=.8)
    ax[0].set(xticks=range(1,5),xlabel="Четверть прогноза внутри периода",ylabel="CLOSE минус HOLD, USD/oz",
              title="Факт и прогноз (пунктир)")
    ax[0].legend(frameon=False)
    ax[1].set(xticks=range(5),xticklabels=["Среднее","Время","Позиция","Полная","Перемеш."],
              ylabel="Средний квадрат ошибки",title="Ошибка моделей")
    ax[1].tick_params(axis="x",rotation=25)
    names=["position","path","context"]
    for i,(sel,clr,lab) in enumerate([(pp.fold<44,"#19637b","44 недели"),(pp.fold==44,"#bd6049","Сентябрь")]):
        g=pp[sel].groupby("group").sum().reindex(names)
        ax[2].bar(np.arange(3)+(i-.5)*.35,g.extra_sse/g.n,width=.32,color=clr,label=lab)
    ax[2].axhline(0,color="#888",lw=.8)
    ax[2].set(xticks=range(3),xticklabels=["Позиция","Путь","Контекст"],ylabel="Прирост квадрата ошибки",
              title="При перестановке признаков")
    for axis in ax:
        axis.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT/"model_audit.png",dpi=150)
    plt.close(fig)


def main():
    origins=pd.read_parquet(OUT/"origins.parquet")
    future=pd.read_parquet(OUT/"forward.parquet")
    bank=ROOT/"research_results/renko_passage_atlas/models/risk_target"
    audit={"weekly":diagnose("weekly",origins[origins.fold_id>=0],"predictions.parquet",bank/"predictions.parquet"),
           "forward":diagnose("forward",future,"forward_predictions.parquet",bank/"forward_predictions.parquet")}
    verified=0
    hist_pred=pd.read_parquet(OUT/"predictions.parquet").set_index("origin_id")
    for week in [0,21,43,44]:
        test=future if week==44 else origins[origins.fold_id==week]
        fit=origins[(origins.fold_id<week)&origins.eligible&
                    ((origins.entry_ns+MATURITY_NS)<int(test.signal_ns.min()))].copy()
        fit=fit.dropna(subset=["close_cash","hold_cash"])
        betas=HistGradientBoostingRegressor(**PARAMS).fit(fit[FULL].to_numpy(dtype=float),
                                                        (fit.close_cash-fit.hold_cash).to_numpy())
        test=test[test.eligible]
        stored=hist_pred if week<44 else pd.read_parquet(OUT/"forward_predictions.parquet").set_index("origin_id")
        np.testing.assert_allclose(betas.predict(test[FULL].to_numpy(dtype=float)),stored.loc[test.origin_id].score_full,
                                   rtol=0,atol=1e-12)
        verified+=len(test)
    audit.update(retrained_folds=[0,21,43,44],verified_predictions=verified)
    (OUT/"model_audit.json").write_text(json.dumps(audit,indent=2))
    draw()
    print("refit checked",verified)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
