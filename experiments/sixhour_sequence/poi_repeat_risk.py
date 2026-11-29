"""Transfer the first-episode ten-second stress model unchanged to previously unseen repeat rows."""
import json
import numpy as np
import pandas as pd
import pyarrow as pa
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from experiments.brick_risk_player.build import tape
from .dataset import OUT
from .poi_quote_risk_data import record
from .poi_quote_risk_fit import FLOOR, TARGETS, matrices, fit_probability, to_binary
from .poi_passage_sides import daily_sides, save as save_sides


def build():
    columns=["id","origin","day","split","signal","deadline","n","side","pnl4","end4","ret"]
    complete=pd.read_parquet(OUT/"paths.parquet",columns=columns)
    future=complete[complete.day.ge(FLOOR)].copy()
    first=pd.read_parquet(OUT/"poi_quote_risk_data.parquet").query("stage=='initial'")
    repeated=future[future.n.gt(1)]
    target=pd.read_parquet(OUT/"poi_passage_targets.parquet")
    target=target[target.day.ge(FLOOR)]
    collected=[];book_passages=[]
    for k,day in enumerate(sorted(future.day.unique()),1):
        g=repeated[repeated.day.eq(day)]
        native=tape(day)
        for r in g.itertuples():
            collected.append(dict(id=r.id,**record(native,r.signal,r.side)))
        book_passages.extend(daily_sides(target[target.day.eq(day)],native))
        if k%30==0:print("repeated native dates",k,flush=True)
    second=pd.DataFrame(collected)
    second.to_parquet(OUT/"poi_repeat_quote_data.parquet",index=False)
    save_sides(book_passages)
    return complete,future,first,second


def predictions(complete,future,first,second):
    old=first[first.day.lt(FLOOR)]
    post=first[first.day.ge(FLOOR)]
    inputs=pd.concat([post[second.columns],second],ignore_index=True)
    now=future.merge(inputs,on="id",validate="one_to_one")
    assert len(now)==len(future)
    frame=pd.concat([old,now],ignore_index=True)
    training=np.arange(len(frame))<len(old)
    cutoff=float(np.nanquantile(old[TARGETS[0]],.9))
    y=to_binary(frame[TARGETS[0]].to_numpy(),cutoff)
    p,n=fit_probability(matrices(frame)["main"],y,training)
    limit=float(np.nanquantile(p[training],.9))
    now["risk"]=p[~training];now["stress"]=y[~training];now["fixed_limit"]=limit
    prior=pd.read_parquet(OUT/"poi_quote_risk_predictions.parquet")
    prior=prior[prior.stage.eq("initial")&prior.model.eq("main")&
                prior.target.eq(TARGETS[0])&prior.cadence.eq("frozen")].set_index("id")
    check=now[now.n.eq(1)].set_index("id")
    np.testing.assert_allclose(check.risk,prior.loc[check.index,"p"],rtol=1.e-10)
    np.testing.assert_allclose(prior.loc[check.index,"gate"],limit,atol=1.e-12)
    adaptive=pd.read_csv(OUT/"poi_quote_risk_daily_rank20_thresholds.csv").query("stage=='initial'").set_index("day")
    now["daily_limit"]=now.day.map(adaptive.cutoff)
    oldp=pd.read_parquet(OUT/"gru_predictions.parquet")
    newp=pd.read_parquet(OUT/"forward_adaptive_predictions.parquet")
    pred=pd.concat([oldp[oldp.strategy.eq("frozen")],newp[newp.strategy.eq("frozen")&newp["mode"].eq("gru")]],
                   ignore_index=True)
    now=now.merge(pred[["id","returned","all_returned_q25"]],on="id",how="left",validate="one_to_one")
    assert now.returned.notna().all() and now.daily_limit.notna().all()
    now["gru_admit"]=now.returned.ge(now.all_returned_q25)
    now.to_parquet(OUT/"poi_repeat_scored.parquet",index=False)
    summaries=[]
    for split,z in [("all",now),*list(now.groupby("split"))]:
        for group,v in [("first",z[z.n.eq(1)]),("repeat",z[z.n.gt(1)]),("second",z[z.n.eq(2)]),
                        ("third",z[z.n.eq(3)]),("fourth_plus",z[z.n.ge(4)])]:
            for name,gate in [("fixed",v.risk.gt(v.fixed_limit)),("daily20",v.risk.gt(v.daily_limit))]:
                s=v.dropna(subset=["risk","stress"])
                high=v[gate]
                summaries.append(dict(split=split,group=group,rule=name,candidates=len(v),known=len(s),
                    days=v.day.nunique(),origins=v.origin.nunique(),stress=s.stress.sum(),cutoff=cutoff,
                    auc=roc_auc_score(s.stress,s.risk) if s.stress.nunique()>1 else np.nan,
                    veto=gate.sum(),stress_blocked=high.stress.sum(),stress_rate_blocked=high.stress.mean(),
                    stress_rate_allowed=v.loc[~gate,"stress"].mean(),prior_return=v.ret.mean(),
                    candidate_cash=v.pnl4.mean(),blocked_candidate_cash=high.pnl4.mean()))
    pd.DataFrame(summaries).to_csv(OUT/"poi_repeat_quote_scores.csv",index=False)
    (OUT/"poi_repeat_receipt.json").write_text(json.dumps(dict(old_fit_rows=n,frozen_limit=limit,
        physical_limit=cutoff,verified_first_forecasts=len(check),future_candidates=len(now),
        repeat_rows=len(second),initially_known_book=int(now.prefix_ok.sum()),
        subsequent_known_book=int(now.suffix_ok.sum()),future_dates=now.day.nunique()),indent=2),encoding="utf8")


if __name__=="__main__":
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    with threadpool_limits(limits=1):predictions(*build())
