"""Transfer *same* GC decision timestamps to observed spot depth after causal basis translation."""
import json

import numpy as np
import pandas as pd

from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT,index_at
from experiments.poi_reversal_cost.build import OUT as OLD,PARENT
from experiments.poi_reversal_cost.report import account
from experiments.adaptive_poi_route.learn import daily_results
from .evaluate import totals,weeks
from .source import OUT
from .spot_native import DEST,materialize,native_exit


def base():
    price=pd.read_parquet(PARENT/"events.parquet")[["event_id","origin_ns","origin_mid","center","deadline_ns","symbol"]]
    historical=pd.read_parquet(OLD/"signals.parquet").query("bank=='clock' and radius==4 and mode=='turn2'")
    scores=pd.read_parquet(OLD/"predictions.parquet").query("model=='geometry'")[["id","prob"]]
    historical=historical.merge(scores,on="id",validate="one_to_one").merge(price,left_on="id",right_on="event_id",validate="one_to_one")
    recent=pd.read_parquet(OUT/"inputs/decisions.parquet").query("bank=='clock'").merge(
        pd.read_parquet(OUT/"inputs/frozen_scores.parquet")[["id","geometry"]].rename(columns={"geometry":"prob"}),on="id",validate="one_to_one")
    fields=["id","day","side","signal","center","origin_ns","origin_mid","deadline_ns","symbol","prob","returns","seconds"]
    recent=recent.merge(pd.read_parquet(OUT/"outcomes/labels.parquet")[["id","returns"]],on="id",validate="one_to_one")
    f=pd.concat([historical[fields],recent[fields]],ignore_index=True)
    old=pd.read_parquet(OLD/"contact_orders.parquet").query("radius==4 and mode=='turn2' and (cap==4 or cap>1e7)")
    new=pd.read_parquet(OUT/"outcomes/orders.parquet").query("bank=='clock' and gap==0 and (cap==4 or cap>1e7)")
    return f,pd.concat([old,new],ignore_index=True)[["id","cap","pnl","end","status"]]


def run():
    d=OUT/"spot/dom_study"
    coverage=pd.read_parquet(d/"market_coverage.parquet")
    f,gc_cash=base()
    admitted=f[f.day.isin(coverage.day)].copy()
    params=json.loads((OUT/"results/frozen_thresholds.json").read_text())["geometry"]
    rows=[]
    for day,g in admitted.groupby("day"):
        fol=coverage.set_index("day").loc[day,"week"]
        spot,walk,_=materialize(DEST/fol,day)
        graw,gt,gb,ga,gseg=tape(day)
        sraw,st,sb,sa,sseg=spot
        for r in g.itertuples():
            i=index_at(sraw,st,sseg,r.origin_ns)
            j=index_at(sraw,st,sseg,r.signal)
            k=index_at(graw,gt,gseg,r.signal)
            assert k>=0
            gmid=(ga[k]+gb[k])/20.
            s_origin=(sa[i]+sb[i])/20. if i>=0 else np.nan
            smid=(sa[j]+sb[j])/20. if j>=0 else np.nan
            info=dict(id=r.id,day=day,signal=r.signal,side=r.side,prob=r.prob,gc_returns=r.returns,
                      gc_spread=(ga[k]-gb[k])/10.,spot_spread=(sa[j]-sb[j])/10. if j>=0 else np.nan,
                      basis_origin=s_origin-r.origin_mid,basis_signal=smid-gmid,spot_signal_quote_known=j>=0,
                      exact_receiver=fol=="2026-08-10",gc_contract=r.symbol)
            for how in ("origin","signal"):
                center=r.center+info["basis_"+how]
                for cap in (4.,np.inf):
                    if j>=0 and np.isfinite(center):
                        cash,end,status=native_exit(spot,walk,r.signal,r.deadline_ns,r.side,center,cap)
                    else:cash,end,status=np.nan,-1,-1
                    rows.append(dict(**info,how=how,cap=cap,pnl=cash,end=end,status=status))
    codes=pd.DataFrame(rows)
    out=codes.merge(gc_cash.rename(columns={"pnl":"gc_pnl","end":"gc_end","status":"gc_exit"}),on=["id","cap"],validate="many_to_one")
    out["all"]=True
    for label,threshold in params.items():out[label]=out.prob>=threshold
    stats=[];dated=[];paired=[]
    dates=sorted(coverage.day.unique())
    for (how,cap),g in out.groupby(["how","cap"]):
        for plan in ("all","wide","strict"):
            picks=g[g[plan]]
            gl=account(picks.rename(columns={"pnl":"spot_cash","end":"spot_end","gc_pnl":"pnl","gc_end":"end"}))
            common=gl.dropna(subset=["pnl","spot_cash"])
            delta=common.spot_cash-common.pnl
            tags=dict(how=how,cap=cap,plan=plan)
            paired.append(dict(**tags,gc_orders=len(gl),comparable=len(common),gc_cash=common.pnl.sum(),spot_cash=common.spot_cash.sum(),
                               mean_difference=delta.mean(),median_difference=delta.median(),mean_abs_diff=delta.abs().mean(),
                               same_sign=(np.sign(common.spot_cash)==np.sign(common.pnl)).mean(),
                               same_exit=(common.status==common.gc_exit).mean(),
                               gc_spread=common.gc_spread.median(),spot_spread=common.spot_spread.median()))
            ledger=account(picks)
            daily=daily_results(ledger,dates);w=weeks(daily)
            stats.append(dict(**tags,admitted=len(picks),**totals(daily,w,ledger)))
            dated.append(w.reset_index().assign(**tags))
    sub=out.drop_duplicates("id").copy()
    sub["drift"]=sub.basis_signal-sub.basis_origin
    bs=[]
    for contract,g in sub.groupby("gc_contract"):
        for label,p in [("all",g),("collector",g[g.exact_receiver]),("flat",g[~g.exact_receiver])]:
            if len(p):
                bs.append(dict(contract=contract,source=label,decisions=len(p),supported=p.basis_signal.count(),
                               basis_median=p.basis_signal.median(),basis_p10=p.basis_signal.quantile(.1),
                               basis_p90=p.basis_signal.quantile(.9),drift_abs_median=p.drift.abs().median(),
                               drift_abs_p90=p.drift.abs().quantile(.9),drift_abs_max=p.drift.abs().max(),
                               spread_gc=p.gc_spread.median(),spread_spot=p.spot_spread.median()))
    out.to_parquet(d/"basis_orders.parquet",index=False,compression="zstd")
    pd.DataFrame(bs).to_csv(d/"basis_quotes.csv",index=False)
    pd.DataFrame(stats).to_csv(d/"basis_accounts.csv",index=False)
    pd.DataFrame(paired).to_csv(d/"basis_same_entries.csv",index=False)
    pd.concat(dated).to_csv(d/"basis_weeks.csv",index=False)


if __name__=="__main__":
    run()
