"""Compare queue fills, print-through assumptions, residual inventory and cash on identical dates."""
import argparse
import json
import numpy as np
import pandas as pd
from .dataset import OUT
from .evaluate import select_account,weekly_view


def run(scope):
    receipt=json.loads((OUT/("poi_range_fifo_"+scope+"_sources.json")).read_text(encoding="utf8"))
    dates=receipt["days"]
    paths=OUT/"range_fifo_days"
    f=pd.concat([pd.read_parquet(paths/(d+"_pairs.parquet")) for d in dates],ignore_index=True)
    legs=pd.concat([pd.read_parquet(paths/(d+"_legs.parquet")) for d in dates],ignore_index=True)
    proxy=pd.read_parquet(OUT/"poi_range_pairs.parquet")
    proxy=proxy[proxy.day.isin(dates)].copy()
    first=proxy[proxy.method.eq("trade_through")].rename(columns={"status":"proxy","pnlX":"pnl_proxy","side":"proxy_side"})
    keys=["day","stage","id","horizon"]
    compare=f.merge(first[keys+["proxy","pnl_proxy","proxy_side"]],on=keys,validate="one_to_one")
    assert len(compare)==len(f)
    known=compare[compare.status.ge(0)&compare.proxy.ge(0)]
    observed=legs.merge(first[keys+["proxy","proxy_side"]],on=keys,validate="many_to_one")
    valid=observed[observed.status.ge(0)&observed.proxy.ge(0)].copy()
    valid["proxy_filled"]=valid.proxy.eq(2)|(valid.proxy.eq(1)&valid.proxy_side.eq(valid.side))
    disputed=valid[valid.proxy_filled&valid.status.ne(1)]
    counts=compare.groupby(["stage","horizon","status","proxy"]).size().rename("pairs").reset_index()
    prefix="poi_range_fifo_"+scope
    disputed.to_csv(OUT/(prefix+"_leg_disagreements.csv"),index=False)
    counts.to_csv(OUT/(prefix+"_cross.csv"),index=False)
    legs.groupby(["stage","horizon","status","proof"]).size().rename("legs").reset_index().to_csv(OUT/(prefix+"_proofs.csv"),index=False)
    layers=pd.concat([f,proxy],ignore_index=True)
    results=[];records=[]
    sets=layers[["day","split"]].drop_duplicates()
    for (stage,horizon),group in layers.groupby(["stage","horizon"]):
        for gate,admitted in [("all",group),("both_q75",group[group.score.gt(group.gate)])]:
            accounts={};tickets={}
            for method,g in admitted.groupby("method"):
                ledger,days=select_account(g,dates,"X")
                details=ledger.merge(g[["id","status","entry","endX"]],on="id",validate="one_to_one")
                accounts[method]=days;tickets[method]=details
                records.append(days.reset_index().assign(stage=stage,horizon=horizon,gate=gate,method=method))
            if set(accounts)!={"fifo","trade_through","market"}:continue
            daily=pd.concat([d.cash.rename(k) for k,d in accounts.items()],axis=1)
            for split,calendar in [("all",sets),*list(sets.groupby("split"))]:
                cal=calendar.day
                valid_days=daily.loc[cal].dropna().index
                for method,days in accounts.items():
                    d=days.loc[cal].copy();d["cash"]=d.cash.where(d.index.isin(valid_days))
                    ledger=tickets[method]
                    live=ledger[ledger.day.isin(cal)]
                    matched=live[live.day.isin(valid_days)]
                    finished=matched[matched.status.eq(2)].cash
                    residual=matched[matched.status.eq(1)].cash
                    np.testing.assert_allclose(finished.sum()+residual.sum(),d.cash.sum(),atol=1e-7)
                    w=weekly_view(d)
                    valid_weeks=w[w.full_calendar].dropna(subset=["cash"])
                    fills=live[live.entry.ge(0)].groupby("day").size().reindex(cal,fill_value=0)
                    cycles=live[live.status.eq(2)].groupby("day").size().reindex(cal,fill_value=0)
                    results.append(dict(stage=stage,horizon=horizon,gate=gate,split=split,method=method,
                         dates=len(cal),common_dates=len(valid_days),offers=len(live),
                         filled_pairs=live.entry.ge(0).sum(),median_daily_filled_pairs=fills.median(),
                         days_ge_two_filled_pairs=fills.ge(2).sum(),median_daily_closed_cycles=cycles.median(),
                         no_fill=live.status.eq(0).sum(),unknown=live.status.lt(0).sum(),
                         complete=live.status.eq(2).sum(),single=live.status.eq(1).sum(),
                         completed_common=len(finished),residual_common=len(residual),cycles_cash=finished.sum(),
                         residual_cash=residual.sum(),net=d.cash.sum(),weeks=len(valid_weeks),
                         positive_weeks=valid_weeks.cash.gt(1e-8).sum(),week_median=valid_weeks.cash.median()))
    pd.DataFrame(results).to_csv(OUT/(prefix+"_accounts.csv"),index=False)
    pd.concat(records,ignore_index=True).to_parquet(OUT/(prefix+"_account_days.parquet"),index=False)
    report=dict(dates=dates,candidate_pairs=len(f),leg_requests=len(legs),known_overlays=len(known),
        known_leg_comparisons=len(valid),strict_print_fills=int(valid.proxy_filled.sum()),
        strict_print_fills_confirmed=int((valid.proxy_filled&valid.status.eq(1)).sum()),
        strict_print_fills_unconfirmed=len(disputed),
        extra_queue_fills=int((~valid.proxy_filled&valid.status.eq(1)).sum()),
        unresolved_legs=int(legs.status.lt(0).sum()),priority_violations=int(legs.viol.sum()),
        all_due_probes_checked_against_raw_fills=True)
    (OUT/(prefix+"_verification.json")).write_text(json.dumps(report,indent=2),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--scope",default="september",choices=["september","all"])
    run(p.parse_args().scope)
