"""Sequential one-account replay. Store cash by corridor, including every scheduled idle slot."""
import numpy as np
import pandas as pd
from experiments.amplitude_player_v1 import learner as v1
from experiments.amplitude_player_v1.account import cohort_dates,date_interval
from sklearn.metrics import roc_auc_score
from .train import attach
from .context import OUT


def replay(candidates, episodes, ledger, admit, repeat, hard):
    chosen = candidates.loc[admit].sort_values(["decision_minute","v_managed_cash","event_id"],
                                                  ascending=[True,False,True])
    trades = []
    last_episode = None
    for row in chosen.itertuples():
        if row.episode_id != last_episode:
            side, free_after = 0,-1
            last_episode = row.episode_id
        if side and (not repeat or row.side==side or row.decision_minute<=free_after):
            continue
        arm = 0 if hard else row.stop_action
        rec = ledger.loc[(row.event_id,arm)]
        trades.append(dict(episode_id=row.episode_id,event_id=row.event_id,arm=arm,side=row.side,
                           decision=row.decision_minute,exit=rec.exit_minute,status=rec.status,
                           net=rec.net,gross=rec.gross,strict=rec.strict,favorable=rec.favorable))
        if rec.status==1:
            assert 0 <= rec.exit_minute-row.decision_minute <= 9
        free_after = rec.exit_minute if rec.status==1 else np.inf
        side = row.side
    cols = ["episode_id","event_id","arm","side","decision","exit","status","net","gross","strict","favorable"]
    t = pd.DataFrame(trades,columns=cols)
    result = pd.DataFrame(index=pd.Index(episodes,name="episode_id"))
    g = t.groupby("episode_id")
    result["n"] = g.size().reindex(result.index,fill_value=0)
    result["unknown"] = g.status.apply(lambda x:(x==2).sum()).reindex(result.index,fill_value=0)
    for col in ("net","gross","strict","favorable"):
        result[col] = g[col].sum().reindex(result.index,fill_value=0).astype(float)
    result.loc[result.unknown>0,["net","gross"]] = np.nan
    return t,result.reset_index()


def run():
    bundles = {name:v1.load_model(path) for name,path in
               [("old",v1.DEST),("day",OUT/"day"),("day_vwap",OUT/"day_vwap")]}
    books, trades, diagnostics = [],[],[]
    for y in (2024,2025,2026,"q1"):
        if y=="q1":
            folder = OUT/"q1"
            e, episode_frame, gate, ledger = [pd.read_parquet(folder/(f+".parquet")) for f in ("events","episodes","gate","ledger")]
            ep = episode_frame.episode_id
        else:
            outer = y==2026
            folder = (v1.ROOT/"events_test_v1" if outer else v1.EVENT_ROOT)/str(y)
            e = attach(pd.read_parquet(folder/"events.parquet"),[y])
            ep = pd.read_parquet(folder/"episodes.parquet").episode_id
            test = v1.ROOT/"test_run_v1"
            gate = pd.read_parquet(test/"gate_x.parquet" if outer else v1.EXEC_ROOT/str(y)/"decisions.parquet")
            ledger = pd.read_parquet(test/"score/event_outcomes.parquet" if outer else v1.EXEC_ROOT/str(y)/"ledger.parquet")
        ledger = ledger.set_index(["event_id","arm"],verify_integrity=True)
        for name,b in bundles.items():
            p = v1.predict_entry(b,e).merge(v1.predict_stop(b,gate)[["event_id","stop_action"]],validate="1:1")
            p["enter_positive"] = p.v_managed_cash.round(8)>0
            key = pd.MultiIndex.from_arrays([p.event_id,p.stop_action],names=["event_id","arm"])
            net = ledger.loc[key,"net"].to_numpy()
            days = pd.to_datetime(p.episode_id,unit="m",utc=True).dt.strftime("%Y-%m-%d")
            groups = cohort_dates() if y==2026 else {str(y):set(days)}
            for cohort,dates in groups.items():
                keep = days.isin(dates)&np.isfinite(net)
                diagnostics.append(dict(cohort=cohort,variant=name,known=keep.sum(),
                    cash_sign_auc=roc_auc_score(net[keep]>0,p.loc[keep,"v_managed_cash"])))
            for rule in ("primary","active","positive"):
                for repeat in ([False,True] if name=="day_vwap" else [False]):
                    for hard in (False,True):
                        role = "_".join([name,rule,"alt" if repeat else "one","hard" if hard else "managed"])
                        t,book = replay(p,ep,ledger,p["enter_"+rule],repeat,hard)
                        books.append(book.assign(role=role))
                        if len(t):
                            trades.append(t.assign(role=role))
    pd.DataFrame(diagnostics).to_csv(OUT/"cash_ranking.csv",index=False)
    book = pd.concat(books)
    book["date"] = pd.to_datetime(book.episode_id,unit="m",utc=True).dt.strftime("%Y-%m-%d")
    book.to_parquet(OUT/"corridors.parquet",index=False)
    all_trades = pd.concat(trades)
    all_trades.to_parquet(OUT/"trades.parquet",index=False)
    rows,pairs = [],[]
    cohorts = cohort_dates()
    cohorts["q1"] = set(pd.bdate_range("2026-01-01","2026-03-31").strftime("%Y-%m-%d"))
    for y in ("2024","2025"):
        cohorts[y] = set(book.loc[book.date.str.startswith(y),"date"])
    for cohort,dates in cohorts.items():
        subset = book[book.date.isin(dates)]
        daily = subset.pivot_table(index="date",columns="role",values="net",aggfunc="sum")
        for role,g in subset.groupby("role"):
            rows.append(dict(cohort=cohort,role=role,slots=len(g),active=(g.n>0).sum(),
                             repeat=(g.n>1).sum(),max_trades=g.n.max(),trades=g.n.sum(),unknown=g.unknown.sum(),
                             gross=g.gross.sum(),known_net=g.net.sum(),strict=g.strict.sum(),favorable=g.favorable.sum()))
            refs = ["old_active_one_managed","day_active_one_managed","day_vwap_active_one_managed","WAIT"]
            for ref in refs:
                delta = daily[role]-(0 if ref=="WAIT" else daily[ref])
                interval = date_interval(delta)
                pairs.append(dict(cohort=cohort,role=role,reference=ref,known_delta=delta.sum(),
                                  week_low=interval[0],week_high=interval[1]))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT/"summary.csv",index=False)
    pd.DataFrame(pairs).to_csv(OUT/"pairs.csv",index=False)
    ref = pd.read_csv(v1.ROOT/"test_run_v1/score/accounts.csv")
    for cohort in ("primary","extended"):
        for name,old in [("old_active_one_managed","active_player"),("old_active_one_hard","active_same_entry_hard")]:
            a = summary.query("cohort==@cohort and role==@name").iloc[0]
            b = ref.query("cohort==@cohort and role==@old").iloc[0]
            assert a.trades==b.sent and np.isclose(a.known_net,b.observed_net)
    print(summary.query("cohort=='primary'").to_string(index=False))


if __name__=="__main__":
    run()



