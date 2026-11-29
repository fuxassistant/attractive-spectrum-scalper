"""One resting limit or WAIT with separate fill, conditional win and payoff estimates."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from experiments.poi_route_risk.prepare import CACHE, NS, quotes
from experiments.poi_selfcrit_90.scores import day_interval
from .data import OUT
from .evaluate import marks
from .execution import GAME, market_exit


def single_leg(row, side, t, bid, ask):
    proof = row.buy_proof if side==1 else row.sell_proof
    stamp = row.buy_stamp if side==1 else row.sell_stamp
    if proof in ("support_unknown","arrival_unknown"):
        return -1, stamp, np.nan
    if proof in ("expired","post_reject","ineligible"):
        return 0, stamp, 0.
    if proof not in ("behind","through","worse","refill"):
        raise ValueError(proof)
    left = t.searchsorted(stamp,"right")-1
    right = t.searchsorted(row.support_end_ns,"right")
    paid, goal = (row.low,row.high) if side==1 else (row.high,row.low)
    stop = paid-side*max(.30,.50*row.width)
    market = (bid if side==1 else ask)[left:right]/NS
    latency = row.latency_ms*1_000_000
    _, end, px = market_exit(t[left:right],market,stamp+latency,stop,goal,side,row.visit_ns+GAME,latency)
    return 1, end, (px-paid)*side


def side_table(latency):
    fills = pd.read_parquet(OUT/"fills.parquet",filters=[("latency_ms","==",latency)]).sort_values(["date","visit_ns"])
    sources = {s["date"]:s for s in json.loads((CACHE.parent/"sources.json").read_text())}
    meta = pd.read_parquet(OUT/"origins.parquet").set_index("episode_id")
    index = pd.read_parquet(OUT/"forecast_index.parquet").reset_index().set_index("episode_id")
    pred = np.load(OUT/"probabilities.npz")
    states = [pred[f"ssl_E{i}"] for i in range(4)]
    sides = [None,pred["ssl_L1"],pred["ssl_L2"]]
    rows = []
    for date,g in fills.groupby("date"):
        t,bid,ask,_,_ = quotes(sources[date])
        for row in g.itertuples():
            m = meta.loc[row.episode_id]
            i = index.at[row.episode_id,"index"]
            for side in (1,-1):
                filled, end, pnl = single_leg(row,side,t,bid,ask)
                if row.status=="single" and side==row.side:
                    np.testing.assert_allclose(pnl,row.pnl,atol=1.e-8,equal_nan=True)
                direction = 2 if side==1 else 0
                favorable, adverse = (1,2) if side==1 else (2,1)
                limit = row.low if side==1 else row.high
                # Upstream snapshot stores moves and VWAP gaps signed by the parent trade.
                to_order = side*int(m.side)
                rows.append(dict(date=date,split=row.split,episode_id=row.episode_id,visit_ns=row.visit_ns,
                    side=side,eligible=row.eligible,filled=filled,exit_ns=end,pnl=pnl,
                    risk=max(.30,.5*row.width),spread=row.spread,dist=side*(m.mid-limit),
                    minute=m.x_minutes_from_london,move=to_order*m.x_move60,slow_move=to_order*m.x_move300,
                    vwap=to_order*m.x_vwap_gap300,eff=m.x_eff60,range300=m.x_range300,
                    local=states[0][i,direction],macro=states[1][i,direction],contract=states[2][i,0],
                    rotation=states[3][i,1],toward=sides[favorable][i,1,2:].sum(),
                    away=sides[adverse][i,1,2:].sum()))
    return pd.DataFrame(rows)


def estimates(table):
    basic = ["side","risk","spread","dist","minute","move","slow_move","vwap","eff","range300"]
    extra = ["local","macro","contract","rotation","toward","away"]
    cal = table.eligible & table.split.eq("cal")
    test = table.eligible & table.split.eq("test")
    with_payoff = cal & table.filled.eq(1) & table.pnl.notna()
    positive = table.pnl.gt(0)
    normalized = table.pnl / table.risk
    avg_win = normalized[with_payoff & positive].mean()
    avg_loss = normalized[with_payoff & ~positive].mean()
    scores, models = [], {}
    for arm, fields in (("geometry",basic),("ssl",basic+extra)):
        predictions = {}
        for name, y, train_mask, known in (
            ("fill",table.filled,cal & table.filled.ge(0),table.filled.ge(0)),
            ("win_after_fill",positive,with_payoff,table.filled.eq(1) & table.pnl.notna())):
            model = HistGradientBoostingClassifier(max_iter=16,max_leaf_nodes=4,min_samples_leaf=32,
                      early_stopping=False,l2_regularization=2,random_state=713)
            model.fit(table.loc[train_mask,fields],y[train_mask])
            models[(arm,name)]=dict(fields=fields,model=model)
            p = model.predict_proba(table[fields])[:,1]
            predictions[name] = p
            mask = test & known
            freq = y[train_mask].mean()
            scores.append(dict(arm=arm,target=name,early_n=train_mask.sum(),later_n=mask.sum(),
                               later_freq=y[mask].mean(),brier=np.mean((p[mask]-y[mask])**2),
                               prior_brier=np.mean((freq-y[mask])**2),train_gain_r=avg_win,train_loss_r=avg_loss))
        q = predictions["win_after_fill"]
        table[arm] = predictions["fill"] * (q*avg_win + (1-q)*avg_loss)*table.risk
    pd.DataFrame(scores).to_csv(OUT/"single_forecasts.csv",index=False)
    joblib.dump(dict(models=models,gain_r=avg_win,loss_r=avg_loss),OUT/"single_models.joblib")


def accounts(table,latency):
    df = table[table.split.eq("test")].reset_index(drop=True)
    bids = df[df.side.eq(1)].reset_index(drop=True)
    asks = df[df.side.eq(-1)].reset_index(drop=True)
    assert np.array_equal(bids.episode_id, asks.episode_id)
    valid = bids.eligible.to_numpy()
    choices = {"WAIT":np.zeros(len(bids),int),"always_bid":valid.astype(int),"always_ask":-valid.astype(int)}
    for field in ("geometry","ssl"):
        best = np.maximum(bids[field],asks[field])
        choices[field] = np.where(valid & (best>0), np.where(bids[field]>=asks[field],1,-1),0)
    def replay(sides):
        take = (sides==-1)
        game = bids[["date","visit_ns","exit_ns","pnl","filled"]].copy()
        for field in ("exit_ns","pnl","filled"):
            game.loc[take,field] = asks.loc[take,field].to_numpy()
        status,cash = marks(game,sides!=0)
        return game,status,cash
    accounts, ledgers = [], []
    for name, sides in choices.items():
        game,status,cash = replay(sides)
        lo,hi = day_interval(cash,game.date)
        accounts.append(dict(rule=name,proposed=np.count_nonzero(sides),submitted=np.isin(status,[1,3]).sum(),
                             fills=((status==1)&game.filled.eq(1)).sum(),unknown=(status==3).sum(),
                             known_total=np.nansum(cash),per_onset=np.nanmean(cash),lo=lo,hi=hi))
        ledgers.append(pd.DataFrame(dict(episode_id=bids.episode_id,date=game.date,rule=name,side=sides,
                                       status=status,filled=game.filled,cash=cash)))
    suffix="" if latency==100 else f"_{latency}ms"
    pd.DataFrame(accounts).to_csv(OUT/f"single_accounts{suffix}.csv",index=False)
    pd.concat(ledgers,ignore_index=True).to_parquet(OUT/f"single_ledger{suffix}.parquet",index=False)
    sides = choices["ssl"]
    groups = [g.index.to_numpy() for _,g in bids[valid].groupby("date")]
    rng = np.random.default_rng(713)
    totals = []
    for _ in range(1000):
        shuffled = np.zeros(len(bids),int)
        for group in groups:
            shuffled[group] = rng.permutation(sides[group])
        totals.append(np.nansum(replay(shuffled)[2]))
    actual = np.nansum(replay(sides)[2])
    pd.DataFrame([dict(actual=actual,median=np.median(totals),p025=np.quantile(totals,.025),
                       p975=np.quantile(totals,.975),fraction_at_least=np.mean(np.array(totals)>=actual-1e-8))
                  ]).to_csv(OUT/f"single_random{suffix}.csv",index=False)


if __name__ == "__main__":
    table = side_table(100)
    with threadpool_limits(3):
        estimates(table)
    table.to_parquet(OUT/"single_paths.parquet",index=False)
    accounts(table,100)
    slow=side_table(250).merge(table[["episode_id","side","geometry","ssl"]],
                               on=["episode_id","side"],validate="one_to_one")
    accounts(slow,250)
