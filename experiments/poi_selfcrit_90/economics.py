"""Protected actions on frozen, actual parent take-profits. Cash in USD/oz, one lot."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.poi_exit_reentry.origins import calibration_entries
from experiments.poi_exit_reentry.replay import LATENCY_NS, load_native
from experiments.poi_route_risk.prepare import CACHE, NS, ROOT, catalog, clock
from experiments.poi_route_risk.learn import interval


OUT = Path("research_results/poi_selfcrit_90")
PARENT = Path("research_results/poi_exit_reentry")
ROUTE = Path("research_results/poi_route_risk")
LAGS = (0,1,3,5,10,20,30,45,60)
HORIZON = 90*60*NS
MARGIN = .20


def market_fill(t, due, trigger, end):
    i = int(np.searchsorted(t,due))
    return i if i<end and t[i]-trigger<=NS else -1


def bracket(t, mark, begin, end, basis, side, unit, deadline, session_end, multiple=4):
    # Stop and target trigger a 100 ms market order, timer has a pre-scheduled fill.
    last = min(end,int(t.searchsorted(deadline)))
    values = (mark[begin:last]-basis)*side
    hits = np.flatnonzero((values<=-unit)|(values>=multiple*unit))
    trigger,kind = deadline,"timer"
    if len(hits):
        hit = begin+hits[0]
        if t[hit]+LATENCY_NS<deadline:
            trigger = int(t[hit])
            kind = "stop" if values[hits[0]]<=-unit else "target"
    due = trigger if kind=="timer" else trigger+LATENCY_NS
    idx = market_fill(t,due,trigger,end) if due<session_end else -1
    return trigger,idx,kind if idx>=0 else "unknown"


def branch_rows(tape, tp, tp_price, side, risk, session_end, lags=LAGS, horizon_ns=HORIZON, event_ns=None):
    t = tape.t
    start = tape.at(tp,tp_price,side,"parent take")
    end = min(int(tape.ends[tape.ends.searchsorted(start,side="right")]),int(t.searchsorted(session_end)))
    mark,opposite = (tape.bid,tape.ask) if side==1 else (tape.ask,tape.bid)
    mark_qty = tape.bid_size if side==1 else tape.ask_size
    basis = mark[start]
    risk_nano = int(round(risk*NS))
    if risk_nano<=0:
        raise ValueError("positive structural risk required")
    deadline = int(tp+horizon_ns)
    trigger,cap,kind = bracket(t,mark,start,end,basis,side,risk_nano,deadline,session_end)
    def gain(price):
        return (price-basis)*side/NS
    hold = gain(mark[cap]) if cap>=0 else np.nan
    path = (mark[start:cap+1]-basis)*side/NS if cap>=0 else None
    rows = []
    decisions = [(lag,int(tp+lag*60*NS)) for lag in lags]
    if event_ns is not None:
        decisions.append(((event_ns-tp)/(60*NS),int(event_ns)))
    for lag,checkpoint in decisions:
        alive = checkpoint<trigger and checkpoint<=t[end-1] and checkpoint<deadline
        i = market_fill(t,checkpoint+LATENCY_NS,checkpoint,end) if alive else -1
        rec = dict(lag_min=lag,checkpoint_ns=checkpoint,protected_live=alive,
                   cap_trigger_ns=trigger,cap_exec_ns=int(t[cap]) if cap>=0 else -1,cap_kind=kind,
                   cap_exit_px=mark[cap]/NS if cap>=0 else np.nan,hold_inc=hold,
                   hold_mfe=max(0.,float(path.max())) if path is not None else np.nan,
                   hold_mae=max(0.,float(-path.min())) if path is not None else np.nan,
                   decision_fill_ns=int(t[i]) if i>=0 else -1,decision_price=np.nan,
                   reversal_size=-1,close_inc=np.nan,fresh_pnl=np.nan,reverse_inc=np.nan,
                   reverse_open=False,reverse_exit_ns=-1,reverse_exit_px=np.nan,reverse_kind="unknown")
        if i>=0:
            close = gain(mark[i])
            rec.update(decision_price=mark[i]/NS,close_inc=close,reversal_size=int(mark_qty[i]))
            if mark_qty[i]>=2:
                # Reversal sells/buys two at the parent's liquidation side.
                _,j,reason = bracket(t,opposite,i,end,mark[i],-side,risk_nano,deadline,session_end)
                fresh = (opposite[j]-mark[i])*(-side)/NS if j>=0 else np.nan
                rec.update(reverse_open=True,fresh_pnl=fresh,reverse_inc=close+fresh,
                           reverse_exit_ns=int(t[j]) if j>=0 else -1,
                           reverse_exit_px=opposite[j]/NS if j>=0 else np.nan,reverse_kind=reason)
            else:
                rec.update(reverse_inc=close,reverse_exit_ns=int(t[i]),reverse_exit_px=mark[i]/NS,
                           fresh_pnl=0.,reverse_kind="one_lot_close")
        rows.append(rec)
    return rows


def one_day(job):
    day,source,rows,events = job
    bell = clock(day,"17:00","America/New_York")
    q = load_native(ROOT/"market"/source["key"]/"quotes.parquet",int(rows.exit_ns.min()),
                    min(bell-1,int(rows.exit_ns.max()+HORIZON+NS)))
    bricks = pd.read_parquet(CACHE/day/"bricks.parquet")
    out = []
    for r in rows.itertuples():
        episode = f"{r.exit_ns}/{r.side}/{r.target_zone:.1f}"
        decision_ns = events[episode] if events is not None else None
        for rec in branch_rows(q,r.exit_ns,r.exit_px,r.side,r.g_risk,bell,
                               lags=() if events is not None else LAGS,event_ns=decision_ns):
            rec.update(origin_id=r.origin_id,episode_id=episode,date=day,side=r.side,
                       parent_cash=r.parent_cash,tp_ns=r.exit_ns,tp_px=r.exit_px,
                       entry_px=r.entry_px,entry_ns=r.entry_ns,risk=r.g_risk,split=r.split,
                       parent_decision_ns=r.decision_ns,planned_risk=r.planned_risk)
            for scale in (200,500):
                b = bricks[(bricks.sc==scale)&(bricks.seg==r.seg)&(bricks.t<=rec["checkpoint_ns"])]
                rec[f"aligned{scale}"] = r.side*b.di.iat[-1] if len(b) else np.nan
            out.append(rec)
    return out


def build(mode="paths"):
    df = pd.read_parquet(PARENT/"origins.parquet")
    targets = df[(df.joint_favorable|df.cal_joint_favorable)&df.exit_kind.eq("target")]
    sources = {x["date"]:x for x in catalog()}
    events = None
    files = {"paths":"econ_paths","confirmed":"econ_confirmed_paths","visit":"econ_visit_paths"}
    if mode!="paths":
        if mode=="confirmed":
            episodes = pd.read_parquet(OUT/"episodes.parquet")
            events = episodes.query("selected and outcome=='RETURN'").set_index("episode_id").event_ns.to_dict()
        else:
            visits = pd.read_parquet(OUT/"visits.parquet")
            events = visits.query("selected and visit==1").set_index("episode_id").visit_ns.to_dict()
        keys = [f"{r.exit_ns}/{r.side}/{r.target_zone:.1f}" for r in targets.itertuples()]
        targets = targets[[k in events for k in keys]]
    jobs = [(d,sources[d],g,events) for d,g in targets.groupby("date")]
    with ThreadPoolExecutor(2) as pool:
        rows = [r for group in pool.map(one_day,jobs) for r in group]
    out = pd.DataFrame(rows)
    expected = len(targets)*(1 if events is not None else len(LAGS))
    if len(out)!=expected or out.duplicated(["origin_id","lag_min"]).any():
        raise ValueError("missing native replay rows")
    OUT.mkdir(exist_ok=True,parents=True)
    out.to_parquet(OUT/(files[mode]+".parquet"),index=False)
    print("native TP checks",len(targets),"native action checkpoints",len(out))


def ledger(d):
    """A missing active fill/exit freezes further scheduling until the next trading day."""
    records = []
    for _,group in d.groupby("date",sort=True):
        free = -1
        frozen = False
        for row in group.sort_values("decision_ns").itertuples():
            if frozen:
                status = "frozen"
                pnl = 0.
            elif row.decision_ns<=free:
                status = "displaced"
                pnl = 0.
            elif not np.isfinite(row.parent_cash+row.extension) or row.exit_time<=0:
                status = "unknown"
                pnl = np.nan
                frozen = True
            else:
                status = "known"
                pnl = row.parent_cash+row.extension
                free = row.exit_time
            records.append(dict(index=row.Index,disposition=status,cash_known=pnl))
    return pd.DataFrame(records).set_index("index").reindex(d.index)


def parent_schedule():
    key = ["decision_ns","side","width"]
    test = pd.read_parquet(ROUTE/"decisions.parquet").query("policy=='joint_favorable'")
    cal = calibration_entries()
    plan = pd.concat([cal[key].assign(split="cal"),test[key].assign(split="test")],ignore_index=True)
    origins = pd.read_parquet(PARENT/"origins.parquet",
                              columns=[*key,"origin_id","date","parent_cash","exit_kind","exit_ns"])
    origins["exit_ns"] = origins.exit_ns.astype("Int64")
    p = plan.merge(origins,on=key,how="left",validate="one_to_one")
    # Fill unknown parent date from the frozen organizer, including overnight signals.
    dates = pd.read_parquet(ROUTE/"routes.parquet",columns=["decision_ns","date"]).drop_duplicates()
    missing = p.date.isna()
    p.loc[missing,"date"] = p.loc[missing,"decision_ns"].map(dates.set_index("decision_ns").date)
    assert p.date.notna().all()
    return p.sort_values("decision_ns").reset_index(drop=True)


def evaluate_policy(joined, name, action, model=None, initial_only=False, revise_only=False):
    """Reference actions operate at the parent trigger; model actions after observation."""
    g = joined[joined.model==("critic" if model is None else model)]
    first = g[g.lag_min==0].drop_duplicates("origin_id").set_index("origin_id").copy()
    first["applicable"] = first["p_return"].notna()
    first["choice"] = "legacy_close"
    first["extension"] = 0.
    first["exit_time"] = first.tp_ns
    first["act_lag"] = -1
    first["newleg"] = 0.
    first["attempted_reversal"] = False
    first["counter_to_200_500"] = False
    first["fill_ns"] = first.tp_ns
    first["fill_px"] = first.tp_px
    first["last_px"] = first.tp_px
    keep = np.asarray(first.applicable) if name!="hold_all" else np.ones(len(first),bool)
    if action!="legacy_close":
        # Suppress the original order for all TPs before observing its counterfactual fill.
        # Unavailable C can only trigger an IOC at +100 ms after this observation.
        first.loc[~keep,"choice"] = "no_proposal_close"
        for field,source in (("extension","close_inc"),("exit_time","decision_fill_ns"),
                             ("fill_ns","decision_fill_ns"),("fill_px","decision_price"),("last_px","decision_price")):
            first.loc[~keep,field] = first.loc[~keep,source]
        for field,source in (("extension","hold_inc"),("exit_time","cap_exec_ns"),
                             ("fill_ns","cap_exec_ns"),("fill_px","cap_exit_px"),("last_px","cap_exit_px")):
            first.loc[keep,field] = first.loc[keep,source]
        first.loc[keep,"choice"] = "hold"
    if model is not None or action=="delayed_close":
        g = g[g.protected_live & g.origin_id.isin(first.index[keep])]
        if action=="delayed_close" or initial_only:
            g = g[g.lag_min==0]
        if model is not None:
            g = g[(g.p_return-g.p_continue)>=MARGIN]
        if revise_only:
            initial = g.origin_id.map(first.p_return)
            g = g[(g.lag_min>0)&(g.p_return>=initial+.10)]
        trigger = g.sort_values("checkpoint_ns").drop_duplicates("origin_id").set_index("origin_id")
        trig = trigger.index
        is_counter = trigger.aligned200.eq(1)&trigger.aligned500.eq(1)
        reverse = pd.Series(action=="reverse",index=trig) | ((action=="countertrend")&is_counter)
        first.loc[trig,"act_lag"] = trigger.lag_min
        first.loc[trig,"choice"] = "close"
        first.loc[trig,"extension"] = trigger.close_inc
        first.loc[trig,"exit_time"] = trigger.decision_fill_ns
        first.loc[trig,"fill_ns"] = trigger.decision_fill_ns
        first.loc[trig,"fill_px"] = trigger.decision_price
        first.loc[trig,"last_px"] = trigger.decision_price
        flip = trig[reverse]
        first.loc[flip,"attempted_reversal"] = True
        first.loc[flip,"choice"] = np.where(trigger.loc[flip,"reverse_open"],"reverse",
                                  np.where(trigger.loc[flip,"reversal_size"]==1,"one_lot_close","unknown_reverse"))
        first.loc[flip,"extension"] = trigger.loc[flip,"reverse_inc"]
        first.loc[flip,"exit_time"] = trigger.loc[flip,"reverse_exit_ns"]
        first.loc[flip,"last_px"] = trigger.loc[flip,"reverse_exit_px"]
        first.loc[flip,"newleg"] = trigger.loc[flip,"fresh_pnl"]
        first.loc[flip,"counter_to_200_500"] = is_counter.loc[flip] & trigger.loc[flip,"reverse_open"]
    first["policy"] = name
    first["origin_stagnation"] = first.friction
    return first.reset_index()[["policy","origin_id","episode_id","date","split","applicable","origin_stagnation",
                               "tp_ns","tp_px","side","risk","act_lag","choice","attempted_reversal",
                               "counter_to_200_500","newleg","fill_ns","fill_px","exit_time","last_px",
                               "parent_cash","extension","cap_kind","hold_inc","hold_mfe","hold_mae"]]


def account_matrix(trades,plan):
    records = []
    for name,t in trades.groupby("policy"):
        x = plan.copy()
        v = t.set_index("origin_id")
        tp = x.exit_kind.eq("target")
        x["exit_time"] = x.exit_ns.fillna(-1).astype("int64")
        x["extension"] = 0.
        x.loc[tp,"exit_time"] = v.loc[x.loc[tp,"origin_id"],"exit_time"].to_numpy()
        x.loc[tp,"extension"] = v.loc[x.loc[tp,"origin_id"],"extension"].to_numpy()
        x["policy"] = name
        records.append(x.join(ledger(x)))
    return pd.concat(records,ignore_index=True)


def results(trades,accounts):
    report,paired = [],[]
    for (split,name),part in trades.groupby(["split","policy"]):
        known = part.extension.notna()
        common = known & part.hold_inc.notna() & part.applicable
        delta = part.loc[common,"extension"] - part.loc[common,"hold_inc"]
        ci = interval(delta,part.loc[common,"date"])
        targets = part.cap_kind.eq("target")&part.applicable&known
        tail = part.extension>=2*part.risk
        ac = accounts[(accounts.split==split)&(accounts.policy==name)]
        report.append(dict(split=split,policy=name,parent_tp=len(part),eligible=int(part.applicable.sum()),
                           known_tp=int(known.sum()),matched_hold=int(common.sum()),extensions_sum=part.extension.sum(),
                           diff_to_hold=delta.sum(),vs_hold_saved=delta.clip(lower=0).sum(),
                           vs_hold_forfeited=-delta.clip(upper=0).sum(),ci_lo=ci[0],ci_hi=ci[1],
                           counter_original_requests=int(part.attempted_reversal.sum()),
                           reverse_filled=int(part.choice.eq("reverse").sum()),
                           counter_to_200_500=int(part.counter_to_200_500.sum()),fresh_sum=part.newleg.sum(),
                           closes=int(part.choice.isin(["close","one_lot_close"]).sum()),
                           late_actions=int((part.act_lag>0).sum()),loss_vs_tp=int((part.extension<0).sum()),
                           mech_targets_common=int(targets.sum()),kept_2r=int((targets&tail).sum()),
                           schedule=len(ac),accepted_known=int(ac.disposition.eq("known").sum()),
                           unknown=int(ac.disposition.eq("unknown").sum()),
                           displaced=int(ac.disposition.eq("displaced").sum()),
                           frozen=int(ac.disposition.eq("frozen").sum()),
                           cash_known=ac.cash_known.sum()))
        for control in ["old_close","hold30_previous","hold","critic_initial","snapshot","critic_close"]:
            base = accounts[(accounts.split==split)&(accounts.policy==control)]
            a = ac[["decision_ns","date","cash_known"]].merge(base[["decision_ns","cash_known"]],
                              on="decision_ns",suffixes=("","_base"),validate="one_to_one")
            ok = a.cash_known.notna() & a.cash_known_base.notna()
            diff = a.loc[ok,"cash_known"]-a.loc[ok,"cash_known_base"]
            ci = interval(diff, a.loc[ok,"date"])
            paired.append(dict(split=split,policy=name,control=control,n=int(ok.sum()),
                               delta=diff.sum(),mean=diff.mean(),ci_lo=ci[0],ci_hi=ci[1]))
    pd.DataFrame(report).to_csv(OUT/"econ_summary.csv",index=False)
    pd.DataFrame(paired).to_csv(OUT/"econ_paired.csv",index=False)


def at_event(trades, family):
    filename = "econ_confirmed_paths" if family=="confirmed_return" else "econ_visit_paths"
    events = pd.read_parquet(OUT/(filename+".parquet"))
    # An absent C liquidated at the TP checkpoint. Those positions cannot be
    # managed during a later friction episode merely because it occurs in the tape.
    eligible = trades.loc[(trades.policy=="hold") & trades.applicable, "origin_id"]
    events = events[events.origin_id.isin(eligible)]
    # Both event clocks are available at the end of confirmation, including between grid landmarks.
    events["score_trigger"] = True
    if family=="friction":
        predictions = pd.read_parquet(OUT/"visit_forecasts.parquet").query("model=='geometry' and selected")
        events = events.merge(predictions[["episode_id","p_BACK","p_FORWARD"]],how="left",on="episode_id",
                              validate="one_to_one")
        if events[["p_BACK","p_FORWARD"]].isna().any().any():
            raise ValueError("Missing as-of prediction at first friction visit")
        events["score_trigger"] = events.p_BACK-events.p_FORWARD>=MARGIN
    live = events[events.protected_live & events.score_trigger].set_index("origin_id")
    rows = []
    for action in ["close","reverse"]:
        d = trades[trades.policy=="hold"].set_index("origin_id").copy()
        np.testing.assert_allclose(d.loc[live.index,"hold_inc"],live.hold_inc,equal_nan=True)
        d["policy"] = family+"_"+action
        d["act_lag"] = d.act_lag.astype(float)
        d.loc[live.index,"act_lag"] = live.lag_min
        d.loc[live.index,"fill_ns"] = live.decision_fill_ns
        d.loc[live.index,"fill_px"] = live.decision_price
        if action=="close":
            d.loc[live.index,"choice"] = "close"
            d.loc[live.index,"extension"] = live.close_inc
            d.loc[live.index,"exit_time"] = live.decision_fill_ns
            d.loc[live.index,"last_px"] = live.decision_price
        else:
            d.loc[live.index,"choice"] = np.where(live.reverse_open,"reverse",
                                         np.where(live.reversal_size==1,"one_lot_close","unknown_reverse"))
            d.loc[live.index,"extension"] = live.reverse_inc
            d.loc[live.index,"newleg"] = live.fresh_pnl
            d.loc[live.index,"exit_time"] = live.reverse_exit_ns
            d.loc[live.index,"last_px"] = live.reverse_exit_px
            d.loc[live.index,"attempted_reversal"] = True
            d.loc[live.index,"counter_to_200_500"] = live.reverse_open & live.aligned200.eq(1) & live.aligned500.eq(1)
        rows.append(d.reset_index())
    count = []
    for split,part in events.groupby("split"):
        open_at_event = part[part.protected_live]
        reachable = open_at_event[open_at_event.score_trigger]
        common = reachable.dropna(subset=["close_inc","reverse_inc","hold_inc"])
        for action in ["close","reverse"]:
            delta = common[action+"_inc"]-common.hold_inc
            lo,hi = interval(delta,common.date)
            count.append(dict(split=split,action=action,confirmed=len(part),protected_open=len(open_at_event),
                              triggered=len(reachable),
                              n_common=len(common),delta_sum=delta.sum(),mean=delta.mean(),ci_lo=lo,ci_hi=hi,
                              fresh_unit_fills=common.reverse_open.sum() if action=="reverse" else 0,
                              fresh_unit_pnl=common.fresh_pnl.sum() if action=="reverse" else 0.))
    pd.DataFrame(count).to_csv(OUT/("econ_"+family+".csv"),index=False)
    return pd.concat(rows,ignore_index=True)


def score(with_late=False):
    p = pd.read_parquet(OUT/"econ_paths.parquet")
    pred = pd.read_parquet(OUT/"predictions.parquet")
    cpkey = ["episode_id","checkpoint_ns"]
    xy = pd.read_parquet(OUT/"checkpoints.parquet",columns=cpkey+["friction"])
    frames = []
    for m in ["clock","snapshot","critic"]:
        pr = pred[pred.model==m][cpkey+["p_return","p_continue","p_neither"]]
        g = p.merge(xy,on=cpkey,how="left",validate="many_to_one",indicator="_app")
        g = g.merge(pr,on=cpkey,how="left",validate="many_to_one")
        if ((g._app=="both")!=g.p_return.notna()).any():
            raise ValueError(f"incomplete as-of forecasts: {m}")
        g["model"] = m
        frames.append(g)
    if with_late:
        pr = pd.read_parquet(OUT/"late_predictions.parquet")[cpkey+["p_back","p_forward"]]
        g = p.merge(pr,on=cpkey,how="left",validate="many_to_one").rename(
            columns={"p_back":"p_return","p_forward":"p_continue"})
        g = g.merge(xy,on=cpkey,how="left",validate="many_to_one")
        g["model"] = "late_state"
        present = lambda frame: frame.loc[frame.lag_min==0,["origin_id","p_return"]].set_index("origin_id").p_return.notna()
        assert present(g).equals(present(frames[-1]))
        frames.append(g)
    joined = pd.concat(frames,ignore_index=True)
    plans = [("old_close","legacy_close",None,False),("delayed_close","delayed_close",None,False),
             ("hold","hold",None,False),("hold_all","hold",None,False),
             ("clock","close","clock",False),("snapshot","close","snapshot",False),
             ("critic_initial","close","critic",True),("critic_close","close","critic",False),
             ("critic_reverse","reverse","critic",False),("critic_counter","countertrend","critic",False),
             ("critic_revision_close","close","critic",False,True),
             ("critic_revision_reverse","reverse","critic",False,True)]
    if with_late:
        plans.extend([("late_state_initial","close","late_state",True),
                      ("late_state_close","close","late_state",False),
                      ("late_state_reverse","reverse","late_state",False)])
    trades = pd.concat([evaluate_policy(joined,*spec) for spec in plans],ignore_index=True)
    legacy = pd.read_parquet(PARENT/"prearmed.parquet").query("h==30 and rscale==1 and exit_kind=='target'")
    v = trades[trades.policy=="hold_all"].merge(legacy[["origin_id","hold","same_exit_ns"]],
                                                on="origin_id",validate="one_to_one")
    assert len(v)==len(legacy)
    v["policy"],v["choice"] = "hold30_previous","hold30"
    v["extension"],v["exit_time"],v["fill_ns"] = v.hold,v.same_exit_ns,v.same_exit_ns
    v["last_px"] = v["fill_px"] = v.tp_px+v.side*v.hold
    trades = pd.concat([trades,v[trades.columns]],ignore_index=True)
    if (OUT/"econ_confirmed_paths.parquet").is_file():
        trades = pd.concat([trades,at_event(trades,"confirmed_return")],ignore_index=True)
    if (OUT/"econ_visit_paths.parquet").is_file():
        trades = pd.concat([trades,at_event(trades,"friction")],ignore_index=True)
    accounts = account_matrix(trades,parent_schedule())
    trades.to_parquet(OUT/"econ_trades.parquet",index=False)
    accounts.to_parquet(OUT/"econ_accounts.parquet",index=False)
    results(trades,accounts)
    contract = {
        "source":"previous joint_favorable parent schedule; original targets/prices retained",
        "units":"USD per ounce; one unit; observed native GC best sides, zero added commission",
        "deadline":"90 minutes from original TP, hard NY session boundary",
        "parent_protection":"measured from original TP liquidation quote: adverse 1 and favorable 4 initial structural risk units",
        "fresh_protection":"same distances measured from opposite unit's actual executable fill, same original deadline",
        "native_order":"100 ms after observed checkpoint or barrier trigger, at most 1 second; timer from deadline",
        "reverse":"two visible units on liquidation side; one visible unit flattens; unsupported observation/exit unknown",
        "no_c":"protected strategies with causal eligibility shadow the original exit before its price is known and close at +100 ms if C unavailable",
        "old_close":"historical prearmed fill; hold_all never checks C; hold30_previous reuses historical independent 30-minute prearmed 1R/2R from fresh-side quote",
        "clock_min":LAGS, "minimum_return_minus_continue":MARGIN,
        "late_state":"p_back - p_forward uses last 5 minutes state at the original 90-minute horizon",
        "revision_only":"exploratory after primary evaluation; p_return must rise >=0.10 from initial and satisfy the ordinary margin",
        "confirmed_return":"first 30 confirmed seconds back through B, action only while still held and supported",
        "friction":"first sustained visit, frozen geometry release probability BACK minus FORWARD >=0.20",
        "ledger":"first missing held/parent outcome freezes subsequent entries for the trading date; slot conflict before known exit displaces",
        "inference":"exploratory on familiar archive; day bootstrap for paired known rows; funding excluded for censored actions",
    }
    (OUT/"econ_contract.json").write_text(json.dumps(contract,indent=2),encoding="utf8")
    print(pd.read_csv(OUT/"econ_summary.csv").query("split=='test'")[[
        "policy","parent_tp","eligible","known_tp","extensions_sum","diff_to_hold","reverse_filled",
        "late_actions","kept_2r","schedule","unknown","displaced","cash_known"]].to_string(index=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=["paths","confirmed","visit","score","all"],default="all")
    parser.add_argument("--with-late",action="store_true",help="include exploratory late market-state hypotheses")
    args = parser.parse_args()
    for stage in ("paths","confirmed","visit"):
        if args.stage in (stage,"all"):
            build(stage)
    if args.stage in ("score","all"):
        score(args.with_late)
