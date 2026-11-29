"""Sealed evidence for the departure and retest of a previously published GC zone."""
import argparse
import hashlib
import json
from datetime import timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.adaptive_poi_route.replay import evaluate_arm
from experiments.adaptive_poi_route.visual import dt, price_trace, save_json, shadow
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at


DATA = Path(__file__).resolve().parents[2] / "research_results/poi_return_trend"
OUT = DATA / "visual"
NS = 10**9
MINUTE = 60 * NS
CAUSAL = ["event_id", "day", "symbol", "split", "bank", "source", "kind", "center", "side",
          "origin_ns", "deadline_ns", "published_ns", "prior_days", "prior_births", "touch_ns",
          "depart_ns", "depart_side", "clock", "next_clock","phase","prior_60m_visits","prior_60m_dwell_s"]
LABELS = ["return_ns", "resolution_ns", "return_status", "hold_status"]


def private_selection():
    """Blind reviewer sees neutral case IDs, stage, and past-only market measurements."""
    frame = pd.read_parquet(DATA / "events.parquet", columns=CAUSAL + LABELS)
    frame = frame[frame.split.eq("test") & frame.bank.eq("clock")].copy()
    frame["salt"] = frame.event_id.astype(str).apply(lambda k: hashlib.sha256(("poi-ret-v1:" + k).encode()).hexdigest())
    seen = set()
    chosen = []

    def pick(stage, column, status, mask=None, extra=False):
        candidates = frame[frame[column].eq(status) & ~frame.event_id.isin(seen)]
        if mask is not None:
            candidates = candidates[mask.reindex(candidates.index)]
        if candidates.empty:
            return
        earlier_days = {g["day"] for g in chosen}
        candidates = candidates.assign(used=candidates.day.isin(earlier_days))
        sample = candidates.sort_values(["used", "salt", "event_id"]).iloc[0]
        seen.add(sample.event_id)
        chosen.append(dict(stage=stage, event_id=str(sample.event_id), day=str(sample.day),
                           depart_side=int(sample.depart_side), kind=str(sample.kind),
                           stratum=("mirror " if extra else "") + status, salt=sample.salt))

    pick("departure", "return_status", "RETURN")
    pick("departure", "return_status", "NO_RETURN")
    pick("retest", "hold_status", "HOLD")
    pick("retest", "hold_status", "FAIL")
    pick("retest", "hold_status", "UNRESOLVED")
    pick("departure", "return_status", "GAP")
    for stage, column, status in [("departure","return_status","RETURN"),("retest","hold_status","HOLD")]:
        sides = {v["depart_side"] for v in chosen if v["stage"] == stage}
        if len(sides) == 1:
            pick(stage,column,status,~frame.depart_side.isin(sides),extra=True)
    chosen.sort(key=lambda row: hashlib.sha256(("blind-order:" + row["event_id"]).encode()).digest())
    cases = [dict(case_id=f"r{i:02d}", stage=v["stage"], event_id=v["event_id"]) for i,v in enumerate(chosen,1)]
    save_json(OUT/"cases.json", {"cases": cases})
    save_json(OUT/"selection_reveal.json", {c["case_id"]:v["stratum"] for c,v in zip(cases,chosen)})


def trade_geometry(center, departure, stage):
    if stage == "departure":
        return -departure, center + departure*.50, center + departure*4.
    return departure, center + departure*2., center - departure*2.


def plot_zone(ax, center, target, stop, start, end, published):
    start = max(int(published), int(start))
    if start >= end:
        return
    lim = dt([start, end])
    ax.fill_between(lim, center-.50, center+.50, color="#d5b765", alpha=.19, label="зона ±0.50")
    ax.plot(lim, [center,center], color="#92732e", lw=.8, ls=":")
    for price, color, label in [(target, "#287650", "цель"), (stop, "#ae5148", "отмена")]:
        ax.plot(lim, [price,price], color=color, ls="--", lw=.9, label=label)


def receipt(tape_data, row, side, signal, target, stop):
    result = evaluate_arm(tape_data, signal, side, int(row.deadline_ns), target=target, stop=stop)
    raw,t,bid,ask,segment = tape_data
    if result["known"]:
        assert result["entry_ns"] == signal + NS//10
        assert result["exit_ns"] == result["trigger_ns"] + NS//10
        i = index_at(raw,t,segment,result["entry_ns"])
        j = index_at(raw,t,segment,result["exit_ns"])
        assert i >= 0 and j >= i and segment[i] == segment[j]
        entry = (ask if side==1 else bid)[i]/10.
        exit_px = (bid if side==1 else ask)[j]/10.
        np.testing.assert_allclose([entry,exit_px,side*(exit_px-entry)],
                                   [result["entry_px"],result["exit_px"],result["pnl"]])
        trigger=index_at(raw,t,segment,result["trigger_ns"])
        if trigger>=0:
            result["trigger_liquidation_px"]=float((bid if side==1 else ask)[trigger]/10.)
    return {k:(v if np.isfinite(v) else None) if isinstance(v,float) else v for k,v in result.items()}


def native_mid_outcome(td, row, stage, signal):
    raw,t,bid,ask,seg=td
    i=index_at(raw,t,seg,signal)
    stop=t.searchsorted(int(row.deadline_ns),"left")
    cuts=np.flatnonzero(seg[i:stop]!=seg[i])
    wall=index_at(raw,t,seg,int(row.deadline_ns)-1)
    full=not len(cuts) and wall>=0 and seg[wall]==seg[i]
    if len(cuts):
        stop=i+int(cuts[0])
    values=(bid[i+1:stop]+ask[i+1:stop])-round(float(row.center)*20)
    if stage=="departure":
        touch=np.abs(values)<=10
        jumped=values*row.depart_side < -10
        observable=np.flatnonzero(touch | jumped)
        if len(observable):
            j=observable[0]
            return ("RETURN",int(t[i+1+j])) if touch[j] else ("JUMP",-1)
        return ("NO_RETURN" if full else "GAP"),-1
    hit=np.flatnonzero(np.abs(values)>=40)
    if len(hit):
        j=hit[0]
        return ("HOLD" if values[j]*row.depart_side>0 else "FAIL"),int(t[i+1+j])
    return ("UNRESOLVED" if full else "GAP"),-1


def render(case, row, future=None):
    stage = case["stage"]
    signal = int(row.depart_ns if stage == "departure" else row.return_ns)
    date = str(row.day)
    deadline = int(row.deadline_ns)
    side,target,stop = trade_geometry(float(row.center),int(row.depart_side),stage)
    assert row.published_ns <= row.origin_ns <= row.touch_ns <= row.depart_ns <= signal < deadline
    td = tape(date)
    raw,t,bid,ask,segment = td
    i = index_at(raw,t,segment,signal)
    assert i >= 0
    if future is None:
        td = (raw[:raw.searchsorted(signal,"right")], t[:i+1], bid[:i+1], ask[:i+1], segment[:i+1])
        raw,t,bid,ask,segment = td
    pre_t,pre_b,pre_a,pre_s = t[:i+1],bid[:i+1],ask[:i+1],segment[:i+1]
    mid = (pre_b+pre_a)/20.
    supported = pre_s == pre_s[-1]
    left = signal - 20*MINUTE
    decision_bid,decision_ask = bid[i]/10.,ask[i]/10.
    executable = decision_ask if side==1 else decision_bid
    figure, axes = plt.subplots(2 if future is None else 3, 1,
                                figsize=(10,6.8 if future is None else 8.5), layout="constrained")
    main, zoom = axes[:2]
    price_trace(main,pre_t[supported],mid[supported],left,signal,"#2d4454")
    plot_zone(main,row.center,target,stop,left,signal,row.published_ns)
    interval = np.arange(left, signal+1, 30*NS, dtype=np.int64)
    lines = local_averages(date,str(row.symbol),raw[:raw.searchsorted(signal,"right")],pre_t,mid,pre_s,interval)
    for col,color,label in [("sma20","#8c5eac","SMA 20m"),("vwap20","#087f8e","VWAP 20m")]:
        main.plot(dt(interval),lines[col],lw=1.1,color=color,label=label)
    for key,label,mark in [("touch_ns","касание","o"),("depart_ns","уход","s")]:
        ts=int(row[key])
        if left<=ts<=signal:
            idx=pre_t.searchsorted(ts,"right")-1
            main.scatter(dt(ts),mid[idx],s=36,marker=mark,color="#ab7c42",zorder=4,label=label)
    main.scatter(dt(signal),mid[-1],s=34,color="#192f39",label="решение",zorder=4)
    main.set(xlim=(dt(left),dt(signal+2*NS)),ylabel="USD/oz",title="Двадцать минут до решения · midpoint и опубликованные средние")
    main.legend(fontsize=7,ncol=4,loc="best")
    info=dict(case_id=case["case_id"],event_id=case["event_id"],stage=stage,day=date,side=int(side),signal_ns=signal,
              deadline_ns=deadline,center=float(row.center),target=float(target),stop=float(stop),bid=float(decision_bid),
              ask=float(decision_ask),source=str(row.source),kind=str(row.kind),prior_days=int(row.prior_days),
              prior_births=int(row.prior_births),published_ns=int(row.published_ns),depart_side=int(row.depart_side),
              next_clock=str(row.next_clock),origin_clock=str(row.clock),phase=str(row.phase),
              prior_visits=float(row.prior_60m_visits) if np.isfinite(row.prior_60m_visits) else None,
              departure_elapsed_s=(signal-int(row.depart_ns))/NS,
              sma20=float(lines.sma20.iloc[-1]) if np.isfinite(lines.sma20.iloc[-1]) else None,
              vwap20=float(lines.vwap20.iloc[-1]) if np.isfinite(lines.vwap20.iloc[-1]) else None)
    if future is None:
        zoom_start=signal-100*NS
        price_trace(zoom,pre_t[supported],pre_b[supported]/10.,zoom_start,signal,"#26786b")
        price_trace(zoom,pre_t[supported],pre_a[supported]/10.,zoom_start,signal,"#b24d4d")
        plot_zone(zoom,row.center,target,stop,zoom_start,signal,row.published_ns)
        zoom.set(xlim=(dt(zoom_start),dt(signal+NS)),ylabel="USD/oz",title="Последние 100 секунд · bid зелёный, ask красный")
    else:
        result=receipt(td,row,side,signal,target,stop)
        opposite=receipt(td,row,-side,signal,stop,target)
        info.update(trade=result,opposite=opposite)
        status=future.return_status if stage=="departure" else future.hold_status
        end=int(future.return_ns if stage=="departure" else future.resolution_ns)
        assert native_mid_outcome(td,row,stage,signal)==(status,end)
        info.update(semantic_status=str(status),semantic_ns=end)
        if result["entry_px"] is not None:
            info.update(shadow(t,bid,ask,segment,result["entry_ns"],result["entry_px"],side,target,stop,deadline))
        outcome_panels(axes[1:],td,row,signal,side,target,stop,end,status,result)
    name="возврат после ухода" if stage=="departure" else "удержание после ретеста"
    direction="LONG" if side==1 else "SHORT"
    figure.suptitle(f"{case['case_id']} · {row.symbol} · {dt(signal):%d.%m.%Y %H:%M:%S} UTC · {name} · {direction}",fontsize=14)
    figure.supxlabel(f"Центр {row.center:.2f} · {row.source} / {row.kind} · подтверждений по датам {int(row.prior_days)} · "
                     f"{row.clock} → {row.next_clock}, осталось {(deadline-signal)/MINUTE:.1f} мин\n"
                     f"Bid/ask {decision_bid:.2f} / {decision_ask:.2f} · цель {target:.2f} · отмена {stop:.2f} · "
                     f"расстояние от стороны открытия до защиты {side*(executable-stop):.2f} USD/oz",fontsize=9)
    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S",tz=timezone.utc))
        ax.grid(axis="y",alpha=.15)
        ax.spines[["top","right"]].set_visible(False)
    folder=OUT/("prefix" if future is None else "reveal")
    folder.mkdir(parents=True,exist_ok=True)
    figure.savefig(folder/(case["case_id"]+".png"),dpi=120)
    plt.close(figure)
    return info


def outcome_panels(axes,td,row,signal,side,target,stop,end,status,result):
    _,t,bid,ask,seg=td
    i=t.searchsorted(signal,"right")-1
    horizon=max(int(row.deadline_ns),int(result["exit_ns"]))
    limit=t.searchsorted(horizon,"right")
    breaks=np.flatnonzero(seg[i:limit]!=seg[i])
    if len(breaks):
        limit=i+int(breaks[0])
    tt=t[i:limit]
    mid=(bid[i:limit]+ask[i:limit])/20.
    close=(bid if side==1 else ask)[i:limit]/10.
    early=min(horizon,max(signal+45*NS,min(signal+6*MINUTE,max(signal,end,result["exit_ns"])+15*NS)))
    for ax,until,label in zip(axes,[early,horizon],["После решения, вблизи","Весь путь до календарного ориентира"]):
        price_trace(ax,tt,mid,signal,until,"#78838a")
        price_trace(ax,tt,close,signal,until,"#255a70")
        plot_zone(ax,row.center,target,stop,signal,until,row.published_ns)
        if len(breaks) and tt[-1]<until:
            ax.axvspan(dt(tt[-1]),dt(until),color="#999",alpha=.16,label="нет непрерывного покрытия")
        if signal<=end<=until:
            k=tt.searchsorted(end,"right")-1
            if k>=0:ax.scatter(dt(end),mid[k],marker="o",s=45,color="#be891f",label=str(status),zorder=4)
        if result["known"] and result["exit_ns"]<=until:
            ax.scatter(dt(result["exit_ns"]),result["exit_px"],s=60,marker="X",color="#5a3683",zorder=5,
                       label=f"{result['status']} {result['pnl']:+.2f}")
        ax.set(xlim=(dt(signal),dt(until)),title=label,ylabel="USD/oz")
        ax.legend(loc="best",ncol=4,fontsize=7)


def local_averages(day,symbol,raw,t,mid,seg,moments):
    from .trend import averages, source
    trades=source(day,symbol)[-1]
    trades=trades[trades.ts_recv <= moments[-1]]
    midnight=pd.Timestamp(day,tz="UTC").value
    return averages(raw,t,mid,seg,trades,midnight,moments)


def run(phase):
    OUT.mkdir(parents=True,exist_ok=True)
    if phase=="prefix" and not (OUT/"cases.json").exists():
        private_selection()
    if phase=="reveal" and not (OUT/"blind_review.json").is_file():
        raise ValueError("Seal decision-time review before revealing the future")
    cases=json.loads((OUT/"cases.json").read_text(encoding="utf8"))["cases"]
    rows=[]
    for case in cases:
        columns=CAUSAL.copy()
        if case["stage"]=="retest":
            columns.append("return_ns")
        path=DATA/"events.parquet"
        data=pd.read_parquet(path,columns=columns)
        row=data[data.event_id.astype(str).eq(case["event_id"])].iloc[0]
        future=None
        if phase=="reveal":
            labels=pd.read_parquet(path,columns=["event_id",*LABELS])
            future=labels[labels.event_id.astype(str).eq(case["event_id"])].iloc[0]
        rows.append(render(case,row,future))
    save_json(OUT/(phase+"_facts.json"),rows)
    if phase=="reveal":
        returned_risk()


def returned_risk():
    columns=["day","split","bank","return_status","return_max_excursion","return_elapsed_s"]
    all_rows=pd.read_parquet(DATA/"events.parquet",columns=columns)
    returned=all_rows.query("split=='test' and bank=='clock' and return_status=='RETURN'")
    peaks=returned.return_max_excursion
    assert not peaks.isna().any()
    save_json(OUT/"returned_risk.json",{
        "denominator":"late clock-map departures of at least 2 USD followed by an observed actual return",
        "returns":len(returned),"days":int(returned.day.nunique()),
        "excursion_before_return_usd_from_center":{
            "median":float(peaks.median()),"q75":float(peaks.quantile(.75)),
            "at_least_4":int((peaks>=4.).sum()),"at_least_8":int((peaks>=8.).sum())},
        "return_after_10min_or_later":int(returned.return_elapsed_s.ge(600.).sum())})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["prefix","reveal"])
    run(parser.parse_args().phase)
