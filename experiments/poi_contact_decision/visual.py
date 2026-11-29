"""Render blind decisions and independently price both continuations on native BBO."""
from pathlib import Path
import argparse
import hashlib
import html
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.renko_passage_atlas.visual_atlas import book, sample_extrema, style, utc, window
from experiments.renko_passage_atlas.paths import archive

DATA = ROOT / "research_results/poi_contact_decision"
OUT = DATA / "visual"
RENKO = ROOT / "research_results/renko_passage_atlas"
NS = 10**9
DELAY = NS // 10
INK, TEAL, GOLD, RED = "#243749", "#007f77", "#ab691b", "#b34d40"


def choose(rows):
    frame = rows.loc[rows.fold_id.ge(0) & rows.eligible].sort_values(["signal_ns", "origin_id"]).copy()
    frame["paired"] = frame.close_cash - frame.hold_cash
    chosen, missing, dates = {}, [], set()

    def select(label, subset):
        pool = subset[~subset.date.isin(dates)]
        if pool.empty:
            missing.append(label)
        else:
            row = pool.iloc[0]
            chosen[int(row.origin_id)] = label
            dates.add(row.date)

    known = frame.dropna(subset=["paired"])
    select("Наибольшая выгода раннего закрытия", known.sort_values("paired", ascending=False, kind="stable"))
    select("Наибольшая выгода удержания", known.sort_values("paired", kind="stable"))
    select("Неполная лента после доступного действия", frame[frame.hold_cash.isna() | frame.close_cash.isna()])
    timer = known[known.hold_trigger_ns.eq(known.entry_ns + 900 * NS)]
    select("Удержание до штатного таймера", timer.iloc[(timer.paired-timer.paired.median()).abs().argsort(kind="stable")])
    # Request the missing side first, then prefer an underwater contact on that side.
    included = frame[frame.origin_id.isin(chosen)]
    desired = 1 if included.side.eq(1).sum() <= included.side.eq(-1).sum() else -1
    side = known[known.side.eq(desired)]
    underwater = side[side.mark.lt(0)]
    select("Касание при отрицательной переоценке" if not underwater.empty else "Пример противоположной стороны",
           underwater.iloc[(underwater.mark-underwater.mark.median()).abs().argsort(kind="stable")]
           if not underwater.empty else side)
    median = known.paired.median()
    select("Около медианы разницы действий", known.iloc[(known.paired-median).abs().argsort(kind="stable")])
    order = sorted(chosen, key=lambda x: hashlib.sha256(f"first GC contact 2026 {x}".encode()).digest())
    return frame.set_index("origin_id",drop=False).loc[order].assign(selection=[chosen[i] for i in order]), missing


def at(t, value, ns):
    assert t[0] <= ns <= t[-1]
    return value[t.searchsorted(ns, side="right")-1]


def execution(row, bids):
    """A vector reconstruction using physical quotes and exact integer price boundaries."""
    t,b,a = bids
    entry, decision, sign = int(row.entry_ns), int(row.decision_ns), int(row.side)
    paid = int(at(t,a if sign==1 else b,entry))
    bid_at = int(at(t,b,entry))
    ask_at = int(at(t,a,entry))
    np.testing.assert_allclose([bid_at/NS,ask_at/NS],[row.entry_bid,row.entry_ask],atol=1e-8,rtol=0)
    level = int(round(row.level*NS))
    assert sign*(bid_at+ask_at-2*level)<0
    stop = int(t.searchsorted(min(t[-1], entry + 900*NS),side="right"))
    start = int(t.searchsorted(entry,side="right"))
    contact = np.flatnonzero(sign*(b[start:stop]+a[start:stop]-2*level)>=0)
    assert len(contact)>0 and t[start+contact[0]]==decision and decision>entry
    mark = sign*((b if sign==1 else a)-paid)
    prefix = np.r_[at(t,mark,entry),mark[start:stop]]
    stamps = np.r_[entry,t[start:stop]]
    meets = np.flatnonzero((prefix>=8*NS)|(prefix<=-4*NS))
    if len(meets):
        hit = int(meets[0])
        trigger = int(stamps[hit])
        reason = "TP" if prefix[hit]>=8*NS else "SL"
    elif entry + 900*NS <= t[-1]:
        trigger = entry+900*NS
        reason = "TIMER"
    else:
        trigger = -1
        reason = "UNKNOWN"
    assert int(row.hold_trigger_ns)==trigger and (trigger<0 or decision<trigger)
    for request, exit_ns, cash in [(decision,row.close_exit_ns,row.close_cash),
                                    (trigger,row.hold_exit_ns,row.hold_cash)]:
        filled = request>=0 and request+DELAY<=t[-1]
        assert (int(exit_ns)>=0)==filled and pd.notna(cash)==filled
        if filled:
            assert int(exit_ns)==request+DELAY
            np.testing.assert_allclose(cash,at(t,mark,int(exit_ns))/NS,atol=1e-8,rtol=0)
    np.testing.assert_allclose([at(t,mark,decision)/NS,
                                (at(t,a,decision)-at(t,b,decision))/NS],
                               [row.mark,row.spread],atol=1e-8,rtol=0)
    return paid,mark,reason


def check_frozen_level(row, q, events):
    t,b,a=q
    prior=str((pd.Timestamp(row.date)-pd.offsets.BDay(1)).date())
    frozen=events[events.date.isin([prior,str(row.date)]) & events.symbol.eq(row.symbol)
                  & events.available_ns.le(row.signal_ns)]
    coords=(frozen.level.to_numpy()*NS).round().astype("int64")
    signal_mid2=int(at(t,b,row.signal_ns))+int(at(t,a,row.signal_ns))
    ahead=coords[row.side*(2*coords-signal_mid2)>0]
    assert len(ahead)>0
    closest=ahead.min() if row.side==1 else ahead.max()
    assert int(closest)==int(round(row.level*NS))


def stamp(ns):
    return utc(ns).strftime("%H:%M:%S.%f")


def step(ax,t,y,reference,unit,color,label,linewidth=1.15):
    ix=sample_extrema(t,y)
    ax.step((t[ix]-reference)/unit,y[ix],where="post",color=color,lw=linewidth,label=label)


def prefix_chart(key,row,q,paid,mark,events):
    t,b,a=q
    entry,decision = int(row.entry_ns),int(row.decision_ns)
    begin = max(int(t[0]),entry-120*NS)
    tx,bp = window(t,b,begin,decision)
    _,ap = window(t,a,begin,decision)
    fig=plt.figure(figsize=(9.4,5.6),layout="constrained")
    grid=fig.add_gridspec(2,2,height_ratios=[1.28,1],width_ratios=[3.4,1.42])
    price, pnl, info = fig.add_subplot(grid[0,0]),fig.add_subplot(grid[1,0]),fig.add_subplot(grid[:,1])
    side = "LONG" if row.side==1 else "SHORT"
    fig.suptitle(f"{key}   {side}  ·  {row.symbol}  ·  {utc(decision):%d.%m.%Y}   {stamp(decision)} UTC",
                 fontsize=13,ha="left",x=.02,fontweight="bold",color=INK)
    for v,c,l in [(bp/NS,INK,"Bid"),(ap/NS,"#79a8b8","Ask")]:
        step(price,tx,v,decision,NS,c,l)
    local = events[events.available_ns.between(begin,decision)&events.segment_start.eq(row.segment_start)
                   & events.symbol.eq(row.symbol) & events.scale.eq(row.scale)]
    for dr,sym in [(1,"^"),(-1,"v")]:
        turned=local[local.direction.eq(dr)]
        price.scatter((turned.available_ns-decision)/NS,turned.level,s=30,marker=sym,
                      linewidths=.4,edgecolor="white",color=GOLD,zorder=4)
    price.plot([(row.signal_ns-decision)/NS,0],[row.level]*2,ls="--",color=GOLD,lw=1.4,label="Уровень на входе")
    price.axvline((entry-decision)/NS,color=TEAL,lw=1,ls=":")
    price.scatter([(entry-decision)/NS],[paid/NS],s=33,color=TEAL,zorder=5)
    price.set_ylabel("Цена GC, USD/oz")
    price.set_xlabel("Секунды до решения")
    price.legend(loc="best",ncol=3,fontsize=8)
    times,liq=window(t,mark,entry,decision)
    liq=liq/NS
    step(pnl,times,liq,entry,NS,TEAL,"Переоценка")
    pnl.scatter([(decision-entry)/NS],[liq[-1]],s=32,color=INK,zorder=3)
    pnl.axhline(0,color="#778591",ls=":",lw=.8)
    pnl.set_xlabel("Секунды после исполнения входа")
    pnl.set_ylabel("Выход по книге, USD/oz")
    for ax in [price,pnl]:
        style(ax)
    info.axis("off")
    info.text(.01,.97,"Позиция при касании",fontsize=12,color=INK,fontweight="bold",va="top")
    text=(f"Вход {stamp(entry)} UTC\nЦена исполнения {paid/NS:.2f}\n"
          f"Цель +8 · защита −4 USD/oz\nТаймер 900 с от входа\n\n"
          f"POI {row.level:.2f} · Re {row.scale:g}\n"
          f"До касания {(decision-entry)/NS:.4f} с\n"
          f"Bid {bp[-1]/NS:.2f} · ask {ap[-1]/NS:.2f}\nСпред {row.spread:.2f}\n\n"
          f"Переоценка {row.mark:+.2f}\nМаксимум {liq.max():+.2f}\nМинимум {liq.min():+.2f}\n\n"
          "▲ ▼ ранее подтверждённые\nповороты шага открытия.\n"
          "Закрытие исполняется через\n100 мс. Одна единица.")
    info.text(.01,.89,text,va="top",fontsize=9.3,linespacing=1.39,color=INK)
    fig.savefig(OUT/"prefix"/f"{key}.png",dpi=140)
    plt.close(fig)


def outcome_chart(key,row,q,mark,reason):
    t,b,a=q
    entry,decision=int(row.entry_ns),int(row.decision_ns)
    stop = (min(int(t[-1]),int(row.hold_exit_ns)+NS)
            if row.hold_exit_ns>=0 else min(int(t[-1]),entry+900*NS+DELAY))
    tx,v=window(t,mark,entry,stop)
    fig,(ax,zoom)=plt.subplots(2,1,figsize=(8.5,5.6),layout="constrained",gridspec_kw={"height_ratios":[1.35,1]})
    fig.suptitle(f"{key}   {('LONG' if row.side==1 else 'SHORT')}  ·  выходы после решения",fontweight="bold",color=INK)
    step(ax,tx,v/NS,entry,NS,INK,"Переоценка")
    for limit in [-4,8]:
        ax.axhline(limit,color="#7b8686",ls="--",lw=.9)
        ax.text(.995,limit,f"{limit:+d}",ha="right",va="bottom",transform=ax.get_yaxis_transform(),fontsize=8)
    ax.axvline((decision-entry)/NS,color=GOLD,lw=1,ls=":")
    ax.set_xlabel("Секунды после исполнения входа")
    ax.set_ylabel("USD/oz")
    for tag,ts,cash,c,sym in [("Закрыть при касании",row.close_exit_ns,row.close_cash,TEAL,"o"),
                                (f"Держать · {reason}",row.hold_exit_ns,row.hold_cash,RED,"X")]:
        if ts>=0:
            ax.scatter([(ts-entry)/NS],[cash],s=65,color=c,marker=sym,label=f"{tag} {cash:+.2f}",edgecolor="white",lw=.7,zorder=4)
        else:
            ax.plot([],[],ls="",marker=sym,color=c,label=f"{tag} · нет исполнения")
    if reason=="UNKNOWN" or row.hold_exit_ns<0:
        ax.axvline((stop-entry)/NS,color=RED,ls="--",label="Граница наблюдения")
    ax.legend(fontsize=8,loc="best")
    zt,zv=window(t,mark,max(entry,decision-NS//4),min(int(t[-1]),decision+NS//4))
    step(zoom,zt,zv/NS,decision,NS/1000,INK,"Исполнимая переоценка")
    zoom.axvline(0,lw=1,ls=":",color=GOLD,label="Касание")
    if row.close_exit_ns>=0:
        zoom.axvline(100,lw=.8,ls=":",color=TEAL)
        zoom.scatter([100],[row.close_cash],s=40,color=TEAL,zorder=4,label="Исполнение CLOSE")
    zoom.set_xlabel("Миллисекунды от касания POI")
    zoom.set_ylabel("USD/oz")
    zoom.legend(loc="best",fontsize=8)
    for axis in [ax,zoom]:
        style(axis)
    fig.savefig(OUT/"outcome"/f"{key}.png",dpi=140)
    plt.close(fig)


def save_json(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def web_index(cases):
    def cash(v):
        return f"{v:+.2f}" if v is not None else "исход неизвестен"
    cards=[]
    for c in cases:
        key=c["case_id"]
        action=c.get("model_action","ещё не рассчитано")
        admission = {True: "Вход принят на счёте.", False: "В этот момент счёт уже занимала другая позиция."}.get(c.get("model_admitted"), "")
        cards.append(f'''<article><h2>{key} · {c["side"]} · {html.escape(c["day"])}</h2>
<a href="prefix/{key}.png"><img loading="lazy" src="prefix/{key}.png" alt="Позиция до касания POI"></a>
<details><summary>Показать, что произошло</summary><p>{html.escape(c["selection"])}. CLOSE {cash(c["close_cash"])} · HOLD {cash(c["hold_cash"])} USD/oz · выбор модели для этого предложения {action}. {admission}</p>
<a href="outcome/{key}.png"><img loading="lazy" src="outcome/{key}.png" alt="Исполнимая переоценка и оба выхода"></a></details></article>''')
    (OUT/"index.html").write_text('''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Выход у POI · GC</title>
<style>*{box-sizing:border-box}body{background:#f7f8f4;color:#203544;max-width:1060px;margin:32px auto;padding:0 16px;font:16px/1.55 system-ui}h1{line-height:1.12;font-size:clamp(27px,5vw,44px)}h2{font-size:20px}article{border-top:1px solid #c8d4d3;margin:28px 0}img{width:100%;height:auto;border-radius:3px}summary{cursor:pointer;color:#07695f;font-weight:bold;padding:10px 0}a{color:#006e60}</style>
<h1>Держать или закрыть у первого POI</h1><p>Сначала рассмотрите котировки, уровень и переоценку на момент касания. Затем раскройте последующий путь и два возможных выхода. Контракт GC, одна единица, цены в USD/oz, время UTC. Примеры отобраны для разбора разных исходов.</p>'''+''.join(cards)+
    '<footer><a href="prefix_cases.json">Снимки решения</a> · <a href="reveal.json">Два исполнения и проверка</a></footer></html>',encoding="utf-8")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model-column",help="named expected-delta column at this decision")
    args=parser.parse_args()
    if args.model_column:
        path=OUT/"reveal.json"
        reveal=json.loads(path.read_text(encoding="utf-8"))
        pred=pd.read_parquet(DATA/"predictions.parquet").set_index("origin_id",verify_integrity=True)
        ledger = pd.read_parquet(DATA/"accounts/history/ledgers.parquet", columns=["origin_id"],
                                 filters=[("policy","==",args.model_column.removeprefix("score_"))])
        accepted = set(ledger.origin_id)
        for case in reveal["cases"]:
            origin=case["origin_id"]
            score=float(pred.at[origin,args.model_column])
            # A mixed numeric row would coerce nanosecond timestamps to float64.
            assert np.isfinite(score) and int(pred.at[origin,"decision_ns"])==case["decision_ns"]
            case.update(model_expected_delta=score,model_action="CLOSE" if score>0 else "HOLD",
                        model_admitted=origin in accepted)
        save_json(path,reveal)
        web_index(reveal["cases"])
        return
    for d in ["prefix","outcome"]:
        (OUT/d).mkdir(parents=True,exist_ok=True)
    origins=pd.read_parquet(DATA/"origins.parquet")
    rows,missing=choose(origins)
    extra = ["origin_id","date","utc_date","symbol","segment_start","signal_ns","side","scale","family"]
    if set(extra)-set(rows):
        source=pd.read_parquet(ROOT/"research_results/gc_weekly_sequence_20261124/data/meta.parquet",columns=extra)
        rows=rows.reset_index(drop=True).merge(source[["origin_id",*sorted(set(extra)-set(rows))]],on="origin_id",validate="one_to_one")
    events=pd.read_parquet(RENKO/"map_events.parquet",columns=["date","available_ns","scale","direction","level","symbol","segment_start"])
    events["date"]=events.date.astype(str)
    catalogue=archive.replay.source_catalog()
    prefix,reveal=[],[]
    for n,row in enumerate(rows.itertuples(index=False),1):
        key=f"c{n:02d}"
        q=book(row,catalogue)
        check_frozen_level(row,q,events)
        paid,mark,reason=execution(row,q)
        prefix_chart(key,row,q,paid,mark,events)
        outcome_chart(key,row,q,mark,reason)
        record=dict(case_id=key,side="LONG" if row.side==1 else "SHORT",origin_id=int(row.origin_id),
                    day=str(row.date),symbol=row.symbol,signal_ns=int(row.signal_ns),entry_ns=int(row.entry_ns),
                    entry_price=paid/NS,level=float(row.level),decision_ns=int(row.decision_ns),
                    decision_second=int(utc(row.decision_ns).hour*3600+utc(row.decision_ns).minute*60+utc(row.decision_ns).second),
                    entry_bid=float(row.entry_bid),entry_ask=float(row.entry_ask),mark=float(row.mark),spread=float(row.spread),
                    prefix=f"prefix/{key}.png")
        prefix.append(record)
        extra=dict(selection=row.selection,reason=reason,hold_trigger_ns=int(row.hold_trigger_ns),
                   hold_exit_ns=int(row.hold_exit_ns),close_exit_ns=int(row.close_exit_ns),support_end_ns=int(q[0][-1]),
                   hold_cash=float(row.hold_cash) if pd.notna(row.hold_cash) else None,
                   close_cash=float(row.close_cash) if pd.notna(row.close_cash) else None,outcome=f"outcome/{key}.png")
        reveal.append({**record,**extra})
    save_json(OUT/"prefix_cases.json",dict(cases=prefix))
    save_json(OUT/"reveal.json",dict(cases=reveal,absent=missing,independent_native_fills_verified=True,
                                      first_level_rebuilt_from_pre_signal_events=True))
    web_index(reveal)
    print("cases",len(prefix),"sides",set(c["side"] for c in prefix), "absent",missing)


if __name__=="__main__":
    main()
