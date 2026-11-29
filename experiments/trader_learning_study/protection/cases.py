"""Deterministic case selection; separate hindsight labels from the blind prefix packet."""
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from paths import OUT, RUN, NS, LATENCY, parent


def utc(n):
    return pd.Timestamp(n,unit="ns",tz="UTC").isoformat() if n>=0 else None


def main():
    out = OUT / "visual"
    for folder in ["prefix","outcome"]:
        (out/folder).mkdir(parents=True,exist_ok=True)
    d = pd.read_parquet(OUT/"decisions.parquet")
    slots = pd.read_parquet(OUT/"accounts.parquet").query("policy=='weekly_model'")
    z = d[d.origin_id.isin(slots.origin_id) & d.decision_ns.ge(0) & d.forecast_delta.notna()].copy()
    z["delta"] = z.cash_protect - z.cash_base
    chosen = {}
    on = z[z.arm & z.delta.notna()]
    for key,i in [("best",on.delta.idxmax()),("worst",on.delta.idxmin())]:
        chosen[i]=key
    off = z[~z.arm & z.delta.notna() & z.side_actual.ne(on.loc[on.delta.idxmax(),"side_actual"])]
    chosen[(off.delta-off.delta.median()).abs().idxmin()] = "opposite_side_median_with_hold"
    missing = z[z.cash_base.isna() & z.cash_protect.notna()]
    if len(missing):
        chosen[missing.index[0]] = "base_censored"
    sample = z.loc[list(chosen)].copy()
    sample["category"] = sample.index.map(chosen)
    sample = sample.iloc[sorted(range(len(sample)),key=lambda i:hashlib.sha256(
                          str(sample.origin_id.iloc[i]).encode()).digest())]
    ref = pd.read_parquet(RUN.parent/"gc_session_trend_20261124/data/opportunities.parquet",
                          columns=["origin_id","segment_start","utc_date"])
    sample = sample.merge(ref,on="origin_id",validate="one_to_one")
    archive = parent.historical.archive
    catalog = archive.replay.source_catalog()
    prefixes,outcomes = [],[]
    for n,p in enumerate(sample.itertuples(),1):
        key = f"c{n:02}"
        lo,hi = archive.session_hours.session_bounds_ns(p.date)
        table = pq.read_table(Path(catalog[p.utc_date][0]["market"])/"quotes.parquet",columns=archive.QCOL,
                     filters=[("available_ns",">=",lo),("available_ns","<",hi)])
        q = {c:table[c].to_numpy() for c in archive.QCOL}
        keep=np.r_[np.diff(q["available_ns"])!=0,True]
        q={c:x[keep] for c,x in q.items()}
        a,b=next((a,b) for a,b in archive.runs(q) if q["available_ns"][a]==p.segment_start)
        t=q["available_ns"][a:b]
        bid=q["bid_nano"][a:b]/NS
        ask=q["ask_nano"][a:b]/NS
        long=p.side_actual==1
        side="LONG" if long else "SHORT"
        entry_idx=t.searchsorted(p.entry_ns,"right")-1
        entry=(ask if long else bid)[entry_idx]
        liquidation=bid if long else ask
        marks=p.side_actual*(liquidation-entry)
        clock=(t-p.entry_ns)/NS
        at=(p.decision_ns-p.entry_ns)/NS
        start=max(0,t.searchsorted(p.entry_ns-10*NS,"right")-1)
        title=f"{key}   GC   {side}   ·   вход {entry:,.2f}   ·   {utc(p.entry_ns)[:19].replace('T',' ')} UTC"
        for future in [False,True]:
            cap=(p.exit_base if p.exit_base>=0 else min(t[-1],p.signal_ns+901*NS)) if future else p.decision_ns
            stop=t.searchsorted(cap,"right")
            # Explicit final as-of marks when an execution clock lies between two quote messages.
            x=np.r_[clock[start:stop],(cap-p.entry_ns)/NS]
            fig,(ax,sub)=plt.subplots(2,1,figsize=(10,5.4),sharex=True,
                                      gridspec_kw={"height_ratios":[3,1]},layout="constrained")
            for axis,series,color in [(ax,marks,"#1d5079"),(sub,ask-bid,"#647358")]:
                y=np.r_[series[start:stop],series[stop-1]]
                axis.step(x,y,where="post",lw=1.25,color=color)
                axis.axvline(0,color="#555555",ls=":",lw=1)
                axis.axvline(at,color="#84491d",ls="--",lw=1.2,label="Решение")
                axis.grid(alpha=.15)
            ax.axhline(0,color="#444",lw=.8,label="Уровень входа")
            ax.axhline(2,color="#789",lw=.8,ls=":",label="Порог +2")
            ax.plot(at,p.mark,"o",color="#84491d",label=f"Откат  {p.mark:+.2f}")
            if future:
                for name,num,value,shape in [("Механика",p.exit_base,p.cash_base,"s"),
                                            ("Защита",p.exit_protect,p.cash_protect,"D")]:
                    if num>=0:
                        ax.plot((num-p.entry_ns)/NS,value,shape,ms=7,label=f"{name}  {value:+.2f}")
            ax.legend(fontsize=8,ncol=3,loc="best")
            ax.set_ylabel("Исполнимая отметка\nUSD/oz")
            sub.set_ylabel("Спред\nUSD/oz")
            sub.set_xlabel("Секунды от входа (до нуля — контекст котировок)")
            fig.suptitle(title,fontsize=13)
            fig.savefig(out/("outcome" if future else "prefix")/f"{key}.png",dpi=145)
            plt.close(fig)
        prefixes.append(dict(case_id=key,side=side,entry_utc=utc(p.entry_ns),
               decision_utc=utc(p.decision_ns),decision_second=int(p.decision_ns//NS%86400),
               entry_price=entry,action_contract="HOLD сохраняет исходное закрытие. Альтернатива ARM включает защиту нуля при следующем пересечении с исполнением через 100 мс, без немедленной ликвидации. Для схемы выбора HOLD/CLOSE/UNKNOWN отдельно укажите фактическое KEEP/ARM/UNKNOWN; CLOSE в числовом опыте отсутствует.",
               risk="Нет фиксированного R или ценового TP. Исходный выход — встречный кирпич или таймер.",
               plot=f"prefix/{key}.png",support="Один проверенный сегмент нативных котировок, ступени между публикациями, до входа — гипотетическая отметка."))
        def price(n):
            return float(liquidation[t.searchsorted(n,"right")-1]) if n>=0 else None
        def cash(v):
            return float(v) if np.isfinite(v) else None
        outcomes.append(dict(case_id=key,origin_id=int(p.origin_id),selection=p.category,
             model="ARM" if p.arm else "KEEP",forecast=float(p.forecast_delta),entry_price=entry,
             decision_ns=int(p.decision_ns),entry_ns=int(p.entry_ns),side=side,base_exit=utc(p.exit_base),
             protection_exit=utc(p.exit_protect),base_cash=cash(p.cash_base),protection_cash=cash(p.cash_protect),
             base_exit_price=price(p.exit_base),protection_exit_price=price(p.exit_protect),
             base_trigger=utc(p.exit_base-LATENCY) if p.exit_base>=0 else None,
             protection_trigger=utc(p.exit_protect-LATENCY) if p.exit_protect>=0 else None,
             plot=f"outcome/{key}.png"))
    for filename,cases in [("prefix_cases.json",prefixes),("reveal.json",outcomes)]:
        (out/filename).write_text(json.dumps({"cases":cases},indent=2,ensure_ascii=False),encoding="utf-8")


if __name__=="__main__":
    main()
