"""Generate segregated prefix and reveal materials for an ENTRY visual audit."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .episodes import NS, load_native
from .kernel import REASON_NAMES, STATUS_NAMES


def save(path, payload):
    # Pandas emits nulls for unsupported metrics; strict JSON only.
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")


def cases(run):
    plans = pd.read_parquet(run / "plans.parquet")
    pool = plans[(plans.zone_fraction == .15) & (plans.target_fraction == .5) &
                 (plans.stop_fraction == .1) & (plans.horizon_s == 540)]
    origins = pd.read_parquet(run / "origins.parquet")
    if (origins.split == "validation").any():
        origins = origins[origins.split == "validation"]
    table = pq.read_table(run / "outcomes.parquet", filters=[
        ("plan_id", "in", pool.plan_id.tolist()), ("date", "in", origins.date.unique().tolist())]).to_pandas()
    table = table.merge(origins[["origin_id","decision_ns"]], on="origin_id")
    keys = ["origin_id", "side", "entry_mode", "decision_ns"]
    hard = table[table.stop_mode == "hard"]
    grace = table[table.stop_mode == "grace"]
    pairs = hard.merge(grace, on=keys, suffixes=("_h","_g"), validate="1:1")
    pairs["delta"] = pairs.net_g-pairs.net_h
    completed = pairs[(pairs.status_g == 1) & (pairs.status_h == 1)]
    median = completed.delta.median()
    selections = [
        ("largest paired gain", completed.sort_values("delta", ascending=False,kind="stable")),
        ("largest paired loss", completed.sort_values("delta",kind="stable")),
        ("support counterexample", pairs[(pairs.status_g == 2) | (pairs.status_h == 2)].sort_values("entry_delay_s_g", na_position="last", kind="stable")),
        ("no entry", pairs[(pairs.status_h==0) & (pairs.status_g==0)]),
        ("LONG favorable only", completed[(completed.side == 1) & completed.favorable_ok_g.fillna(False) & ~completed.strict_ok_g.fillna(False)]),
        ("SHORT paired median", completed[completed.side == -1].assign(distance=(completed.delta-median).abs()).sort_values("distance", kind="stable")),
    ]
    picked, missing, used = [], [], set()
    for purpose, candidates in selections:
        for c in candidates.itertuples(index=False):
            if c.decision_ns in used:
                continue
            used.add(c.decision_ns)
            picked.append((purpose, int(c.origin_id), int(c.plan_id_h), int(c.plan_id_g)))
            break
        else:
            missing.append(purpose)
    picked.sort(key=lambda item: hashlib.sha256(str(item[1:]).encode()).digest())
    return picked, missing, origins.set_index("origin_id"), table.set_index(["origin_id","plan_id"])


def market_plot(ax, day, origin, end):
    start = origin.decision_ns-origin.scale_s*NS
    a = np.searchsorted(day.t_ns, start, "right")-1
    b = np.searchsorted(day.t_ns, end, "right")
    ix = np.arange(max(a,0),b)
    ix = ix[day.segment[ix]==origin.segment]
    times = (day.t_ns[ix]-origin.decision_ns)/NS
    ax.plot(times, day.bid[ix], color="#225088", linewidth=.85, label="Bid")
    ax.plot(times, day.ask[ix], color="#bb6827", linewidth=.75, label="Ask")
    ax.axvline(0,color="#1f2533",linewidth=1,label="Решение")
    ax.axvspan(-origin.scale_s, -origin.scale_s/2, color="#e2e8f2",alpha=.6)
    ax.grid(alpha=.18)
    ax.set_ylabel("USD/oz")
    ax.set_xlabel("Секунды от решения (UTC)")
    ax.ticklabel_format(useOffset=False,axis="y")
    return times[-1]


def barriers(ax, origin, plan, end):
    anchors = [("Верх",origin.upper,"#697689"), ("Низ",origin.lower,"#697689"),
               ("Триггер",plan.entry_level,"#306ab1"), ("Цель",plan.target_level,"#177755"),
               ("Стоп",plan.stop_level,"#b33c36")]
    for title,level,color in anchors:
        ax.hlines(level, -origin.scale_s/2 if title in ("Верх","Низ") else 0,
                  end, color=color, linewidth=1.05, linestyle="--")
        if end==0 and title not in ("Верх","Низ"):
            ax.scatter(0, level,s=32,marker="_",c=color)
    ax.text(.005,1.015, "   ·   ".join(f"{title} {level:.2f}" for title,level,_ in anchors),
            fontsize=9,transform=ax.transAxes)


def prepare(run, out):
    chosen, missing, origins, table = cases(run)
    prefix, reveal = out/"prefix", out/"reveal"
    prefix.mkdir(parents=True,exist_ok=False)
    reveal.mkdir()
    cfg=json.loads((run/"config.json").read_text())
    index, manifest = [], []
    for j,(purpose,idx,pid,gid) in enumerate(chosen,1):
        cid=f"c{j:02d}"
        o=origins.loc[idx]
        h,g = table.loc[(idx,pid)], table.loc[(idx,gid)]
        day=load_native(o.date,max_gap_s=cfg["max_gap_s"])
        side="LONG" if h.side==1 else "SHORT"
        stamp=pd.Timestamp(o.decision_ns,unit="ns",tz="UTC")
        contract=dict(case_id=cid, decision_kind="ENTRY",date=o.date,symbol=o.symbol,
                      decision_second=int((o.decision_ns-stamp.normalize().value)//NS),side=side,
                      lookback_s=int(o.scale_s),risk_unit=float(h.risk_unit),spread=float(o.spread),
                      lower=float(o.lower),upper=float(o.upper),trigger=float(h.entry_level),
                      target=float(h.target_level),stop=float(h.stop_level),confirm_distance=float(h.confirm_distance),
                      entry_mode=h.entry_mode,entry_ttl_s=cfg["entry_ttl_s"],horizon_s=int(h.horizon_s),
                      fee=cfg["fee"],latency_ms=cfg["latency_ms"], strict=cfg["strict"],favorable=cfg["favorable"],
                      units="USD/oz; time UTC",prefix_image=str((prefix/(cid+".png")).resolve()))
        index.append(contract)
        for future in (False,True):
            fig,ax=plt.subplots(figsize=(10.2,4.4))
            end=(cfg["entry_ttl_s"]+int(h.horizon_s)) if future else 0
            last=market_plot(ax,day,o,o.decision_ns+end*NS)
            barriers(ax,o,h,end)
            ax.set_xlim(-o.scale_s, max(end,3))
            if future:
                if last<end-1:
                    ax.axvspan(last,end,color="grey",alpha=.23,label="Поддержка закончилась")
                for plan, name, marker, color in [(h,"Hard","s","#6941a5"),(g,"Grace","D","#b03a72")]:
                    if plan.entry_offset_ns>=0:
                        ax.scatter(plan.entry_offset_ns/NS,plan.entry_price, marker="^",s=44,color="#155c38")
                    if plan.exit_offset_ns>=0:
                        ax.scatter(plan.exit_offset_ns/NS,plan.exit_price,marker=marker,s=40,
                                   facecolors="none",edgecolors=color,label=name+" выход",zorder=5)
            prefix_text="Исход" if future else "До решения"
            fig.suptitle(f"{cid}   {o.symbol}   {side}   |   {stamp:%Y-%m-%d %H:%M:%S} UTC   |   {prefix_text}",fontsize=13,y=.98)
            label="Касание" if h.entry_mode=="touch" else f"Возврат на {h.confirm_distance:.2f}"
            fig.text(.09,.884,f"{label}  ·  спред {o.spread:.2f}  ·  R {h.risk_unit:.2f}  ·  срок заявки {cfg['entry_ttl_s']} с  ·  позиция ≤ {int(h.horizon_s)} с",fontsize=9)
            ax.legend(loc="best",ncol=3,fontsize=7)
            fig.subplots_adjust(top=.79,left=.095,right=.98,bottom=.16)
            fig.savefig((reveal if future else prefix)/(cid+".png"),dpi=120)
            plt.close(fig)
        def record(plan):
            d=json.loads(plan.to_json(double_precision=15))
            d["status_text"],d["reason_text"]=STATUS_NAMES[int(plan.status)],REASON_NAMES[int(plan.reason)]
            for label in ("entry","exit"):
                offset=plan[label+"_offset_ns"]
                if offset>=0:
                    ts=int(o.decision_ns)+int(offset)
                    i=np.searchsorted(day.t_ns,ts,"right")-1
                    d[label+"_quote"]=dict(utc=pd.Timestamp(ts,unit="ns",tz="UTC").isoformat(),
                                           quote_available_ns=int(day.t_ns[i]),bid=day.bid[i],ask=day.ask[i])
            return d
        manifest.append(dict(case_id=cid,selection=purpose,origin_id=int(idx),hard_plan_id=pid,grace_plan_id=gid,
                             hard=record(h),grace=record(g),image=str((reveal/(cid+".png")).resolve())))
    save(out/"prefix_cases.json",dict(schema_version=1,cases=index))
    save(reveal/"execution_records.json",dict(cases=manifest,missing_categories=missing))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    prepare(args.run,args.out)
