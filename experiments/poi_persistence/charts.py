"""Two-phase review of risk decisions. Future paths exist only in the reveal stage."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.poi_range_ssl.charts import BLUE, GOLD, GREEN, RED, set_style
from experiments.poi_range_ssl.data import OUT as PREV
from experiments.poi_route_risk.prepare import CACHE, NS, quotes


OUT = Path("research_results/poi_persistence")
REVIEW = OUT/"review"


def pick(paths):
    candidates = paths[paths.eligible & paths.split.eq("test") & paths.latency_ms.eq(100)].copy()
    chosen = []
    ids = set()

    def select(rows, criterion, order, ascending=True):
        matches = rows[~rows.episode_id.isin(ids)].sort_values(
            [order,"visit_ns"], ascending=[ascending,True])
        if len(matches):
            case = matches.iloc[0].copy()
            case["criterion"] = criterion
            ids.add(case.episode_id)
            chosen.append(case)

    semantic = candidates[candidates.rule.eq("semantic_1") & candidates.qty.gt(0)
                          & candidates.entry_ns.gt(0) & candidates.pnl.notna()]
    select(semantic,"min_increment","incremental_pnl")
    select(semantic,"max_increment","incremental_pnl",False)
    used_actions = {r.action for r in chosen}
    unused = semantic[~semantic.action.isin(used_actions)]
    pool = unused if len(unused) else semantic
    med = pool.assign(median_gap=(pool.incremental_pnl-pool.incremental_pnl.median()).abs())
    select(med,"median_increment_cover_action","median_gap")
    adds = candidates[candidates.rule.eq("add_confirmed_1") & candidates.qty.gt(0)
                      & candidates.entry_ns.gt(0) & candidates.pnl.notna()]
    gain = adds[adds.incremental_pnl.gt(0)]
    loss = adds[adds.incremental_pnl.lt(0)]
    select(gain,"max_add_gain","incremental_pnl",False)
    used_sides = {r.side for r in chosen}
    opposite = loss[~loss.side.isin(used_sides)]
    select(opposite if len(opposite) else loss,"min_add_giveback","incremental_pnl")
    unknown = candidates[candidates.rule.eq("semantic_1") & candidates.pnl.isna()]
    select(unknown,"missing_support","visit_ns")
    out = pd.DataFrame(chosen).sort_values("visit_ns").reset_index(drop=True)
    out["case_id"] = [f"p{i+1:02d}" for i in range(len(out))]
    return out


def chart_inputs():
    paths = pd.read_parquet(OUT/"paths.parquet")
    samples = pick(paths)
    raw = pd.read_parquet(PREV/"fills.parquet", filters=[("latency_ms","==",100)])
    raw = raw[["episode_id","seg","exit_px","exit_ns","status","buy_proof","sell_proof","support_end_ns"]]
    raw = raw.rename(columns={"exit_px":"original_exit_px","exit_ns":"original_exit_ns","status":"original_status"})
    bounds = pd.read_parquet(PREV/"origins.parquet", columns=["episode_id","b_center"])
    samples = samples.merge(raw,on="episode_id",validate="one_to_one").merge(bounds,on="episode_id",validate="one_to_one")
    return samples, paths


def fmt_clock(stamp):
    return pd.Timestamp(int(stamp),tz="UTC").strftime("%H:%M:%S.%f")[:-3]


def native_receipt(row, sources):
    times,bids,asks,segs,_=quotes(sources[row.date])
    receipt={"case_id":row.case_id,"paid":float(row.paid) if np.isfinite(row.paid) else None,
             "side":int(row.side)}
    if row.decision_ns>0 and row.signal in ("acceptance","reclaim","add_progress"):
        snapshots=row.decision_ns+np.arange(-2,1,dtype="int64")*NS
        k=times.searchsorted(snapshots,"right")-1
        receipt["confirmation_ages_s"]=((snapshots-times[k])/NS).tolist()
        receipt["sampled_quote_pairs"]=np.column_stack([bids[k]/NS,asks[k]/NS]).tolist()
    for name,stamp,price,side in [
        ("entry",row.entry_ns,row.entry_px,row.action_side),
        ("exit",row.action_exit_ns,row.exit_px,-row.action_side),
    ]:
        if row.qty<=0 or stamp<=0 or not np.isfinite(price):
            continue
        k=times.searchsorted(stamp,side="right")-1
        if k<0 or segs[k]!=row.seg:
            receipt[name]={"support":False}
            continue
        market=(asks if side==1 else bids)[k]/NS
        receipt[name]={"support":True,"quote_age_ms":(int(stamp)-int(times[k]))/1.e6,
                      "native":float(market),"replay":float(price),"side":int(side),
                      "same_price":bool(abs(price-market)<1.e-7)}
    return receipt


def cutoff(row):
    if row.decision_ns > 0:
        return int(row.decision_ns)
    if row.fill_ns > 0 and row.original_exit_ns > 0 and np.isfinite(row.original_exit_px):
        return int(row.original_exit_ns)
    return int(row.visit_ns)


def marker(ax, stamp, price, cut, first, last, color, shape, label):
    if first <= stamp <= last and np.isfinite(price):
        ax.scatter((stamp-cut)/NS,price,c=color,s=48,marker=shape,label=label,zorder=6)


def panels(row, reveal, sources):
    cut = cutoff(row)
    horizon = row.visit_ns+300*NS
    start = cut-180*NS
    end = horizon if reveal else cut
    sec = pd.read_parquet(CACHE/row.date/"seconds.parquet",filters=[("t",">=",start),("t","<=",end)])
    sec = sec.copy()
    sec.loc[sec.seg.ne(row.seg),["bid","ask","vw60","vw300"]] = np.nan
    times,bids,asks,segs,_ = quotes(sources[row.date])
    boundary = np.searchsorted(times,cut,"right")-1
    if boundary < 0:
        raise ValueError("No quote before decision")
    age = (cut-times[boundary])/NS
    has_quote = age <= 1 and segs[boundary]==row.seg
    quote = f"{bids[boundary]/NS:.2f} / {asks[boundary]/NS:.2f}  ({age:.3f} c)" if has_quote else "нет свежей пары"
    flat = (row.fill_ns < 0 or row.fill_ns > cut or
            (row.original_exit_ns > 0 and row.original_exit_ns<=cut and np.isfinite(row.original_exit_px)))
    filled_before = 0<row.fill_ns<=cut
    previous = "первой позиции ещё нет"
    if filled_before:
        side = "LONG" if row.side==1 else "SHORT"
        previous = f"первая {side} от {row.paid:.2f}, " + ("закрыта" if flat else "открыта")
    fig,axs = plt.subplots(2,1,figsize=(11.4,6.8),layout="constrained")
    fig.suptitle(f"{row.case_id.upper()}    {row.date}    {fmt_clock(cut)} UTC",fontweight="bold")
    specs = [(start,cut),(cut-32*NS,cut)] if not reveal else [(start,horizon),(cut-10*NS,min(cut+65*NS,horizon))]
    for idx,(left,right) in enumerate(specs):
        ax=axs[idx]
        if idx==0:
            x=(sec.t-cut)/NS
            ax.fill_between(x,sec.bid,sec.ask,color="#9aa4b1",alpha=.3,label="Bid/ask")
            ax.plot(x,(sec.ask+sec.bid)/2,c="#243b50",lw=1.2,label="Mid, 1 с")
            ax.plot(x,sec.vw60,c=GREEN,lw=1,label="VWAP 1 мин")
            ax.plot(x,sec.vw300,c=GOLD,lw=1,label="VWAP 5 мин")
        else:
            a=max(0,np.searchsorted(times,left,"right")-1)
            b=np.searchsorted(times,right,"right")
            x=(times[a:b]-cut)/NS
            valid=segs[a:b]==row.seg
            ax.step(x,np.where(valid,bids[a:b]/NS,np.nan),where="post",c=BLUE,lw=.8,label="Bid")
            ax.step(x,np.where(valid,asks[a:b]/NS,np.nan),where="post",c=RED,lw=.8,label="Ask")
        ax.axvline(0,c="#202b31",lw=1,ls=":",label="Решение")
        for price, c, name in [(row.low,BLUE,"Нижняя стенка"),(row.high,RED,"Верхняя стенка")]:
            if right>=row.visit_ns:
                ax.hlines(price,(max(row.visit_ns,left)-cut)/NS,(right-cut)/NS,color=c,ls="--",lw=1.3,label=name)
        ax.axhline(row.b_center,c="#8e7aa2",ls=":",lw=1,label="POI B")
        visible_end = end if reveal else cut
        marker(ax,row.fill_ns,row.paid,cut,left,min(right,visible_end),BLUE,"o","Первый вход")
        marker(ax,row.original_exit_ns,row.original_exit_px,cut,left,min(right,visible_end),RED,"X","Первый выход")
        if reveal and row.qty>0:
            marker(ax,row.entry_ns,row.entry_px,cut,left,right,GREEN,"D","Доп. вход")
            marker(ax,row.action_exit_ns,row.exit_px,cut,left,right,GOLD,"X","Доп. выход")
        ax.set_xlim((left-cut)/NS,(right-cut)/NS+.3)
        ax.set_ylabel("GC, USD/oz")
        ax.ticklabel_format(axis="y",style="plain",useOffset=False)
        ax.grid(axis="y",alpha=.16)
        ax.legend(loc="upper left",ncol=4,fontsize=7,facecolor="white",frameon=True,framealpha=.85)
    axs[0].set_title(f"{previous}    ·    bid/ask сейчас {quote}    ·    R = {row.risk:.2f} USD/oz    ·    бюджет 3R = {row.budget:.2f}",fontsize=10,loc="left")
    if reveal:
        fmt = lambda x: f"{x:+.2f}" if np.isfinite(x) else "неизвестно"
        axs[1].set_title(f"{row.signal}    ·    {row.action} × {int(row.qty)}    ·    итог {fmt(row.pnl)} USD/oz"
                         f"    ·    одна попытка {fmt(row.initial_pnl)} USD/oz",fontsize=10,loc="left")
    else:
        axs[1].set_title(f"До конца кампании {(horizon-cut)/NS:.1f} с    ·    решение о новом риске",fontsize=10,loc="left")
    axs[1].set_xlabel("Секунды относительно решения")
    phase="outcome" if reveal else "prefix"
    path=REVIEW/phase/(row.case_id+".png")
    fig.savefig(path,dpi=116)
    plt.close(fig)
    return dict(case_id=row.case_id,date=row.date,decision_second=(cut//NS)%86400,view=str(path.resolve()))


def main(phase):
    reveal=phase=="outcome"
    if not reveal and (REVIEW/"blind_review.json").exists():
        raise RuntimeError("The reviewed prefixes have already been sealed.")
    if reveal and not (REVIEW/"blind_review.json").is_file():
        raise RuntimeError("Review and seal the prefixes first.")
    (REVIEW/phase).mkdir(parents=True,exist_ok=True)
    rows,paths=chart_inputs()
    if reveal:
        prefix=json.loads((REVIEW/"prefix_cases.json").read_text(encoding="utf8"))["cases"]
        keys=[(r.case_id,r.date,(cutoff(r)//NS)%86400) for r in rows.itertuples()]
        recorded=[(r["case_id"],r["date"],r["decision_second"]) for r in prefix]
        if keys!=recorded:
            raise ValueError("The selected decisions differ from the sealed prefix index.")
    sources={s["date"]:s for s in json.loads((CACHE.parent/"sources.json").read_text())}
    set_style()
    index=[panels(r,reveal,sources) for r in rows.itertuples(index=False)]
    path=REVIEW/("outcome_cases.json" if reveal else "prefix_cases.json")
    path.write_text(json.dumps(dict(cases=index),indent=2,ensure_ascii=False),encoding="utf8")
    if reveal:
        receipts=rows.drop(columns=["selected"],errors="ignore")
        receipts.to_json(REVIEW/"receipts.json",orient="records",indent=2,force_ascii=False)
        checks=[native_receipt(r,sources) for r in rows.itertuples()]
        (REVIEW/"native.json").write_text(json.dumps(checks,indent=2),encoding="utf8")
        keys=rows[["case_id","episode_id"]]
        sibling=paths[(paths.latency_ms==100)&paths.episode_id.isin(keys.episode_id)]
        sibling.merge(keys,on="episode_id").to_parquet(REVIEW/"siblings.parquet",index=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("phase",choices=["prefix","outcome"])
    main(cli.parse_args().phase)
