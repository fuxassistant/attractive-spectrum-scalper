"""Reproducible Feb-only case sampling; make a prefix pack first and reveal after sealing."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import ScalarFormatter
from spectrum.market.calendar import MarketCalendar

from .profit_sequence_data import DEST,SOURCE,KEY,ORDERS,FLOW,PRICE,NS,save_json
from .verify import ROOT,_native,_sources,Order,Stop,replay

PACK=DEST/"blind_cases_v1"
BRIEF="""Шесть открытых позиций, достигших впервые +0.25R после полного сбора. Решение принимается на правой границе графика, x=0. Для каждого случая заполнить два поля. В action записать собственное визуальное решение HOLD/CLOSE/UNKNOWN: удерживать позицию, закрыть сейчас или воздержаться от суждения. В policy_choice отдельно выбрать исполнимый контроллер HARD/TIGHT/UNKNOWN. HARD и TIGHT сохраняют позицию открытой в момент решения. Закрытие сейчас представляет отдельный визуальный выбор и может расходиться с выбором контроллера. Обе схемы имеют общий вход, одну цель и тот же исходный стоп. У tight первый запрос на перенос возможен при чистой прибыли >=0.50R, расстояние от котировки выхода 0.35R. Перенос приходит через 100 мс, проверяется на актуальной BBO; улучшать стоп можно только в сторону прибыли. Стоп/цель исполняются по текущей стороне BBO через 100 мс после сигнала. Лимит 540 с после исполнения входа. Круговой сбор 0.30 USD/oz списывается однократно. LONG входит по ask и закрывается по bid, SHORT наоборот. R=max(0.50,0.25*ширина) USD/oz. Время в UTC. Левый график показывает точную котировку bid/ask; нижняя панель потока рисуется только там, где на данный момент имелась допустимая публикация. Поток и дисбаланс показаны со знаком позиции. Доля потока — (buy−sell)/(buy+sell+1) за последние 5 с. Пропуск означает отсутствие допустимой публикации. Выборки иллюстративны, сравнение доходности требует всей совокупности. Покрытие документации не является основанием угадывать исход."""


def select():
    # Fixed before seeing case identities. Balance both directions and all three realized paired effects.
    cols=KEY+["gate_ns","live_age","net_hard","net_tight","risk"]
    dates=sorted((SOURCE/"days").glob("2026-02-*.parquet"))
    g=pd.concat([pd.read_parquet(p,columns=cols) for p in dates],ignore_index=True)
    g=g[g.scale_s.eq(360)&g.target_frac.eq(.85)&g.gate_ns.ge(0)&g.live_age.between(8,170)].dropna().copy()
    g["change"]=(g.net_tight-g.net_hard)/g.risk
    g["category"]=np.select([g.change.le(-.5),g.change.ge(.5),g.change.abs().lt(1e-7)],["harm","benefit","same"],"exclude")
    g["rank"]=[hashlib.sha256(f"prefix-641-{a}-{b}".encode()).hexdigest() for a,b in zip(g.origin_ns,g.side)]
    used=set()
    chosen=[]
    for k in ["same","harm","benefit"]:
        for side in [1,-1]:
            allowed=g[(g.category==k)&(g.side==side)&~g.date.isin(used)].sort_values("rank")
            row=allowed.iloc[0]
            used.add(row.date)
            chosen.append(row)
    chosen=pd.DataFrame(chosen).sort_values("rank").reset_index(drop=True)
    chosen["case_id"]=["C"+str(j+1).zfill(2) for j in range(len(chosen))]
    return chosen


def render(c,r,raw,flow,sub,wins=None):
    gate=int(r.gate_ns)
    origin=int(r.origin_ns)
    fill=origin+int(r.fill_offset)
    side=int(r.side)
    lo=origin-int(r.scale_s)*NS
    hi=gate if wins is None else max(origin+int(v["exit_offset_ns"]) for v in wins.values())
    t,b,a=raw[:3]
    # Bound native arrays before deriving plotted data, scales or axis limits.
    subx=(t>=lo)&(t<=hi)
    t,b,a=t[subx],b[subx],a[subx]
    x=(t-gate)/NS
    ix=raw[0].searchsorted(origin+np.arange(-int(r.scale_s),-int(r.scale_s)//2,dtype=np.int64)*NS,"right")-1
    mid=.5*(raw[1][ix]+raw[2][ix])
    lower,upper=mid.min(),mid.max()
    assert np.isclose(upper-lower,r.width,atol=1e-7)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,(price,pnl,mbo)=plt.subplots(3,1,figsize=(11.4,7.8),dpi=125,sharex=True,gridspec_kw={"height_ratios":[2.4,1.3,.85]})
    fig.subplots_adjust(left=.083,right=.77,top=.87,bottom=.092,hspace=.17)
    side_text="LONG" if side==1 else "SHORT"
    clock=pd.Timestamp(gate,unit="ns",tz="UTC").strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    fig.text(.081,.961,f"{c}    {side_text}     |     GC     |     {clock} UTC",fontsize=16,fontweight="bold",color="#123346")
    title="Первые +0.25R после сбора" if wins is None else "После решения: исполнение на исходной ленте"
    fig.text(.081,.916,f"{title}     ·     окно {int(r.scale_s)} с     ·     ширина {r.width:.2f}     ·     R = {r.risk:.2f} USD/oz",fontsize=11)
    price.axhspan(lower,upper,color="#b2d9ec",alpha=.2,label="Исходный диапазон")
    price.step(x,b,where="post",lw=.68,c="#1e647a",label="Bid")
    price.step(x,a,where="post",lw=.6,c="#b7853d",label="Ask")
    for p,col,label in [(r.target_px,"#27744b","Цель"),(r.stop_px,"#a94347","Исходный стоп"),(r.setup_px,"#787885","Касание для входа")]:
        price.hlines(p,(origin-gate)/NS,(hi-gate)/NS,color=col,linestyle="--",linewidth=1,label=label)
    price.scatter((fill-gate)/NS,r.entry_price,marker="D",s=35,color="#2b2c65",zorder=4,label="Исполненный вход")
    price.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    price.set_ylabel("Цена, USD/oz")
    for ax in [price,pnl]:
        ax.axvline((origin-gate)/NS,lw=.8,ls=":",color="#687784")
    mark=b if side==1 else a
    in_pos=t>=fill
    marks=np.r_[float((raw[1] if side==1 else raw[2])[raw[0].searchsorted(fill,"right")-1]),mark[in_pos]]
    times=np.r_[(fill-gate)/NS,x[in_pos]]
    pnl.step(times,(side*(marks-r.entry_price)-.30)/r.risk,where="post",color="#164d68",lw=1.1,label="Выход по BBO сейчас")
    pnl.axhline(.25,lw=.9,c="#316a48",ls="--",label="Порог решения +0.25R")
    pnl.axhline(.50,lw=.9,c="#bb7617",ls=":",label="Запрос tight +0.50R")
    pnl.axhline(0,lw=.55,c="#999")
    pnl.set_ylabel("Чистый результат, R")
    if wins:
        for name,col,marker in [("hard","#a53839","o"),("tight","#2047b0","s")]:
            v=wins[name]
            ex=(origin+int(v["exit_offset_ns"])-gate)/NS
            price.scatter(ex,v["exit_price"],color=col,marker=marker,s=46,edgecolor="white",linewidth=.6,zorder=6,label="Выход "+name)
            pnl.scatter(ex,v["net"]/r.risk,color=col,marker=marker,s=42,zorder=6)
        v=wins["tight"]
        if v["activated"]:
            pnl.axvline((origin+int(v["activation_offset_ns"])-gate)/NS,color="#9a4da0",ls="--",lw=.9,label="Первый перенос")
    fx=np.arange(-89,1)
    mbo.plot(fx,flow[:,0],lw=1,c="#8c5aa1",label="Дисбаланс книги")
    mbo.plot(fx,flow[:,1],lw=.9,c="#399a82",label="Доля потока 5 с")
    mbo.axhline(0,lw=.5,c="#999")
    mbo.set_ylim(-1.12,1.12)
    mbo.set_ylabel("Поток, −1…1")
    mbo.set_xlabel("Секунды относительно решения. Вертикальный пунктир слева — момент задания границ.")
    for ax in [price,pnl,mbo]:
        ax.grid(axis="y",lw=.4,color="#d2d8dc")
        ax.axvline(0,lw=1.35,c="#22694d",label="Момент решения" if ax is price else None)
        ax.legend(loc="center left",bbox_to_anchor=(1.01,.5),frameon=False,fontsize=8.7)
    price.set_xlim((lo-gate)/NS,(hi-gate)/NS+max(1,.008*(hi-lo)/NS))
    fig.savefig(sub/(c+".png"),facecolor="white")
    plt.close(fig)


def build(reveal=None):
    candidates=select()
    sub=PACK/("reveal" if reveal else "prefix")
    sub.mkdir(parents=True,exist_ok=True)
    if reveal:
        blind=json.loads(reveal.read_text(encoding="utf8"))
        if {r["case_id"] for r in blind["cases"]}!=set(candidates.case_id) or not blind.get("sealed_at"):
            raise ValueError("An actual sealed blind record is required")
    sources=_sources({"start_date":"2025-10-01","end_exclusive":"2026-03-01"})
    cfg=json.loads((SOURCE/"protocol.json").read_text())["config"]
    plans={n:Stop(0.,0.,act,w,np.nan if floor is None else floor,age) for n,act,w,floor,age in cfg["treatments"]}
    rows=[]
    outcomes=[]
    for c in candidates.itertuples(index=False):
        dayfile=SOURCE/"days"/(c.date+".parquet")
        fields=KEY+["gate_ns","entry_price","fill_offset","setup_px","target_px","stop_px","risk","width","iterations","live_age"]
        g=pd.read_parquet(dayfile,columns=fields)
        match=(g.origin_ns==c.origin_ns)&(g.scale_s==c.scale_s)&(g.side==c.side)&(g.target_frac==c.target_frac)
        r=g.loc[match].iloc[0]
        origin=int(r.origin_ns)
        raw=_native(ROOT/sources[c.date]["market"]/"quotes.parquet",origin,MarketCalendar(),int(c.scale_s),667 if reveal else int(np.ceil((int(r.gate_ns)-origin)/NS))+1)
        tape_dir=DEST/"tapes"/c.date
        meta=pd.read_parquet(tape_dir/"meta.parquet",columns=KEY)
        idx=meta.index[(meta.origin_ns==origin)&(meta.scale_s==c.scale_s)&(meta.side==c.side)&(meta.target_frac==c.target_frac)].item()
        flow=np.load(tape_dir/"x.npy",mmap_mode="r")[idx,:,len(PRICE):]
        wins=None
        if reveal:
            o=Order(int(c.side),r.setup_px,max(.1,round(np.rint(.12*r.width/.1)*.1,8)),r.target_px,r.stop_px,r.risk)
            wins={k:replay(raw[:3],origin,o,plans[k]) for k in ["hard","tight"]}
            for k,v in wins.items():
                assert v["status"]=="COMPLETE" and np.isclose(v["net"],getattr(c,"net_"+k))
                assert np.isclose(v["entry_price"],r.entry_price) and v["entry_offset_ns"]==r.fill_offset
                outcomes.append(dict(case_id=c.case_id,arm=k,selection_category=c.category,origin_ns=origin,gate_ns=int(r.gate_ns),side=int(c.side),R=float(r.risk),**v))
        render(c.case_id,r,raw,flow,sub,wins)
        rows.append(dict(case_id=c.case_id,artifact=str((sub/(c.case_id+".png")).resolve()),sha256=hashlib.sha256((sub/(c.case_id+".png")).read_bytes()).hexdigest(),
                    decision_second=int(r.gate_ns)//NS%86400,side="LONG" if c.side==1 else "SHORT",date=c.date,flow_support_90=int(np.isfinite(flow[:,0]).sum())))
    if reveal:
        pd.DataFrame(outcomes).to_csv(sub/"native_execution.csv",index=False)
        save_json(sub/"provenance.json",dict(blind_sha256=hashlib.sha256(reveal.read_bytes()).hexdigest(),sampling="Feb 2026; scale 360, fraction .85; both directions; one each unchanged and changes >=0.5R in either direction; age 8..170s, six distinct dates, SHA seeded ordering",cases=rows))
    else:
        save_json(sub/"prefix_cases.json",dict(cases=rows,contract=BRIEF))
        (sub/"contract.txt").write_text(BRIEF,encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reveal",type=Path,help="path of independent, sealed blind JSON")
    build(parser.parse_args().reveal)
