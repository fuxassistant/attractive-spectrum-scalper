"""Blind maps and separate outcome charts for consecutive dates and diagnostic cases."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as md
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .prepare import CACHE,NS,OUT,SCALES,clock

REVIEW = OUT/"review"
COLORS = ["#087d76","#2158a3","#9a6125","#80385c"]


def stamp(t):
    return pd.to_datetime(t,unit="ns",utc=True)


def select():
    x = pd.read_parquet(OUT/"routes.parquet")
    y = pd.read_parquet(OUT/"paths.parquet")
    future = x[x.date>="2026-06-01"].merge(y[y.h==60],on=["decision_ns","side"],validate="one_to_one")
    daily = []
    for day in ["2026-06-15","2026-06-16","2026-06-17","2026-06-18"]:
        at = clock(day,"09:30","America/New_York")
        eligible = x[(x.date==day)&(x.decision_ns>=at)]
        j = eligible.sort_values(["decision_ns","g_trend60","side"],ascending=[True,False,True]).index[0]
        daily.append(x.loc[j])
    future = future[~future.date.isin([r.date for r in daily])].copy()
    known = future.dropna(subset=["wide_cash","base_cash"]).copy()
    known["delta"] = known.wide_cash-known.base_cash
    known = known.sort_values(["delta","decision_ns","side"])
    extra = [known.iloc[len(known)//2],known.iloc[-1],known.iloc[0]]
    missing = future[future.pre_mae.isna()].sort_values(["decision_ns","side"])
    if len(missing):
        extra.append(missing.iloc[0])
    cases = []
    for i,row in enumerate(daily+extra,1):
        cases.append(dict(case_id=f"c{i:02}",date=row.date,decision_ns=int(row.decision_ns),side=int(row.side)))
    assert len({(c["decision_ns"],c["side"]) for c in cases})==len(cases)
    return cases


def axes_style(ax):
    ax.grid(axis="y",alpha=.16)
    ax.spines[["right","top"]].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.ticklabel_format(axis="y",style="plain",useOffset=False)
    ax.xaxis.set_major_formatter(md.DateFormatter("%H:%M",tz="UTC"))


def market(day):
    s = pd.read_parquet(CACHE/day/"seconds.parquet")
    s["mid"] = (s.bid+s.ask)/2
    return s,pd.read_parquet(CACHE/day/"bricks.parquet")


def prefix(row,dest):
    s,bricks = market(row.date)
    now = row.decision_ns
    start = min(clock(row.date,"08:00","Europe/London"),now-75*60*NS)
    visible = s[s.t.between(start,now)]
    fig = plt.figure(figsize=(12,8),layout="constrained")
    gs = fig.add_gridspec(3,2,height_ratios=[2.2,1,1])
    main = fig.add_subplot(gs[0,:])
    for col,color,label in (("mid","#414953","Mid"),("vw60","#75a99a","VWAP 1m"),
                            ("vw300","#2379a3","5m"),("vw1800","#cd832a","30m"),("vwlon","#934664","Лондон")):
        main.plot(stamp(visible.t),visible[col],color=color,lw=.85 if col=="mid" else 1.15,label=label)
    for px,pub,color in ((row.zone,row.src_age,"#ba8a18"),(row.target_zone,row.dst_age,"#26826d")):
        begin = max(start,now-int(pub*NS))
        main.fill_between(stamp([begin,now]),px-.5,px+.5,color=color,alpha=.18)
    main.scatter(stamp([now]),[(row.bid+row.ask)/2],c="#141419",s=18,zorder=6)
    main.set_ylabel("GC · USD/oz")
    main.legend(ncols=5,loc="upper left",fontsize=8,framealpha=.9)
    axes_style(main)
    color = "#236c4d" if row.side==1 else "#9b3c4f"
    stop = f"{row.stop:.2f} / {row.wide_stop:.2f}"
    main.set_title(f"Зона {row.zone-.5:.2f}–{row.zone+.5:.2f}    Цель {row['take']:.2f}    "
                   f"Отмена {stop}    R {row.g_risk:.2f}",fontsize=10,loc="left",color=color)
    zoom = s[s.t.between(now-75*60*NS,now)]
    for j,sc in enumerate(SCALES):
        ax = fig.add_subplot(gs[1+j//2,j%2])
        ax.plot(stamp(zoom.t),zoom.mid,color="#aeb5b9",lw=.6)
        bb = bricks[(bricks.sc==sc)&(bricks.seg==row.seg)&(bricks.t<=now)]
        bb = bb.iloc[max(0,bb.t.searchsorted(zoom.t.iat[0])-1):]
        if len(bb):
            xx = np.r_[np.maximum(bb.t.to_numpy(),zoom.t.iat[0]),now]
            ax.step(stamp(xx),np.r_[bb.px.to_numpy(),bb.px.iat[-1]],where="post",color=COLORS[j],lw=1.35)
        ax.set_xlim(stamp(zoom.t.iat[0]),stamp(now))
        ax.set_title(f"Re{sc}  ·  {sc/100:g} USD/oz",loc="left",fontsize=9)
        axes_style(ax)
    title = (f"{row.date}   {stamp(now):%H:%M} UTC     {'LONG' if row.side==1 else 'SHORT'}"
             f"     bid {row.bid:.2f}  /  ask {row.ask:.2f}")
    fig.suptitle(title,fontsize=14,fontweight="bold")
    fig.savefig(dest,dpi=126)
    plt.close(fig)


def outcome(row,path,dest):
    s,_ = market(row.date)
    n = row.decision_ns
    # Align risk lines to actual opened side. Unsupported later portions stay blank.
    past = s[s.t.between(n-4500*NS,n)]
    fut = s[s.t.between(n,n+3601*NS)].copy()
    fut.loc[fut.seg!=row.seg,["mid","bid","ask"]] = np.nan
    fig,(ax,risk) = plt.subplots(2,1,figsize=(11.8,6.7),height_ratios=(2,1),layout="constrained")
    ax.plot(stamp(past.t),past.mid,color="#a5aaaf",lw=.8,label="До решения")
    ax.plot(stamp(fut.t),fut.mid,color="#293e52",lw=.95,label="После решения")
    for col,color,label in (("vw300",COLORS[1],"VWAP 5m"),("vw1800",COLORS[2],"VWAP 30m")):
        ax.plot(stamp(fut.t),fut[col],color=color,lw=1,label=label)
    ax.axvspan(stamp(n),stamp(n+60*NS),color="#a1a1a1",alpha=.2)
    ax.axhspan(row.zone-.5,row.zone+.5,color="#bf8518",alpha=.16,label="Исходная зона")
    for px,col,style,label in ((row["take"],"#15754f","-","Цель"),(row.stop,"#bb494f","--","Стоп"),
                               (row.wide_stop,"#975175",":","Широкий стоп")):
        ax.hlines(px,stamp(n),stamp(fut.t.iat[-1]),color=col,linestyle=style,lw=1.2,label=label)
    for kind,mark,col in (("base","x","#b23c44"),("wide","+","#833e67")):
        when = path[kind+"_exit_ns"]
        if when>=0:
            ax.scatter(stamp([when]),[path[kind+"_exit_px"]],marker=mark,s=80,c=col,zorder=5)
    if path.entry_ns>=0:
        ax.scatter(stamp([path.entry_ns]),[path.entry_px],marker="o",s=30,c="#26262b",zorder=5)
    if path.hit_ns>=0:
        ax.scatter(stamp([path.hit_ns]),[row["take"]],marker="*",s=100,c="#158354",zorder=5)
    ax.set_ylabel("USD/oz")
    ax.legend(fontsize=8,ncols=4,loc="upper left")
    mark = fut.bid if row.side==1 else fut.ask
    pnl = (mark-path.entry_px)*row.side
    pnl = pnl.where(fut.t>=path.entry_ns)
    risk.plot(stamp(fut.t),pnl,color="#24445c",lw=1)
    risk.fill_between(stamp(fut.t),np.minimum(0,pnl),0,color="#c75054",alpha=.28)
    risk.axhline(0,c="#888888",lw=.7)
    risk.set_ylabel("Если держать до часа\nUSD/oz")
    risk.set_xlim(stamp(n),stamp(fut.t.iat[-1]))
    if path.entry_ns<0:
        risk.text(.5,.55,"Вход по заданному исполнению неизвестен",transform=risk.transAxes,
                  ha="center",va="center",color="#626971")
    risk.set_xlabel("UTC")
    for a in (ax,risk):
        axes_style(a)
    labels = {"target":"цель","stop":"стоп","timer":"таймер","unknown":"нет исполнения"}
    def annotation(kind,amount):
        return f"{labels[kind]} {amount:+.2f}" if np.isfinite(amount) else labels[kind]
    fig.suptitle(f"{row.date}   {stamp(n):%H:%M} UTC   {'LONG' if row.side==1 else 'SHORT'}   "
                 f"60 мин · обычный: {annotation(path.base_kind,path.base_cash)} · "
                 f"широкий: {annotation(path.wide_kind,path.wide_cash)}")
    fig.savefig(dest,dpi=126)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["prefix","outcome"])
    phase = p.parse_args().phase
    folder = REVIEW/phase
    folder.mkdir(parents=True,exist_ok=True)
    if phase=="prefix":
        cases = select()
        (REVIEW/"prefix_cases.json").write_text(json.dumps(dict(cases=cases),indent=2))
    else:
        cases = json.loads((REVIEW/"prefix_cases.json").read_text())["cases"]
    routes = pd.read_parquet(OUT/"routes.parquet").set_index(["decision_ns","side"],drop=False)
    if phase=="outcome":
        paths = pd.read_parquet(OUT/"paths.parquet").set_index(["decision_ns","side","h"])
    for c in cases:
        key = c["decision_ns"],c["side"]
        row = routes.loc[key]
        dest = folder/(c["case_id"]+".png")
        if phase=="prefix":
            prefix(row,dest)
        else:
            outcome(row,paths.loc[(*key,60)],dest)


if __name__=="__main__":
    main()
