"""Blind by construction: prefix panels scale on known prices only; separate revealed paths."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
import numpy as np
import pandas as pd

from experiments.poi_route_risk.prepare import CACHE, NS
from .data import DISTANCES, HORIZONS, OUT


REVIEW=OUT/"review"
BLUE="#216391"
GREEN="#147765"
GOLD="#bd681a"
RED="#a43e52"


def set_style():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.6,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.labelcolor":"#35465c","axes.titlecolor":"#243446",
                         "axes.axisbelow":True,"legend.frameon":False})


def cases():
    fills=pd.read_parquet(OUT/"fills.parquet").query("latency_ms==100 and split=='test' and eligible")
    ledger=pd.read_parquet(OUT/"ledger.parquet").query("latency_ms==100 and rule in ['ssl','mechanical']")
    pair=ledger.pivot(index="episode_id",columns="rule",values="cash")
    fills=fills.join((pair.ssl-pair.mechanical).rename("change"),on="episode_id")
    meta=pd.read_parquet(OUT/"origins.parquet")[["episode_id","mid","b_center","x_eff60","x_range300"]]
    df=fills.merge(meta,validate="one_to_one",on="episode_id").set_index("episode_id")
    chosen={}
    def select(pool,kind):
        pool=pool[~pool.index.isin(chosen)]
        if len(pool):
            chosen[pool.index[0]]=kind
    executed=df[df.status.isin(["both","single"]) & df.pnl.notna()]
    select(executed.sort_values(["change","visit_ns"]),"worst_paired")
    select(executed.sort_values(["change","visit_ns"],ascending=[False,True]),"best_paired")
    for side in (1,-1):
        group=executed[executed.side.eq(side)]
        select(group.assign(d=(group.pnl-group.pnl.median()).abs()).sort_values(["d","visit_ns"]),f"median_side_{side}")
    select(df[df.status.eq("empty")].sort_values("visit_ns"),"empty")
    select(df[df.pnl.isna()].sort_values("visit_ns"),"censored")
    out=df.loc[list(chosen)].copy()
    out["selection"]=out.index.map(chosen)
    out=out.sort_values("visit_ns")
    out["case_id"]=[f"c{i+1:02d}" for i in range(len(out))]
    return out.reset_index()


def prefix(rows):
    dest=REVIEW/"prefix"; dest.mkdir(parents=True,exist_ok=True)
    idx=[]
    for r in rows.itertuples():
        s=pd.read_parquet(CACHE/r.date/"seconds.parquet")
        s=s[s.t.between(r.visit_ns-900*NS,r.visit_ns) & s.seg.eq(r.seg)]
        x=(s.t-r.visit_ns)/(60*NS)
        mid=(s.ask+s.bid)/2
        fig,axs=plt.subplots(2,1,figsize=(11,6.5),layout="constrained",height_ratios=[1.1,1])
        for ax,minutes in zip(axs,(15,3)):
            part=x>=-minutes
            ax.plot(x[part],mid[part],color="#233850",lw=1.2,label="Mid, 1 с")
            ax.fill_between(x[part],s.bid[part],s.ask[part],color="#72929c",alpha=.18,label="Bid/ask")
            ax.plot(x[part],s.vw60[part],color=GREEN,lw=1.2,label="VWAP 1 мин")
            ax.plot(x[part],s.vw300[part],color=GOLD,lw=1.3,label="VWAP 5 мин")
            ax.axhline(r.b_center,color="#7d7191",ls=":",label="POI B")
            ax.hlines([r.low,r.high],-1,0,color=[BLUE,RED],lw=1.7)
            ax.scatter([0],[mid.iat[-1]],s=22,color="#233850",zorder=4)
            ax.set_xlim(-minutes,.03);ax.grid(axis="y",alpha=.18);ax.set_ylabel("GC, USD/oz")
        axs[0].legend(ncol=5,loc="best",fontsize=9)
        axs[1].set_xlabel("Минуты до решения")
        utc=pd.Timestamp(r.visit_ns,tz="UTC").strftime("%H:%M:%S")
        fig.suptitle(f"{r.case_id.upper()}  ·  {r.date}  {utc} UTC  ·  первая подтверждённая стагнация",fontweight="bold")
        axs[0].set_title(f"Лимит LONG {r.low:.2f}     SHORT {r.high:.2f}     B {r.b_center:.2f}     "
                         f"bid / ask {s.bid.iat[-1]:.2f} / {s.ask.iat[-1]:.2f}",fontsize=10,loc="left")
        axs[1].set_title(f"Нет позиции   ·   риск от исполнения {max(.30,.5*r.width):.2f} USD/oz   ·   "
                         "заявки 60 с, защита до 5 минут",fontsize=10,loc="left")
        image=dest/(r.case_id+".png")
        fig.savefig(image,dpi=126,facecolor="white");plt.close(fig)
        idx.append(dict(case_id=r.case_id,decision_second=int((r.visit_ns//NS)%86400),date=r.date,
                        side="LONG" if r.mid<=(r.low+r.high)/2 else "SHORT",low=r.low,high=r.high,
                        view=str(image.resolve())))
    (REVIEW/"prefix_cases.json").write_text(json.dumps({"cases":idx},indent=2,ensure_ascii=False),encoding="utf8")


def reveal(rows):
    if not (REVIEW/"blind_review.json").is_file():
        raise ValueError("Seal the blind record before rendering future paths.")
    dest=REVIEW/"outcome";dest.mkdir(parents=True,exist_ok=True)
    events=pd.read_parquet(OUT/"events.parquet")
    details=pd.read_parquet(OUT/"ledger.parquet").query("rule=='ssl' and latency_ms==100")
    rows=rows.merge(events[["episode_id","local_time","large_time","micro","macro","radius"]],on="episode_id")
    rows=rows.merge(details[["episode_id","ssl","status_code"]],on="episode_id",validate="one_to_one")
    for r in rows.itertuples():
        s=pd.read_parquet(CACHE/r.date/"seconds.parquet")
        s=s[s.seg.eq(r.seg)&s.t.between(r.visit_ns-180*NS,r.visit_ns+5400*NS)]
        x=(s.t-r.visit_ns)/(60*NS);y=(s.bid+s.ask)/2
        fig,axs=plt.subplots(2,1,figsize=(11,6.8),layout="constrained")
        for ax,h in zip(axs,(5,90)):
            k=(x<=h)
            ax.plot(x[k],y[k],color="#233850",lw=1.1,label="Mid")
            ax.axvline(0,color="#777",ls=":");ax.axhline(r.low,color=BLUE,ls="--",label="Лимит LONG")
            ax.axhline(r.high,color=RED,ls="--",label="Лимит SHORT")
            for stamp,c,lb in ((r.local_time,GOLD,"Местное расширение"),(r.large_time,GREEN,"Крупное движение")):
                when=(stamp-r.visit_ns)/(60*NS)
                if stamp>0 and when<=h:
                    ax.axvline(when,color=c,lw=1.3,ls="-.",label=lb)
            if r.fill_ns>=0 and np.isfinite(r.paid):
                ax.scatter((r.fill_ns-r.visit_ns)/(60*NS),r.paid,c=GREEN,s=65,marker="D",zorder=5,label="Исполнение лимита")
            if np.isfinite(r.exit_px):
                ax.scatter((r.exit_ns-r.visit_ns)/(60*NS),r.exit_px,c=RED,s=60,marker="X",zorder=5,label="Выход")
            if h==90:
                ax.axhline(r.mid+r.radius,color="#777",ls=":",lw=1)
                ax.axhline(r.mid-r.radius,color="#777",ls=":",lw=1,label="Границы крупного хода")
                if x.max()<h-1/60:
                    ax.axvspan(x.max(),h,alpha=.14,color="#777",label="Нет поддержки")
            ax.set_xlim(-3,h);ax.grid(axis="y",alpha=.18);ax.set_ylabel("GC, USD/oz")
            ax.legend(fontsize=8,ncol=3,loc="best")
        actions={0:"пропуск",1:"заявка принята",2:"позиция занята",3:"неизвестное исполнение",4:"счёт заморожен"}
        reasons={"stop":"стоп","target":"цель","timer":"таймер","both":"встречный лимит","empty":"без исполнения","unknown":"неизвестно"}
        cash=f"{r.pnl:+.2f}" if np.isfinite(r.pnl) else "неизвестно"
        fig.suptitle(f"{r.case_id.upper()}  ·  {r.date}  ·  механическая игра {cash} USD/oz",fontweight="bold")
        axs[0].set_title(f"Механический выход: {reasons[r.reason]}.   Фильтр SSL: {actions[r.status_code]};  "
                         f"P(оборот до расширения) = {r.ssl:.2f}",loc="left",fontsize=10)
        axs[1].set_xlabel("Минуты от решения")
        fig.savefig(dest/(r.case_id+".png"),dpi=126,facecolor="white");plt.close(fig)
    rows.to_json(dest/"receipts.json",orient="records",indent=2,force_ascii=False)


def level_panels(df, title, filename, example=False):
    fig,axs=plt.subplots(1,2,figsize=(11.5,5.7),sharey=True,layout="constrained")
    cmap=colors.LinearSegmentedColormap.from_list("p",["#f4f7f6","#a4d1ca","#4b97a6","#19476c"])
    headings = ["Посетит уровень по пути","Окажется за уровнем к сроку"] if example else ["Посетила уровень по пути","Закончила за уровнем"]
    for ax,field,heading in zip(axs,["visited","terminal"],headings):
        pivot=df.pivot(index="offset",columns="minutes",values=field).sort_index(ascending=False)
        ax.imshow(pivot,aspect="auto",cmap=cmap,vmin=0,vmax=1)
        for i in range(len(pivot)):
            for j in range(len(pivot.columns)):
                v=pivot.iat[i,j]
                ax.text(j,i,f"{100*v:.0f}",ha="center",va="center",color="white" if v>.58 else "#102a35")
        ax.set_xticks(range(len(HORIZONS)),HORIZONS)
        prices=df.drop_duplicates("offset").set_index("offset")
        labels=[f"{prices.loc[v,'price']:.2f}  ({v:+g} S)" if example else f"{v:+g} S" for v in pivot.index]
        ax.set_yticks(range(len(pivot)),labels)
        ax.set_xlabel("Горизонт, минуты");ax.set_title(heading,fontweight="bold",fontsize=12)
        ax.axhline(len(DISTANCES)-.5,color="white",lw=2.5)
    fig.suptitle(title,fontsize=13)
    fig.savefig(OUT/filename,dpi=150,facecolor="white");plt.close(fig)


def overview():
    df=pd.read_csv(OUT/"levels_summary.csv").query("split=='test'").copy()
    df["terminal"]=np.where(df.offset>0,df.end_ge,1-df.end_ge)
    level_panels(df,"Цена после появления стагнации у POI · наблюдённая доля случаев, %\n"
                 "GC, июнь — 1 сентября 2026. Единица S — последняя минутная ширина, минимум $0,50.",
                 "level_map.png")


def forecast_example():
    from .predict import by_clock, restore
    row=by_clock("2026-06-08","17:04:56")
    frame, states=restore(row)
    saved=pd.read_parquet(OUT/"price_map.parquet",filters=[("episode_id","==",row.episode_id)])
    key=["minutes","offset"]
    a=frame.sort_values(key);b=saved.sort_values(key)
    np.testing.assert_allclose(a[["price","p_end_ge","p_visit"]],b[["price","p_end_ge","p_visit"]],atol=2.e-6)
    index=pd.read_parquet(OUT/"forecast_index.parquet")
    i=np.flatnonzero(index.episode_id==row.episode_id)[0]
    with np.load(OUT/"probabilities.npz") as saved:
        for k, prob in enumerate(states.values()):
            np.testing.assert_allclose(prob,saved[f"ssl_E{k}"][i],atol=2.e-6)
    frame["visited"]=frame.p_visit
    frame["terminal"]=np.where(frame.offset>0,frame.p_end_ge,1-frame.p_end_ge)
    level_panels(frame,"Прогноз модели до выставления заявки · вероятность, %\n"
                 f"GC   8 июня 2026, 17:04:56 UTC   ·   mid {row.mid:.2f}   ·   S = {row.scale:.2f} USD/oz",
                 "forecast_example.png",example=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["prefix","outcome","overview","forecast"])
    stage=p.parse_args().stage;set_style()
    if stage=="overview": overview()
    elif stage=="forecast": forecast_example()
    elif stage=="prefix": prefix(cases())
    else: reveal(cases())
