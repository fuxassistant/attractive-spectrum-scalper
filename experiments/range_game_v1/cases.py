"""Generate a blinded prefix sheet and a separately revealed paired-execution sheet."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.amplitude_player_v1 import events
from experiments.amplitude_player_v1.account import cohort_dates
from .run import OUT

ROLE = "all_active_learned_full"
HARD = "all_active_hard_full"
MANAGEMENT = {"close","hold","reverse","end"}


def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=lambda x:x.item()),encoding="utf8")


def collect(root,b):
    book=pd.read_parquet(root/"slots.parquet")
    book=book[book.date.isin(cohort_dates()["extended"])]
    book=book.pivot(index="episode_id",columns="role",values="net")
    trades=pd.read_parquet(root/"trades.parquet")
    trades=trades[trades.episode_id.isin(book.index)]
    actions=pd.read_parquet(root/"actions.parquet")
    acts=actions[actions.action.isin(MANAGEMENT)].groupby("episode_id")
    tr_groups={k:v.sort_values(["entry","exit"]) for k,v in trades.groupby(["episode_id","role"])}
    rows=[]
    for eid,act in acts:
        if (eid,ROLE) not in tr_groups or (eid,HARD) not in tr_groups:
            continue
        learned=tr_groups[eid,ROLE]
        hard=tr_groups[eid,HARD].iloc[0]
        entry=learned.iloc[0]
        assert (entry.entry,entry.side,entry.entry_price,entry.stop)==(hard.entry,hard.side,hard.entry_price,hard.stop)
        for t,action in act[["t","action"]].itertuples(index=False):
            # Both accounts must hold the original position immediately before this clock.
            if not entry.entry<t<=min(entry.exit,hard.exit):
                continue
            marks=entry.side*(b.loc[eid+entry.entry:eid+t-1,"close"]-entry.entry_price)
            earned=float(marks.iloc[-1]-.5)
            peak=float(marks.max()-.5)
            ref=hard.reason if hard.exit==t else "hold"
            tags={"long" if entry.side==1 else "short",
                  "same" if (action=="hold" and ref=="hold" or action!="hold" and ref!="hold" and action!="reverse") else "different"}
            if earned<0: tags.add("underwater_net")
            if earned>0: tags.add("favorable_net")
            if earned>0 and peak-earned>=.1*abs(entry.entry_price-entry.stop): tags.add("winning_giveback")
            if b.loc[eid+t-49:eid+t-1].shape[0]<49: tags.add("source_gap")
            rows.append(dict(eid=eid,t=t,entry=entry,hard=hard,learned=learned,action=action,
                             tags=tags,delta=float(book.at[eid,ROLE]-book.at[eid,HARD])))
    return rows


def select(rows):
    if not rows:
        raise ValueError("No simultaneous held first-leg management contacts on the registered dates")
    valid=[r for r in rows if np.isfinite(r["delta"])]
    if not valid: raise ValueError("No complete matched corridors")
    med=np.median(list({r["eid"]:r["delta"] for r in valid}.values()))
    chosen=[]
    categories=["same","different","long","short","underwater_net","favorable_net","winning_giveback","source_gap"]
    selectors=[("median",lambda r:abs(r["delta"]-med)),("best",lambda r:-r["delta"]),("worst",lambda r:r["delta"])]
    covered=set()
    for i in range(6):
        options=[r for r in valid if r["eid"] not in {c["eid"] for c in chosen}]
        if not options: break
        if i<3:
            tag,score=selectors[i]
        else:
            tag,score="coverage",lambda r:0
        row=min(options,key=lambda r:(score(r),-len(r["tags"]-covered),r["eid"],r["t"]))
        row=dict(row,selection=tag)
        covered.update(row["tags"])
        chosen.append(row)
    chosen.sort(key=lambda r:hashlib.sha256(str(r["eid"]).encode()).hexdigest())
    audit={"eligible_contacts":len(rows),"eligible_corridors":len({r["eid"] for r in valid}),
           "available":sorted(set.union(*(r["tags"] for r in valid))),"shown":sorted(covered),
           "absent_in_eligible":[c for c in categories if not any(c in r["tags"] for r in valid)],
           "available_but_omitted":[c for c in categories if c not in covered and any(c in r["tags"] for r in valid)]}
    return chosen,audit


def panel(ax,r,b,reveal,small=False):
    eid,t=r["eid"],r["t"]
    entry,hard=r["entry"],r["hard"]
    lo_t=min(t-24,int(entry.entry)-3)
    hi_t=max(t+6,int(r["learned"].exit.max()),int(hard.exit)) if reveal else t
    m=np.arange(eid+lo_t-100,eid+hi_t+1)
    tape=b.reindex(m)
    price=tape.close.shift(1)
    q=tape.close.shift(2).rolling(48)
    lo,hi=q.quantile(.1),q.quantile(.9)
    tick=tape.tick_volume
    v=(tape.high+tape.low+tape.close)/3*tick
    vw=(v.rolling(15).sum()/tick.rolling(15).sum()).shift(1)
    target=.5*(lo.at[eid+entry.entry]+hi.at[eid+entry.entry])
    keep=m>=eid+lo_t
    x=m[keep]-eid
    ax.fill_between(x,lo[keep],hi[keep],color="#b8cef4",alpha=.42,label="Стенки 48 мин")
    ax.plot(x,price[keep],color="#202b3b",lw=1.5,label="Закрытие M1")
    ax.plot(x,vw[keep],color="#b47b08",lw=1.2,label="VWAP 15")
    ax.hlines(target,entry.entry,hi_t,color="#34729b",linestyle="--",lw=.9,label="Цель контроля при входе")
    ax.hlines(entry.stop,entry.entry,hi_t,color="#bc4444",linestyle=":",lw=1.2,label="Исходный стоп")
    ax.scatter([entry.entry],[entry.entry_price],marker="^" if entry.side==1 else "v",s=55,color="#146e4e",label="Общий вход",zorder=6)
    ax.axvline(t,color="#735295",ls="--",lw=1,label="Момент решения")
    stamp=pd.Timestamp(eid+t,unit="m",tz="UTC")
    name="Лонг" if entry.side==1 else "Шорт"
    ax.set_title(f"{r['id']}   {name}   •   {stamp:%d.%m.%Y  %H:%M} UTC",loc="left",weight="bold",size=10 if small else 12)
    ax.set_ylabel("USD/oz",fontsize=9)
    ax.ticklabel_format(axis="y",style="plain",useOffset=False)
    ax.grid(alpha=.18)
    ax.tick_params(labelsize=8)
    risk=abs(entry.entry_price-entry.stop)
    if reveal:
        for j,tr in enumerate(r["learned"].itertuples()):
            ax.plot([tr.entry,tr.exit],[tr.entry_price,tr.exit_price],color="#13644a",lw=1.8,marker="o",ms=4,
                    label="Игрок, исполнения" if j==0 else None)
        ax.scatter(hard.exit,hard.exit_price,marker="x",color="#9b2e34",s=50,zorder=6,label="Выход базового игрока")
        subtitle=f"Действие: {r['action']}   |   Игрок {r['learned'].net.sum():+.2f}   |   Контроль {hard.net:+.2f}"
    else:
        subtitle=f"Вход {entry.entry_price:.2f}   |   Стоп {entry.stop:.2f}   |   Расстояние до стопа при входе {risk:.2f}"
    ax.set_xlabel("Минуты от начала окна\n"+subtitle,fontsize=8 if small else 9)
    if not small:
        ax.legend(ncol=3,fontsize=8,loc="best")


def run(reveal_only=False):
    _,raw,_=next(events.source_years(events.SOURCE,"xauusd_m1_full.csv",2026,2026))
    b=events.as_bars(raw).set_index("minute")
    chosen,audit=select(collect(OUT,b))
    root=OUT/"visual_review"
    for folder in ("prefix","reveal"):
        (root/folder).mkdir(parents=True,exist_ok=True)
    safe=[]
    private=[]
    for i,r in enumerate(chosen):
        r["id"]=f"c{i+1:02d}"
        stamp=r["eid"]+r["t"]
        safe.append(dict(case_id=r["id"],decision_second=int(stamp%1440)*60,
                         side="LONG" if r["entry"].side==1 else "SHORT",
                         time_utc=str(pd.Timestamp(stamp,unit="m",tz="UTC")),
                         entry_utc=str(pd.Timestamp(r["eid"]+r["entry"].entry,unit="m",tz="UTC")),
                         entry=float(r["entry"].entry_price),stop=float(r["entry"].stop),
                         prefix=f"prefix/{r['id']}.png"))
        private.append(dict(case_id=r["id"],episode_id=r["eid"],t=r["t"],delta=r["delta"],tags=sorted(r["tags"]),
                            selector=r["selection"],action=r["action"],hard=r["hard"].to_dict(),
                            learned=r["learned"].to_dict(orient="records")))
    panels = [(True,"reveal")] if reveal_only else [(False,"prefix"),(True,"reveal")]
    for reveal,name in panels:
        for r in chosen:
            fig,ax=plt.subplots(figsize=(9,4.7),layout="constrained")
            panel(ax,r,b,reveal)
            fig.savefig(root/name/(r["id"]+".png"),dpi=132)
            plt.close(fig)
        fig,axes=plt.subplots((len(chosen)+1)//2,2,figsize=(13,3.7*((len(chosen)+1)//2)),squeeze=False,layout="constrained")
        for ax,r in zip(axes.ravel(),chosen):
            panel(ax,r,b,reveal,small=True)
        for ax in axes.ravel()[len(chosen):]:
            ax.set_visible(False)
        handles,labels=axes.flat[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc="outside lower center",ncol=4,fontsize=8)
        fig.suptitle("Исполнения игрока и контроля" if reveal else "Состояние открытой позиции до решения",fontsize=16)
        fig.savefig(root/name/"sheet.png",dpi=145)
        plt.close(fig)
    if not reveal_only:
        write(root/"prefix_cases.json",dict(cases=safe,units="UTC, minute-open proxy, roundtrip 0.50 USD/oz; quoted spread unknown"))
    write(root/"reveal"/"selection_and_fills.json",dict(coverage=audit,cases=private))
    print("masked cases",len(chosen),"at",root)

if __name__=="__main__":
    import sys
    run(reveal_only="--reveal-only" in sys.argv)


