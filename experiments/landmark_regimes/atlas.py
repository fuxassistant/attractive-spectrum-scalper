import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .calendar import REGULAR_NAMES
from .events import periods
from .native import OUT

LABELS={"Tokyo":"Токио · 09:00","SGE_open":"Шанхай · открытие 09:00","SGE_AM":"Шанхай · 10:15",
        "SGE_PM":"Шанхай · 14:15","SGE_night_open":"Шанхай · ночь 20:00","SGE_night_end":"Шанхай · конец ночи",
        "London":"Лондон · 08:00","LBMA_AM":"LBMA · 10:30","COMEX_legacy":"COMEX · 08:20",
        "NYSE":"Нью-Йорк · акции 09:30","LBMA_PM":"LBMA · 15:00","London_FX":"Лондон · FX 16:00",
        "GC_settle_open":"GC · расчёт 13:29","US_jobs":"США · занятость","US_CPI":"США · CPI",
        "US_JOLTS":"США · JOLTS","FOMC":"ФРС · решение","Fed_press":"ФРС · пресс-конференция"}


def profile():
    p=pd.read_parquet(OUT/"paired_events.parquet")
    baseline=p[p.offset.eq(0)][["day","clock","range_control","big8_control","flat2_control","chop_control"]]
    evt=pd.read_parquet(OUT/"event_windows.parquet").merge(baseline,on=["day","clock"],validate="many_to_one")
    records=[]
    for part,f in periods(evt):
        for (name,k),g in f.groupby(["clock","offset"]):
            record=dict(part=part,clock=name,offset=k,n=g.day.nunique())
            for metric in ("range","big8","flat2","chop"):
                v=g[[metric,metric+"_control"]].dropna()
                record[metric]=v.iloc[:,0].mean();record[metric+"_control"]=v.iloc[:,1].mean()
                record[metric+"_n"]=len(v)
                record[metric+"_delta"]=(v.iloc[:,0]-v.iloc[:,1]).mean()
            records.append(record)
    d=pd.DataFrame(records)
    d.to_csv(OUT/"timeline.csv",index=False)
    return d


def figure(p):
    v=p[p.part.eq("test")]
    names=[x for x in REGULAR_NAMES if x in set(v.clock)]
    offsets=[-15,-10,-5,0,5,10,15]
    a=v.pivot(index="clock",columns="offset",values="range_delta").loc[names,offsets]
    fig=plt.figure(figsize=(12.3,7.1),layout="constrained")
    grid=fig.add_gridspec(2,2,width_ratios=(1.35,1),height_ratios=(1,1))
    ax=fig.add_subplot(grid[:,0])
    tiles=ax.imshow(a,cmap="RdBu_r",vmin=-4,vmax=4,aspect="auto",interpolation="nearest")
    ax.set_xticks(range(len(offsets)),[f"{k:+d}" if k else "0" for k in offsets])
    ax.set_yticks(range(len(names)),[LABELS[x] for x in names],fontsize=9)
    for i in range(len(a)):
        for j in range(len(offsets)):
            val=a.iat[i,j]
            ax.text(j,i,f"{val:+.1f}",ha="center",va="center",color="white" if abs(val)>2.3 else "#242c31",fontsize=8)
    ax.set_title("Разница с местным фоном, USD/oz",loc="left",fontsize=12,pad=12)
    ax.set_xlabel("Начало пятиминутки относительно ориентира, мин")
    cb=fig.colorbar(tiles,ax=ax,orientation="horizontal",pad=.09,shrink=.83,extend="both")
    cb.set_label("Изменение среднего размаха midpoint")
    for idx,name in enumerate(("SGE_open","NYSE")):
        bx=fig.add_subplot(grid[idx,1])
        z=v[v.clock.eq(name)].sort_values("offset")
        bx.plot(z.offset,z.big8*100,color="#276c74",marker="o",lw=2,ms=4,label="исполн. +8 в любую сторону")
        bx.plot(z.offset,z.big8_control*100,color="#a57640",lw=1.5,ls="--",label="местный фон")
        bx.axvspan(0,4.9,color="#6696a5",alpha=.12);bx.axvline(0,color="#4d626b",lw=.7)
        bx.set(xlim=(-31,31),ylim=(0,75),ylabel="доля окон, %",xticks=[-30,-15,0,15,30])
        bx.set_title(LABELS[name],loc="left",fontsize=12);bx.grid(axis="y",alpha=.18)
        if idx==1:
            bx.legend(fontsize=8,loc="upper right")
            bx.set_xlabel("Начало пятиминутки, мин")
    fig.suptitle("GC   •   Поведение вокруг часов рынка   •   3 августа – 25 сентября 2026",fontsize=15)
    fig.savefig(OUT/"regimes.png",dpi=140);plt.close(fig)


def main():
    p=profile();figure(p)
    take=lambda path:pd.read_csv(OUT/path)
    datasets=dict(timeline=p,dirs=take("directions.csv"),cash=take("clock_trades.csv"),
                  delay=take("delay_profile.csv"))
    json_data={n:json.loads(d[d.part.isin(["test","fit","july","all"])].to_json(orient="records",double_precision=4))
               for n,d in datasets.items()}
    json_data["earlier"] = json.loads(take("earlier_gc.csv").to_json(orient="records", double_precision=4))
    html=Path(__file__).with_name("explorer.html").read_text(encoding="utf8")
    html=html.replace("__LABELS__",json.dumps(LABELS,ensure_ascii=False)).replace("__DATA__",json.dumps(json_data,separators=(",",":")))
    (OUT/"atlas.html").write_text(html,encoding="utf8")


if __name__=="__main__":main()
