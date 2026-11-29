"""Four sampled weeks, one actual delayed-entry decision per week, with a separate reveal."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.adaptive_poi_route.replay import evaluate_arm
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT, NS, index_at
from .study import OUT, book


def choose():
    four = pd.read_parquet(OUT / "repeated_four.parquet").query("split=='test'")
    eligible = book(four, np.full(len(four), "delay", dtype=object))
    f = four[four.id.isin(eligible.id)].merge(
        pd.read_parquet(OUT / "episodes.parquet")[["id","side","center","deadline","kind"]], on="id")
    f["week"] = pd.to_datetime(f.day).dt.to_period("W").astype(str)
    weekly = f.groupby("week").day.nunique()
    rng = np.random.default_rng(20261128)
    weeks = sorted(rng.choice(weekly[weekly >= 3].index, 4, replace=False))
    rows = []
    for k, week in enumerate(weeks):
        g = f[(f.week == week) & ((f.n == 1) if k%2 == 0 else (f.n > 1))]
        preferred = g[g.side == (1 if k < 2 else -1)]
        rows.append((preferred if len(preferred) else g).iloc[
            rng.integers(len(preferred) if len(preferred) else len(g))])
    return rows


def render(reveal):
    folder = OUT / "visual"
    folder.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13,8), constrained_layout=True)
    cases, audits = [], []
    for k, (r, ax) in enumerate(zip(choose(), axes.flat),1):
        cid = "c0" + str(k)
        data = tape(r.day)
        raw,t,b,a,seg = data
        s = int(r.delay_sig)
        side = -int(r.side)
        direction = "LONG" if side == 1 else "SHORT"
        i = index_at(raw,t,seg,s)
        anchor = index_at(raw,t,seg,int(r.ns)+LAT)
        stop = ((a[anchor] if side==1 else b[anchor])/10.) - side*2.
        target = r.center - side*.5
        decision = pd.Timestamp(s,tz="UTC")
        cases.append(dict(case_id=cid,side=direction,decision_second=(s%int(86400*NS))/NS,
                          day=r.day,target=target,stop=stop,center=r.center,kind=r.kind))
        start = max(t.searchsorted(s - 5*60*NS),t.searchsorted(int(r.ns)-3*60*NS))
        end = s
        if reveal:
            out = evaluate_arm(data,s,side,r.deadline,target=target,stop=stop)
            assert np.isclose(out["pnl"],r.delay) and out["exit_ns"]==r.delay_end
            end = min(int(r.deadline)-1,max(s+4*60*NS,out["exit_ns"]))
            audits.append(dict(case_id=cid,signal=s,**out))
        ix = np.arange(start,t.searchsorted(end,"right"))
        ix = ix[seg[ix]==seg[i]]
        xs = (t[ix]-s)/(60*NS)
        ax.step(xs,b[ix]/10.-r.center,where="post",color="#2b637d",lw=.8,label="bid")
        ax.step(xs,a[ix]/10.-r.center,where="post",color="#cb8a50",lw=.65,label="ask")
        ax.axhspan(-.5,.5,color="#b5bfc5",alpha=.22)
        ax.axhline(target-r.center,color="#18805c",ls="--",lw=1,label="цель")
        ax.axhline(stop-r.center,color="#ae4242",ls="--",lw=1,label="стоп")
        ax.axvline(0,color="#3d3d3d",lw=1,label="решение")
        ax.scatter([(int(r.ns)+LAT-s)/(60*NS)],[(b[anchor]+a[anchor])/20.-r.center],
                   marker="o",color="#806b9f",s=25,label="уход на $4 (через 100 мс)")
        if reveal:
            ax.scatter([(out["entry_ns"]-s)/(60*NS),(out["exit_ns"]-s)/(60*NS)],
                       [out["entry_px"]-r.center,out["exit_px"]-r.center],c=["#24242b","#a22a43"],s=40,zorder=5)
        ax.set_title(f"{cid}   {r.day}   {decision.strftime('%H:%M:%S')} UTC   {direction}   визит {r.n}",fontsize=11)
        ax.set_ylabel(f"USD/oz от POI {r.center:.2f}")
        ax.set_xlabel("Минуты от решения")
        ax.grid(alpha=.15)
    handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.suptitle("Отложенный вход к POI · "+("исполнение и последующая цена" if reveal else "видимая история при решении"),fontsize=15)
    fig.legend(handles,labels,loc="lower center",ncol=6,bbox_to_anchor=(.5,-.035),frameon=False)
    name="outcome" if reveal else "prefix"
    fig.savefig(folder/(name+".png"),dpi=115,bbox_inches="tight")
    plt.close(fig)
    (folder/(name+"_cases.json")).write_text(json.dumps({"cases":audits if reveal else cases},indent=2),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--reveal",action="store_true")
    render(parser.parse_args().reveal)
