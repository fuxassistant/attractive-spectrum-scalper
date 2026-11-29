"""Two disclosed outcome-selected examples of convergence with distinct economic meaning."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from experiments.small_take_player.inputs import folder
from .features import OUT,NS
from .moving_lines import LINES
from .organizer import DEST


def run():
    pool=pd.concat([pd.read_parquet(p) for p in sorted(LINES.glob("2026-0[678]-*.parquet"))],ignore_index=True)
    pool=pool[(pool.kind=="VWAP5")&(pool.distance>=1.5)&(pool.distance<=2.5)&(pool.moving==1)].copy()
    pool["share"]=pool.price_part/(pool.price_part+pool.line_part)
    sets=[pool[(pool.price_part<0)&(pool.frozen==0)],pool[(pool.share>=.90)&(pool.frozen==1)]]
    fig,axes=plt.subplots(2,1,figsize=(11,7.7),layout="constrained")
    receipts=[]
    for which,(g,ax) in enumerate(zip(sets,axes)):
        selected=g.iloc[np.argmin(np.abs(g.price_part-g.price_part.median()))]
        now=int(selected.uid.split("/")[-1])
        e=pd.read_parquet(DEST/(selected.date+".parquet"),columns=["uid","mid","y_deadline"])
        e=e[e.uid==selected.uid].iloc[0]
        s=pd.read_parquet(folder(selected.date)/"seconds.parquet",columns=["t","bid","ask","vw300","seg"])
        i=s.t.searchsorted(now,"right")-1
        left=s.t.searchsorted(now-240*NS)
        end=s.t.searchsorted(e.y_deadline,"right")
        idx=int(i+selected.moving_s)
        z=s.iloc[left:end]
        origin=s.vw300.iat[i]
        xx=(z.t-now)/NS
        m=(z.bid+z.ask)/2
        ax.axhspan(origin-.5,origin+.5,color="#3f7867",alpha=.10,label="исходная область ±0.50")
        ax.axhline(origin,color="#38816b",ls="--",lw=1.2,label="VWAP в момент решения")
        ax.plot(xx,m,color="#253f58",lw=1.2,label="цена mid")
        ax.scatter(0,e.mid,color="#253f58",marker="D",s=27,zorder=6,label="нативный mid в момент решения")
        ax.plot(xx,z.vw300,color="#c16b33",lw=2,label="обновляемая VWAP за 5 минут")
        ax.scatter((s.t.iat[idx]-now)/NS,(s.bid.iat[idx]+s.ask.iat[idx])/2,color="#b24a42",s=36,zorder=5,
                   label="первое сближение с текущей VWAP")
        ax.axvline(0,lw=1,color="#444")
        stamp=pd.Timestamp(now,unit="ns",tz="UTC").strftime("%d.%m.%Y %H:%M:%S UTC")
        title=("Цена ушла от первоначальной цели" if which==0 else "Цена прошла к первоначальной цели")
        ax.set_title(f"{title}  ·  {stamp}",loc="left",fontsize=12)
        ax.set_xlabel("Секунды от решения");ax.set_ylabel("GC, USD/oz");ax.grid(alpha=.16)
        if which==0:ax.legend(fontsize=8,ncol=2,loc="best")
        receipts.append(dict(uid=selected.uid,price_contribution=float(selected.price_part),
                             line_contribution=float(selected.line_part),moving_seconds=float(selected.moving_s),
                             frozen_hit=int(selected.frozen),dynamic_hit=int(selected.moving),candidates_in_subgroup=len(g)))
    fig.savefig(OUT/"moving_vs_frozen.png",dpi=145)
    plt.close(fig)
    (OUT/"moving_examples.json").write_text(json.dumps(receipts,indent=2),encoding="utf8")


if __name__=="__main__":
    run()
