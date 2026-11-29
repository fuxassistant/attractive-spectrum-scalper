"""A comparable returned/stopped pair explains the payout asymmetry of a high recovery probability."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from experiments.brick_risk_player.build import tape
from .features import OUT,NS
from .rescue import RESCUE


def select():
    heads=pd.read_parquet(OUT/"recovery_probability_heads.parquet")
    h=heads[(heads.stage=="bounce")&(heads.tag=="with")&(heads.flow_success>=.80)]
    cols=["uid","tag","date","side","unit","paid","decision_ns","dip_signal","bounce_signal","end","reason","bounce_same","base"]
    parts=[]
    for p in sorted(RESCUE.glob("*.parquet")):
        if not "2026-06-01"<=p.stem<="2026-09-01":continue
        z=pd.read_parquet(p,columns=cols);s=pd.read_parquet(RESCUE/"states"/p.name,columns=["uid","stage","tag","adverse","spread"])
        parts.append(z.merge(s[s.stage.eq("bounce")],on=["uid","tag"],validate="one_to_one"))
    g=pd.concat(parts).merge(h[["uid","tag","flow_success"]],on=["uid","tag"],validate="one_to_one")
    g=g[g.bounce_same.notna()&g.reason.isin([1,2])].sort_values("uid").copy()
    g["offset"]=g.unit*g.adverse;g["hour"]=pd.to_datetime(g.bounce_signal,utc=True).dt.tz_convert("America/New_York").dt.hour
    g["log_unit"]=np.log(g.unit)
    features=["flow_success","offset","log_unit","spread"]
    g[features]=g[features].astype(float)
    med=g[features].median();scale=(g[features].quantile(.75)-g[features].quantile(.25)).clip(lower=.01)
    # First choose the failure closest to the typical observable geometry; match a success on another date.
    losses=g[g.reason==2];i=((losses[features]-med)/scale).pow(2).sum(axis=1).idxmin();loss=losses.loc[i]
    good=g[(g.reason==1)&(g.side==loss.side)&(g.hour==loss.hour)&(g.date!=loss.date)]
    tree=cKDTree((good[features]-med)/scale);_,j=tree.query(((loss[features]-med)/scale).to_numpy(dtype=float))
    return good.iloc[int(j)],loss


def run():
    fig,axes=plt.subplots(2,1,figsize=(11,7.4),layout="constrained");details=[]
    for ax,r in zip(axes,select()):
        raw,t,b,a,seg=tape(r.date);side=r.side;anchor=r.bounce_signal
        l=np.searchsorted(t,r.decision_ns);stop=max(r.end,r.bounce_signal+200_000_000);u=np.searchsorted(t,stop,"right")
        ts=t[l:u];mark=(b[l:u] if side==1 else a[l:u])/10.;curve=side*(mark-r.paid)/r.unit
        x=(ts-anchor)/NS;ax.step(x,curve,where="post",color="#335d71",lw=1.)
        ax.axhline(0,color="#3d806e",ls="--",lw=1.,label="исходная оплаченная цена")
        ax.axhline(-3,color="#aa6057",ls="--",lw=1.,label="граница опровержения")
        ax.axvline((r.dip_signal-anchor)/NS,color="#a17c47",lw=.9,ls=":",label="первоначальная просадка")
        ax.axvline(0,color="#343434",lw=.9,label="подтверждённый откат")
        ax.axvspan(x.min(),0,color="#c4d0d3",alpha=.17)
        tag="возврат" if r.reason==1 else "защита"
        ax.set_title(f"{r.date} · {'LONG' if side==1 else 'SHORT'} · прогноз {r.flow_success:.1%} · {tag} · добавка {r.bounce_same:+.2f} USD",loc="left",fontsize=11)
        ax.set_ylabel("Исполняемый ход\nв единицах риска");ax.grid(axis="y",alpha=.15)
        ax.set_ylim(min(-3.4,curve.min()-.2),max(.65,curve.max()+.2));ax.set_xlabel("Секунды относительно решения об отдельной ставке")
        details.append(dict(date=r.date,uid=r.uid,probability=r.flow_success,unit=r.unit,
                      remaining_to_paid=r.offset,remaining_to_stop=3*r.unit-r.offset,spread=r.spread,
                      outcome=tag,extra_cash=r.bounce_same,original_cash=r.base))
    axes[0].legend(fontsize=8,ncol=2,loc="best")
    fig.savefig(OUT/"similar_rechecks.png",dpi=140);plt.close(fig)
    (OUT/"similar_rechecks.json").write_text(json.dumps(details,indent=2,ensure_ascii=False),encoding="utf8")


if __name__=="__main__":run()
