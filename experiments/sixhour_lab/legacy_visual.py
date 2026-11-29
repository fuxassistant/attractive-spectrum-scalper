"""Blind chart at each of the four independently sampled M1 prefix checks."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .legacy import SCRATCH,RESULT

VIS=RESULT/"four_weeks"


def generate(reveal):
    dest=VIS/("outcomes" if reveal else "prefix")
    dest.mkdir(parents=True,exist_ok=True)
    if reveal and not (VIS/"blind_review.json").exists():raise RuntimeError("blind record pending")
    cases=json.loads((RESULT/"prefix_checks.json").read_text())["cases"]
    rep=SCRATCH/"market_repr_v1"
    zones=pd.read_parquet(rep/"poi_versions.parquet")
    price_cols=["timestamp_ms","available_ms","open","high","low","close","sma_30","sma_90","tick_volume","atr_prior20"]
    index=[]
    for j,case in enumerate(cases):
        name=f"v{j+1:02d}"
        stamp=pd.Timestamp(case["cut"])
        ms=stamp.value//1_000_000
        lines=pd.read_parquet(rep/"lines"/(stamp.strftime("%Y-%m")+".parquet"),columns=price_cols)
        data=lines[lines.available_ms.between(ms-120*60000,ms+(30*60000 if reveal else 0))].copy()
        before=data[data.available_ms<=ms];last=before.iloc[-1]
        assert last.available_ms==ms
        published=zones[zones.available_ms<=ms]
        visible=published[published.available_ms.eq(published.available_ms.max())].copy()
        close=last.close
        side=1 if last.sma_30>last.sma_90 else -1
        visible["distance"]=np.where(visible.low>close,visible.low-close,
            np.where(visible.high<close,close-visible.high,0.))
        visible=visible.sort_values("distance")
        goal=(visible.low if side>0 else visible.high)
        room=side*(goal-close)
        ahead=visible[room>.25]
        target=float(ahead.iloc[0].low if side>0 else ahead.iloc[0].high) if len(ahead) else None
        x=(data.available_ms-ms)/60000.
        fig,axes=plt.subplots(2,1,figsize=(9,5.6),sharex=True,layout="constrained",gridspec_kw={"height_ratios":[3.4,1]})
        ax,ax2=axes
        ax.vlines(x,data.low,data.high,color="#8393a2",alpha=.65,linewidth=.9)
        ax.plot(x,data.close,c="#172c3c",lw=1.35,label="Закрытие M1")
        ax.plot(x,data.sma_30,c="#c6612a",lw=1.5,label="SMA 30")
        ax.plot(x,data.sma_90,c="#3d7697",lw=1.4,label="SMA 90")
        pad=max(1.,np.ptp(before.close)/5)
        amin=data.low.min()-pad;amax=data.high.max()+pad
        for z in visible.itertuples():
            if z.low>amax or z.high<amin: continue
            ax.axhspan(z.low,z.high,color="#639778",alpha=.17)
        if target is not None and amin<=target<=amax:
            ax.axhline(target,color="#397447",ls="--",lw=1.4,label="Ближняя граница по ходу SMA")
        ax.set_ylim(amin,amax)
        ax.set_ylabel("XAUUSD · USD/oz")
        ax.set_title(f"{name} · {stamp.strftime('%d.%m.%Y %H:%M')} UTC · {'LONG' if side>0 else 'SHORT'} со стороны SMA",
            loc="left",fontweight="bold")
        ax.legend(fontsize=8,ncol=2,loc="best")
        ax2.bar(x,data.tick_volume,width=.9,color="#60788a")
        ax2.set_ylabel("Тики / мин");ax2.set_xlabel("Минуты от решения")
        for a in axes:
            a.spines[["top","right"]].set_visible(False)
            a.axvline(0,c="#9b2a36",lw=1.2,ls=":")
        fig.savefig(dest/(name+".png"),dpi=135);plt.close(fig)
        record=dict(case_id=name,decision_second=int(stamp.hour*3600+stamp.minute*60),
            when=stamp.isoformat(),side="LONG" if side>0 else "SHORT",close=close,
            target=target,atr=float(last.atr_prior20),available_book=False)
        if reveal:
            future=data[data.available_ms>ms]
            if len(future)!=30:record["support"]="INCOMPLETE"
            else:record["support"]="COMPLETE"
            move=side*(future.close.iloc[-1]-close)
            adverse=(close-future.low.min()) if side>0 else (future.high.max()-close)
            record.update(paper_30m_move=float(move),max_adverse=float(adverse),first_open=float(future.open.iloc[0]))
            if target is not None:
                hit=future.high.ge(target) if side>0 else future.low.le(target)
                record["range_reached"]=bool(hit.any())
                record["first_hit_min"]=int((future[hit].available_ms.iloc[0]-ms)/60000) if hit.any() else None
        index.append(record)
    path=VIS/("outcome_cases.json" if reveal else "prefix_cases.json")
    path.write_text(json.dumps(dict(cases=index),ensure_ascii=False,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--reveal",action="store_true")
    generate(p.parse_args().reveal)
