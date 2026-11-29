"""Illustrate the first accepted/cancelled confirmations in the forward check. No outcome selection."""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import tape
from experiments.landmark_rules_v1 import context,engine

def run():
    book=pd.read_parquet(tape.OUT/"policy_book.parquet")
    opp=pd.read_parquet(tape.OUT/"opportunities.parquet")
    s=book[(book.policy=="rich_active")&(book.date>"2026-08-28")&(book.action=="wait")&
           (book.wait_state=="confirmed")].sort_values("anchor_ns")
    pair=s.groupby("accept",sort=False).first().reset_index()
    meta=pair.merge(opp,on=["anchor_ns","date"],suffixes=("","_observed"),validate="1:1")
    fig,axes=plt.subplots(1,len(meta),figsize=(5.8*len(meta),4.1),squeeze=False,layout="constrained")
    for ax,r in zip(axes[0],meta.itertuples()):
        path=next(p for p in tape.day_paths() if p.name==r.date)
        d=context.load_day(path.resolve())
        origin=r.anchor_ns-engine.SECOND
        t=origin+r.touch_offset*engine.SECOND
        rel=(d["t_ns"]-t)/engine.SECOND
        end=r.response_offset-r.touch_offset
        # No prices after the second decision, and no lines across missing timestamps.
        grid=np.arange(-10,end+1)
        wanted=t+grid*engine.SECOND
        idx=np.minimum(d["t_ns"].searchsorted(wanted),len(d["t_ns"])-1)
        ok=(d["t_ns"][idx]==wanted)&d["quote_valid"][idx]
        bid=np.where(ok,d["bid"][idx],np.nan)
        ask=np.where(ok,d["ask"][idx],np.nan)
        ax.fill_between(grid,bid,ask,color="#aac4d6",alpha=.55,step="post",label="Спред")
        ax.step(grid,bid,where="post",lw=1.2,color="#30566c",label="Bid")
        ax.step(grid,ask,where="post",lw=1.2,color="#9c513c",label="Ask")
        ax.axvline(0,color="#635488",lw=1,ls=":",label="Первое касание")
        ax.axvline(end,color="#285d40",lw=1,ls="--",label="Подтверждение")
        ax.hlines((r.B+r.C)/2,max(-10,-r.touch_offset),end,color="#2f775c",ls="-.",lw=1,label="Цель — центр")
        ax.hlines(r.B if r.side==1 else r.C,max(-10,-r.touch_offset),end,color="#767676",lw=1,label="Стенка входа")
        clock=pd.Timestamp(t+engine.SECOND,unit="ns",tz="UTC").strftime("%d.%m %H:%M:%S UTC")
        ax.set_title(("Войти" if r.accept else "Отказаться")+" после подтверждения\n"+clock)
        ax.ticklabel_format(style="plain",axis="y",useOffset=False)
        ax.set_xlabel("Секунды от первого касания")
        ax.set_ylabel("GC, USD/oz")
        ax.legend(fontsize=7,ncol=2)
    fig.savefig(tape.OUT/"confirmation_decisions.png",dpi=145)
    plt.close(fig)
    meta[["date","anchor_ns","touch_offset","response_offset","side","accept","now_score","wait_score","response_score",
          "touch_room_net_ref","response_room_net_ref","cash","now_net","wait_net"]].to_csv(tape.OUT/"figure_decisions.csv",index=False)
if __name__=="__main__": run()

