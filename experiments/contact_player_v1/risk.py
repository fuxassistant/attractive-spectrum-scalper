"""Risk-conditioned grades on the chosen fully priced legs, using the observed liquidation side."""
import numpy as np
import pandas as pd
from . import tape
from experiments.landmark_rules_v1 import context,engine

def run():
    out=tape.OUT
    trades=pd.read_parquet(out/"opportunities.parquet")
    risk_rows=[]
    for path in tape.day_paths():
        group=trades[(trades.date==path.name)&((trades.date>="2026-08-26")|(trades.date<"2026-03"))]
        if group.empty:continue
        d=context.load_day(path.resolve())
        for r in group.itertuples():
            begin=d["t_ns"].searchsorted(r.anchor_ns-engine.SECOND)
            for arm in ("now","wait"):
                if getattr(r,arm+"_execution")!="closed": continue
                a,b=[getattr(r,arm+k) for k in ("_entry_fill","_exit_fill")]
                paid=getattr(r,arm+"_entry_price")
                net=getattr(r,arm+"_net")
                mark=d["bid" if r.side==1 else "ask"][begin+a:begin+b+1]
                gross=r.side*(mark-paid)
                assert np.isclose(gross[-1]-engine.FEE,net)
                pathp=np.r_[0.,gross]
                mae=-pathp.min()
                giveback=(np.maximum.accumulate(pathp)-pathp).max()
                risk=max(.20,.25*(r.C-r.B))
                strict=net>=.5*risk and mae<=.75*risk and giveback<=risk
                favorable=net>0 and mae<=1.5*risk and giveback<=2*risk
                risk_rows.append(dict(anchor_ns=r.anchor_ns,action=arm,net=net,mae=mae,giveback=giveback,
                                     hold=b-a,strict=strict,favorable=favorable,reason=getattr(r,arm+"_reason")))
    measures=pd.DataFrame(risk_rows)
    book=pd.read_parquet(out/"policy_book.parquet")
    sent=book[book.order & book.known].merge(measures,on=["anchor_ns","action"],how="left",validate="m:1")
    assert np.isfinite(sent.net).all() and np.allclose(sent.cash,sent.net)
    sent["period"]=np.select([sent.date<"2026-03",sent.date>"2026-08-28",sent.date=="2026-08-26"],["feb","forward","cal"],default="aug")
    sent.groupby(["period","policy"]).agg(fills=("anchor_ns","size"),net=("net","sum"),strict=("strict","sum"),
         favorable=("favorable","sum"),median_mae=("mae","median"),median_giveback=("giveback","median"),median_seconds=("hold","median")).to_csv(out/"risk_grades.csv")
    measures.to_parquet(out/"leg_grades.parquet",index=False)

if __name__=="__main__":run()
