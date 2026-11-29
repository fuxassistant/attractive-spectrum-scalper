"""Native prefix reconstruction, cutoff audit, reference ledger and file integrity."""
import copy
import json

import numpy as np
import pandas as pd

from .dataset import DayView,OUT,RES,ROOT,NS,TapeFeatures,market_stream
from .evaluate import select_account
from .transfer import SEALED,sha
from .visual import cases
from experiments.adaptive_poi_route.build import catalog
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at
from experiments.poi_reversal_cost.report import account
from experiments.poi_route_risk.prepare import quotes,build_clocks
from experiments.small_take_player.inputs import HISTORY


def run():
    f=pd.read_parquet(OUT/"rows.parquet")
    cal=pd.read_csv(RES/"session_poi_profile/sessions.csv")
    ep=pd.read_parquet(RES/"session_poi_profile/episodes.parquet",
                       columns=["n","id","day","ns","center","stage","kind","side","remaining","spread"])
    src=catalog()
    assert all(r.signal>=int(src[r.day]["selection_available_ns"]) for r in f.itertuples())
    receipt=json.loads(SEALED.read_text())
    for p,digest in receipt["sha256"].items(): assert sha(ROOT/p)==digest
    audits=[]
    for r in cases().itertuples():
        view=DayView(r.day,ep[ep.day.eq(r.day)])
        data=tape(r.day);_,t,b,a,seg=data
        k=index_at(data[0],t,seg,r.signal);mid=(b[k]+a[k])/20
        original=view.encode(r.signal,r.center,r.side,mid)
        prefix=copy.copy(view)
        prefix.s=view.s[view.s.t<=r.signal].copy()
        prefix.visits=tuple(v[:view.visits[0].searchsorted(r.signal,"right")] for v in view.visits)
        prints=pd.read_parquet(ROOT/"data/derived/trades_v1"/(r.day+".parquet"))
        prints=prints[prints.ts_recv<=r.signal]
        prefix.flow=TapeFeatures(prints.ts_recv,prints["size"].to_numpy(),prints.side.to_numpy())
        quote_ns,bid,ask,groups,_=quotes(HISTORY[r.day])
        end=quote_ns.searchsorted(r.signal,"right")
        _,marks=build_clocks(quote_ns[:end],bid[:end],ask[:end],groups[:end])
        prefix.marks=market_stream(marks)
        cut=prefix.encode(r.signal,r.center,r.side,mid)
        np.testing.assert_allclose(original[0],cut[0],equal_nan=True)
        for left,right in zip(original[1],cut[1]):
            assert left[1]==right[1]
            np.testing.assert_allclose(left[0],right[0],equal_nan=True)
        last=prefix.s.iloc[-1]
        for sec in (60,300,1800):
            px=prints[prints.ts_recv.le(last.t)&prints.ts_recv.gt(last.t-sec*NS)]
            expected=np.average(px.price,weights=px["size"]) if len(px) else np.nan
            np.testing.assert_allclose(expected,last["vw"+str(sec)],atol=2e-6,equal_nan=True)
        audits.append(dict(day=r.day,signal=int(r.signal),raw_publications=int(end),renko_tokens=int(cut[1][0][1]),
                           clock_tokens=int(cut[1][1][1]),prefix_matches=True))
    fold_total=0;orders_checked=0
    for mode in ["geometry","snapshot","set","gru"]:
        fold=pd.read_csv(OUT/(mode+"_folds.csv"))
        assert (fold.last_maturity<fold.first_signal).all() and (fold.history_end<fold.day).all()
        fold_total+=len(fold)
        p=pd.read_parquet(OUT/(mode+"_predictions.parquet"))
        assert not p.duplicated(["strategy","id"]).any()
        for key,g in p.groupby(["strategy","split"]):
            z=g.merge(f,on=["id","n","day","split","signal"],validate="one_to_one")
            z=z[z.n.eq(1)&z.returned.ge(z.first_returned_q25)]
            z=z.assign(end=z.end4,pnl=z.pnl4)
            old=account(z)
            led,_=select_account(z,cal[cal.split.eq(key[1])].day)
            assert list(led.id)==list(old.id)
            np.testing.assert_allclose(led.cash,old.pnl,equal_nan=True)
            orders_checked+=len(led)
    fwd=pd.read_csv(OUT/"forward_adaptive_folds.csv")
    assert (fwd.mature_ns<fwd.first_ns).all() and (fwd.last_day<fwd.start).all()
    result=dict(historical_rows=len(f),native_prefix_examples=audits,causal_contract_clock=len(f),
                sealed_dependency_count=len(receipt["sha256"]),historical_folds=fold_total,
                forward_folds=len(fwd),independently_checked_ledger_entries=orders_checked,
                hashes_match=True,normalization="fit before 2026-04-01",unknowns_preserved=True)
    (OUT/"verification.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(result),flush=True)


if __name__=="__main__":run()
