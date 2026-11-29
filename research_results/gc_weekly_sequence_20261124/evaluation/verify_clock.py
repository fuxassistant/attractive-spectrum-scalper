"""Rebuild the chosen opposite-brick exits and timer fills from physical BBO on stratified slots."""
import json
import numpy as np
import pandas as pd
from clock_policy import data
from ledger import HERE,RESEARCH,OLD,NS
from visual import module


def main():
    prices=data()
    z=prices[prices.common.eq(True)&prices.net15.notna()].copy()
    z["timing"]=np.select([z.exit15<=z.entry_ns+180*NS+NS//10,z.exit15<=z.entry_ns+300*NS+NS//10],
                          ["reverse_before_3","reverse_3_to_5"],default="beyond_5")
    examples=z.groupby(["base","timing"],sort=True).sample(n=1,random_state=1705)
    previous=RESEARCH/"gc_break_risk_20261124/atlas/build_atlas.py"
    lib=module("historical_native_lookup",previous)
    lib.NATIVE=lib.native.replay.source_catalog()
    zeros=pd.read_csv(OLD/"data/sessions.csv").set_index(["date","symbol"]).zero
    tested=[]
    for r in examples.itertuples():
        tape,runs=lib.tape(r.utc_date,r.date)
        start,stop=runs[r.segment_start]
        t=tape["available_ns"][start:stop]
        bid=tape["bid_nano"][start:stop]
        ask=tape["ask_nano"][start:stop]
        mid=(bid+ask)//2
        step=int(r.scale*NS);zero=int(zeros.loc[(r.date,r.symbol)])
        native_anchor=np.flatnonzero((mid-zero)%step==0)[0]
        br=np.asarray(lib._crossings(mid[native_anchor:],step,2))[:-1]
        clock=t[native_anchor+br[:,0]]
        signal=clock==r.signal_ns
        assert signal.sum()==1 and br[signal,3].item()==r.side
        physical=clock[(clock>r.signal_ns)&(br[:,3]==-r.side)]
        original_first=physical[0] if len(physical) else np.inf
        e=t.searchsorted(r.entry_ns,side="right")-1
        entry=(ask[e] if r.side==1 else bid[e])/NS
        for minutes in [3,5,15]:
            deadline=r.entry_ns+60*minutes*NS
            trigger=max(r.entry_ns,original_first) if original_first<deadline else deadline
            close=int(trigger+NS//10)
            assert close==getattr(r,"exit"+str(minutes))
            k=t.searchsorted(close,side="right")-1
            cash=r.side*((bid[k] if r.side==1 else ask[k])/NS-entry)
            np.testing.assert_allclose(cash,getattr(r,"net"+str(minutes)),atol=1e-9)
            tested.append(dict(origin_id=r.origin_id,date=r.date,base=r.base,timing=r.timing,
                               cap_minutes=minutes,close_ns=close,checked_net=cash))
    pd.DataFrame(tested).to_csv(HERE/"clock_native_fills.csv",index=False)
    print(len(examples),"origins;",len(tested),"actual native brick/time+fill matches.")


if __name__=="__main__":main()
