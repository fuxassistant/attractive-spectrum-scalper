"""Early book response vs price confirmation at the same first wall. One opportunity per slot."""
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.landmark_rules_v1 import context,engine
from . import tape

OUT=Path("research_results/contact_player_v1")
IX={name:i for i,name in enumerate(context.FEATURES)}
MICRO=["add_bid_5s","remove_bid_5s","add_ask_5s","remove_ask_5s",
       "trade_buy_5s","trade_sell_5s","imbalance_l1"]
MODES=("immediate","price","book","book_and_room")
TARGETS=(("center",.50),("far",.78))

def signals(day,idx,window,j,side,lo,hi):
    bid,ask,mid,good=window
    width=hi-lo
    found={"immediate":j}
    censored=False
    for k in range(j+1,min(j+13,engine.SPAN-2)):
        if not good[k]:
            censored=True
            break
        loc=(mid[k]-lo)/width if side==1 else (hi-mid[k])/width
        if loc<=-.12 or loc>=.46:
            break
        if loc>.22:
            found.setdefault("price",k)
        # Opposing completed trades met by displayed supporting liquidity. This is an observable hypothesis.
        x=day["x"][idx+k]
        if not day["valid"][idx+k] or not all(x[IX[n+"__known"]]>0 for n in MICRO):
            continue
        ab,rb,aa,ra,buy,sell,imb=[x[IX[n]] for n in MICRO]
        supporting_change=side*((ab-rb)-(aa-ra))
        aggressive=side*(buy-sell)
        same_or_better=bid[k]>=bid[j] if side==1 else ask[k]<=ask[j]
        if loc<=.22 and supporting_change>0 and aggressive<0 and same_or_better and side*imb>=0:
            found.setdefault("book",k)
            # Includes both halves of the estimated spread for a roundtrip at the current quote.
            room=side*((lo+hi)/2-mid[k])-(ask[k]-bid[k])-engine.FEE
            if room>=.10-1e-8:
                found.setdefault("book_and_room",k)
    return found,censored


def run():
    population=pd.read_parquet(OUT/"opportunities.parquet")
    records=[]
    for path in tape.day_paths():
        date=path.name
        part=population[population.date==date]
        if part.empty:continue
        day=context.load_day(path.resolve())
        for r in part.itertuples():
            origin=r.anchor_ns-engine.SECOND
            i=day["t_ns"].searchsorted(origin)
            w=tape.quote_window(day,i)
            lo,hi=day["B"][i],day["C"][i]
            options,missing=signals(day,i,w,r.touch_offset,r.side,lo,hi)
            for mode in MODES:
                j=options.get(mode,-1)
                for objective,frac in TARGETS:
                    unknown=missing and j<0
                    tr=[]
                    if j>=0:
                        tr,unknown=engine.simulate(*w,lo,hi,.22,False,frac,.12,120,False,False,j,r.side)
                    gain=sum(leg[8] for leg in tr)
                    net=np.nan if unknown else gain
                    if mode=="immediate" and objective=="center":
                        assert np.isclose(net,r.now_net,equal_nan=True)
                    records.append(dict(date=date,anchor_ns=r.anchor_ns,side=r.side,mode=mode,target=objective,
                            signal=j,elapsed=j-r.touch_offset if j>=0 else -1,net=net,known_legs=len(tr),
                            unknown=int(unknown),gross_mid=sum(a[9] for a in tr)))
    f=pd.DataFrame(records)
    f.to_parquet(OUT/"early_book.parquet",index=False)
    rows=[]
    for label,dates in [("cal",["2026-08-26"]),("aug",["2026-08-27","2026-08-28"]),
                         ("feb",f.loc[f.date.str.startswith("2026-02"),"date"].unique()),
                         ("later",f.loc[f.date>"2026-08-28","date"].unique())]:
        sub=f[f.date.isin(dates)]
        for (mode,target),g in sub.groupby(["mode","target"]):
            positive=g.net.gt(0).sum()
            ref=sub[(sub["mode"]=="immediate")&(sub.target==target)].set_index("anchor_ns").net
            matched=g.signal.ge(0)&g.net.notna()&g.anchor_ns.map(ref).notna()
            dist=g.loc[matched,"net"]-g.loc[matched,"anchor_ns"].map(ref)
            rows.append(dict(period=label,mode=mode,target=target,contacts=len(g),triggered=g.signal.ge(0).sum(),
                    known_legs=g.known_legs.sum(),unknown=g.unknown.sum(),known_net=g.net.sum(),winners=positive,
                    paired_entered=matched.sum(),timing_delta=dist.sum(),median_delay=g.elapsed[g.elapsed>=0].median()))
    pd.DataFrame(rows).to_csv(OUT/"early_book.csv",index=False)

if __name__=="__main__":
    run()
