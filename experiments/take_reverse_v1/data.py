"""Matched choices at the first centre take, including immediate switches at the same open."""
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from experiments.amplitude_player_v1 import events, execution as ex, learner as old
from experiments.amplitude_context_v2.context import OUT as V2
from experiments.amplitude_context_v2.train import attach

OUT = Path("research_results/take_reverse_v1")
STATIC = ["width","side","age_min","own_visits","opposite_visits","own_roundtrips",
          "compression_w","today_open","prev_close","vw_gap_3","vw_gap_15","vw_gap_60","vw_std_today"]
SEQ = ["close_center","body","range","volume","fast_gap","slow_gap"]

@njit
def flip_path(bars, start, minute, side, lo, hi, end, gap, expiry):
    # Each action is decided on the preceding close, filled at minute's open.
    mid=(lo+hi)/2
    wall=lo if side==1 else hi
    total=0.
    n=0
    first=np.nan
    while minute+9<=expiry and (minute<end or (gap and minute==end)):
        s=-side if n%2==0 else side
        target=wall if n%2==0 else mid
        stop=lo-.1*(hi-lo) if s==1 else hi+.1*(hi-lo)
        rec=ex._exit(bars,minute-start,minute,s,stop,target,.25*(hi-lo),9,.5,-1,0)
        n+=1
        if rec[0]!=1:
            return first,np.nan,n
        total+=rec[6]
        if n==1:
            first=rec[6]
        if int(rec[12])!=ex.TARGET:
            break
        minute=int(rec[13])
    return first,total,n


def inputs(y):
    if y=="q1":
        folder=V2/"q1"
        _,raw,_=next(events.source_years(events.SOURCE,"xauusd_m1_full.csv",2026,2026))
        b=events.as_bars(raw)
        b=b[b.minute<pd.Timestamp("2026-04-01",tz="UTC").value//60_000_000_000]
        tail=pd.read_parquet(old.EVENT_ROOT/"2025/bars.parquet").tail(12000)
        _,_,_,obs=events.make_year(b,events.schedule(pd.bdate_range("2026-01-01","2026-03-31")),tail)
        return b,pd.read_parquet(folder/"events.parquet"),obs,pd.read_parquet(folder/"ledger.parquet")
    folder=(old.EVENT_ROOT if y<2026 else old.ROOT/"events_test_v1")/str(y)
    led=old.EXEC_ROOT/str(y)/"ledger.parquet" if y<2026 else old.ROOT/"test_run_v1/score/event_outcomes.parquet"
    return (pd.read_parquet(folder/"bars.parquet"),attach(pd.read_parquet(folder/"events.parquet"),[y]),
            pd.read_parquet(folder/"observation.parquet"),pd.read_parquet(led))


def build(y,selected):
    b,e,obs,led=inputs(y)
    start=int(b.minute.min())
    bars=np.full((b.minute.max()-start+1,5),np.nan)
    bars[b.minute-start]=b[ex.BAR_COLS].to_numpy()
    hard=led[led.arm==0].set_index("event_id").loc[e.event_id].reset_index()
    if y in (2024,2025,2026,"q1"):
        ids=selected.loc[selected.event_id.isin(e.event_id),["event_id","arm"]]
        hard=led.merge(ids,on=["event_id","arm"]).set_index("event_id")
        gates=e[e.event_id.isin(hard.index)].copy()
        hard=hard.loc[gates.event_id].reset_index()
    else:
        gates=e.copy()
    by_side={k:(v.decision_minute.to_numpy(),v.event_id.to_numpy()) for k,v in e.groupby(["episode_id","side"])}
    ref=led[led.arm==0].set_index("event_id")
    obs=obs.set_index("episode_id")
    gates["gate"]=hard.exit_minute.to_numpy()
    hits=gates[hard.reason.eq("target").to_numpy()].copy()
    records=[]
    sequences=[]
    for r in hits.itertuples():
        end,reason=obs.loc[r.episode_id,["end_minute","end_reason"]]
        t=int(r.gate)
        if t+9>r.episode_id+120 or (t>=end and not(reason==3 and t==end)):
            continue
        i=t-start
        seq=bars[i-22:i]
        if len(seq)!=22 or not np.isfinite(seq).all():
            # The last 22 bars are available from formation, unless the stored day's source starts late.
            continue
        assert bars[i,0]==hard.loc[hard.event_id.eq(r.event_id),"exit_price"].iloc[0]
        first,total,n=flip_path(bars,start,t,r.side,r.lower,r.upper,int(end),reason==3,r.episode_id+120)
        wait=0.
        wait_id=-1
        opp=by_side.get((r.episode_id,-r.side))
        if opp is not None:
            j=opp[0].searchsorted(t,side="right")
            if j<len(opp[0]):
                wait_id=int(opp[1][j])
                wait=ref.at[wait_id,"net"]
        if wait_id==-1 and reason==3 and end<r.episode_id+111:
            wait=np.nan
        typical=seq[:,[1,2,3]].mean(axis=1)
        ticks=seq[:,4]
        path=[]
        for j in range(14,22):
            o,h,l,c,v=seq[j]
            gaps=[]
            for w in (3,15):
                sl=slice(j-w+1,j+1)
                avg=np.average(typical[sl],weights=ticks[sl]) if ticks[sl].sum() else typical[sl].mean()
                gaps.append(r.side*(c-avg)/r.width)
            path.append([r.side*(c-(r.lower+r.upper)/2)/r.width,r.side*(c-o)/r.width,(h-l)/r.width,np.log1p(v),*gaps])
        records.append(dict(event_id=r.event_id,episode_id=r.episode_id,gate=t,wait_id=wait_id,
                            reverse=first,chain=total,n_chain=n,wait=wait,year=str(y),
                            first_hold=t-r.decision_minute,**{k:getattr(r,k) for k in STATIC}))
        sequences.append(path)
    return pd.DataFrame(records),np.asarray(sequences,dtype="float32")

if __name__=="__main__":
    t=pd.read_parquet(V2/"trades.parquet").query("role=='day_vwap_active_one_managed'")
    frames=[]
    seqs=[]
    for year in [*range(2013,2027),"q1"]:
        f,s=build(year,t)
        frames.append(f)
        seqs.append(s)
        print(year,len(f),flush=True)
    pd.concat(frames,ignore_index=True).to_parquet(OUT/"gates.parquet",index=False)
    np.save(OUT/"sequence.npy",np.concatenate(seqs))
