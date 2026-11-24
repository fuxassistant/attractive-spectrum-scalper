"""Independent scalar audit of every held-out switch and every selected waiting alternative."""
import numpy as np
import pandas as pd
from .data import OUT,inputs
from experiments.amplitude_player_v1.account import cohort_dates

def run():
    all_gates=pd.read_parquet(OUT/"decision_log.parquet")
    traces=[]
    for year in ("2024","2025","2026","q1"):
        bars,events,obs,ledger=inputs(int(year) if year!="q1" else year)
        bars=bars.set_index("minute")
        bounds=obs.set_index("episode_id")
        hard=ledger[ledger.arm==0].set_index("event_id")
        for r in all_gates[all_gates.year==year].itertuples():
            event=events.loc[events.event_id==r.event_id].iloc[0]
            t=r.gate
            side=-event.side
            entry_side=event.side
            lo,hi=event.lower,event.upper
            mid=(lo+hi)/2
            first_wall=lo if entry_side==1 else hi
            n=0
            total=0.
            bound=bounds.loc[r.episode_id]
            while t+9<=r.episode_id+120 and (t<bound.end_minute or (bound.end_reason==3 and t==bound.end_minute)):
                paid=bars.at[t,"open"]
                if not n:
                    assert np.isclose(hard.at[r.event_id,"exit_price"],paid)
                target=first_wall if n%2==0 else mid
                stop=lo-.1*(hi-lo) if side==1 else hi+.1*(hi-lo)
                tp=False
                marks=[0.]
                for age in range(1,10):
                    bar=bars.loc[t+age-1]
                    marks.extend([side*(bar.open-paid),side*(bar.close-paid)])
                    tp=side*(bar.close-target)>=0
                    if tp or side*(bar.close-stop)<=0:
                        break
                exit_price=bars.at[t+age,"open"]
                gross=side*(exit_price-paid)
                marks.append(gross)
                risk=max(.2,.25*(hi-lo))
                mae=-min(marks)
                giveback=max(np.maximum.accumulate(marks)-marks)
                net=gross-.5
                total+=net
                n+=1
                if n==1:
                    assert np.isclose(net,r.reverse)
                traces.append(dict(year=year,episode_id=r.episode_id,event_id=r.event_id,leg=n,
                    side=side,entry_minute=t,entry_price=paid,exit_minute=t+age,exit_price=exit_price,
                    target=target,stop=stop,take=tp,gross=gross,net=net,strict=net>=.5*risk and mae<=.75*risk and giveback<=risk,
                    favorable=net>0 and mae<=1.5*risk and giveback<=2*risk))
                t+=age
                side=-side
                if not tp:
                    break
            assert n==r.n_chain and np.isclose(total,r.chain)
            opp=events[(events.episode_id==r.episode_id)&(events.side==-entry_side)&(events.decision_minute>r.gate)]
            assert (opp.iloc[0].event_id if len(opp) else -1)==r.wait_id
            assert np.isclose(hard.at[r.wait_id,"net"] if len(opp) else 0.,r.wait)
    pd.DataFrame(traces).to_csv(OUT/"switch_fills.csv",index=False)
    print("verified gates",len(set(v["event_id"] for v in traces)),"switch fills",len(traces))

if __name__=="__main__":
    run()
