"""Calendar restrictions use only the issued signal, not any subsequent observation clock."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import json
HERE=Path(__file__).resolve().parent;ALLOC=HERE.parent;RUN=ALLOC.parent
sys.path.insert(0,str(ALLOC))
from independent_feedback import read_inputs,context_and_global
sys.path.insert(0,str(RUN.parent/'gc_renko100_20261123/calendar'))
import session_hours
NS=10**9


def schedule(signal,session):
    """Only the clock and session date may be read by an entry filter."""
    signal=np.asarray(signal,np.int64)
    regular=np.array([session_hours.session_bounds_ns(day,observed_holidays=False)[1] for day in session],dtype=np.int64)
    source_calendar=np.array([session_hours.session_bounds_ns(day,observed_holidays=True)[1] for day in session],dtype=np.int64)
    midnight=(signal//(86400*NS)+1)*86400*NS
    latest=signal+900_200_000_000
    return pd.DataFrame(dict(regular=latest<regular,midnight=latest<midnight,source_calendar=latest<source_calendar,
                        until_regular_s=(regular-signal)/NS,until_file_s=(midnight-signal)/NS,
                        until_calendar_s=(source_calendar-signal)/NS))


def admit(d,request):
    selected=np.zeros(len(d),bool);free=-1
    for i in np.flatnonzero(request):
        t=d.signal_ns.iat[i]
        if t>=free:
            selected[i]=True;end=d.close_100.iat[i];free=end if end>=0 else t+901*NS
    return selected


def inputs():
    d,k=read_inputs();cx,glob=context_and_global(d,k,100,0.)
    f=schedule(d.signal_ns,d.date)
    d=pd.concat([d,f],axis=1)
    return d,dict(candidate=cx,original=np.ones(len(d),bool),global_activity=glob)


def main():
    d,gates=inputs()
    flags={'original_clock':np.ones(len(d),bool),'regular_only':d.regular.to_numpy(),'utc_only':d.midnight.to_numpy(),
           'regular_and_utc':(d.regular&d.midnight).to_numpy(),'calendar_and_utc':(d.source_calendar&d.midnight).to_numpy()}
    stats=[];removed=[];rebuilt=[]
    masks=d[['origin_id','signal_ns','date','utc_date','symbol','signed_side','entry_100','close_100','support_end_ns',
             'cash_100','px_in_100','until_regular_s','until_file_s','until_calendar_s']].copy()
    for name,gate in gates.items():
        baseline=admit(d,gate)
        for policy,allowed in flags.items():
            requests=gate&allowed;chosen=admit(d,requests)
            cash=d.cash_100.to_numpy()
            known=chosen&np.isfinite(cash);absent=chosen&~np.isfinite(cash);group=cash[known]
            stats.append(dict(gate=name,calendar=policy,requests=int(requests.sum()),accepted=int(chosen.sum()),
                known=int(known.sum()),unknown=int(absent.sum()),net=round(group.sum(),6),
                gross_wins=round(group[group>0].sum(),6),gross_losses=round(group[group<0].sum(),6),
                positive=int((group>0).sum()),negative=int((group<0).sum()),flat=int((group==0).sum())))
            if policy in ['original_clock','calendar_and_utc']:
                masks[name+'_'+policy+'_request']=requests;masks[name+'_'+policy]=chosen
            for tag,mask in [('blocked_all_offers',gate&~allowed),('baseline_admitted_then_blocked',baseline&~allowed),
                             ('released_new_entries',chosen&~baseline),('baseline_no_longer_on_account',baseline&~chosen),
                             ('common',baseline&chosen)]:
                k=mask&np.isfinite(cash);v=cash[k]
                removed.append(dict(gate=name,calendar=policy,status=tag,n=int(mask.sum()),known=int(k.sum()),unknown=int((mask&~k).sum()),
                    wins=int((v>0).sum()),losses=int((v<0).sum()),flat=int((v==0).sum()),cash_wins=round(v[v>0].sum(),6),
                    cash_losses=round(v[v<0].sum(),6),net=round(v.sum(),6)))
            if policy=='calendar_and_utc':
                for i in np.flatnonzero(baseline^chosen):
                    rebuilt.append(dict(gate=name,origin_id=d.origin_id.iat[i],date=d.date.iat[i],
                        signal_ns=d.signal_ns.iat[i],change='gained' if chosen[i] else 'removed',net=cash[i]))
    scores=pd.DataFrame(stats);scores.to_csv(HERE/'accounts.csv',index=False)
    pd.DataFrame(removed).to_csv(HERE/'selection_effects.csv',index=False)
    pd.DataFrame(rebuilt).to_csv(HERE/'changed_admissions.csv',index=False)
    masks.to_parquet(HERE/'admission_receipt.parquet',index=False)
    p=scores.query("gate=='candidate' and calendar=='original_clock'").iloc[0]
    assert (p.requests,p.accepted,p.known,p.unknown,p.net)==(2168,1752,1705,47,293.3)
    print(scores.to_string(index=False))


if __name__=='__main__':main()
