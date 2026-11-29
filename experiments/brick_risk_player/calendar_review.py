"""Secondary calendar audit. Keep the frozen nominal-clock model and expose closed venues."""
import numpy as np
import pandas as pd

from .build import OUT,asof,tape
from .levels import REGULAR,schedule
from .paths import NS,LAT,oracle
from .learn import KEY,read
from experiments.small_take_player.context import main_hours

SGE={"04-06","05-01","05-04","05-05","06-19","09-25"}
SGE_EVE={"04-03","04-30","06-18","09-24"}
LONDON={"04-03","04-06","05-04","05-25","08-31"}
NYSE={"04-03","05-25","06-19","07-03","09-07"}
TOKYO={"04-29","05-04","05-05","05-06","07-20","08-11","09-21","09-22","09-23"}


def open_ref(name,day):
    md=day[5:]
    if name.startswith("SGE"): return md not in SGE and not ("night" in name and md in SGE_EVE)
    if name.startswith("LBMA"): return md not in LONDON
    if name=="Tokyo": return md not in TOKYO
    if name=="NYSE": return md not in NYSE
    return True  # Other clocks remain nominal; no inference about official settlement or FX fixing.


def main():
    clocks=pd.read_parquet(OUT/"clock_observations.parquet")
    clocks["valid_venue_name"]=["+".join(n for n in a.split("+") if open_ref(n,d)) for a,d in zip(clocks.landmark,clocks.day)]
    clocks.to_parquet(OUT/"clock_observations.parquet",index=False)
    late=clocks[~clocks.part.isin(["fit","july"])]
    names={n for n,_,_ in REGULAR}|set(late.landmark)|{"US_jobs","US_CPI","US_JOLTS","FOMC","Fed_press"}
    stats=[]
    for name in sorted(names):
        g=late[late.valid_venue_name.str.split("+",regex=False).apply(lambda x:name in x)&late.valid]
        tab=g.pivot(index="day",columns="offset_s",values=["range5","dwell","wide","visits","end_displacement"])
        vals={}; paired=0
        if not tab.empty and set(tab["range5"].columns)=={-900,0}:
            tab=tab.dropna(subset=[("range5",0),("range5",-900)])
            paired=len(tab)
            vals=dict(range5=tab["range5"][0].median(),prior_range5=tab["range5"][-900].median(),
                      dwell=tab["dwell"][0].median(),prior_dwell=tab["dwell"][-900].median(),
                      visits=tab["visits"][0].median(),wide=tab["wide"][0].median())
        if "+" not in name:stats.append(dict(clock=name,paired=paired,**vals))
    pd.DataFrame(stats).to_csv(OUT/"landmarks_calendar.csv",index=False)
    x=pd.read_parquet(OUT/"decisions.parquet")
    o=read("oracle")
    u=x.merge(o[o.horizon.eq("clock")],on=KEY,validate="one_to_one")
    results=[]
    for day,g in u.groupby("day"):
        approved=[(t,"+".join(n for n in names.split("+") if open_ref(n,day))) for t,names in schedule(day)]
        approved=[(t,n) for t,n in approved if n]
        tt=np.array([t for t,_ in approved]); bell=main_hours(day)[1]
        raw=None
        for r in g.itertuples():
            after=tt.searchsorted(r.entry_ns,"right")
            bound,reference=approved[after] if after<len(approved) else (bell,"session_end")
            h=min(bound,r.entry_ns+5400*NS,bell-LAT)
            invalid_used=any(not open_ref(k,day) for s in [r.ahead_src,r.back_src]
                             if isinstance(s,str) for k in s.split("+"))
            q=dict(day=day,bank=r.bank,id=r.id,relative=r.relative,side=r.side,signal_ns=r.signal_ns,
                   entry_ns=r.entry_ns,next_clock=reference,
                   nominal_clock=r.next_clock,closed_ref_in_x=invalid_used,changed_deadline=False,
                   status=r.status,end_ns=r.end_ns,hit8_ns=r.hit8_ns,stop4_ns=r.stop4_ns,
                   pre8_risk=r.pre8_risk,mfe=r.mfe,mae=r.mae)
            if reference!=r.next_clock:
                nominal=min(r.entry_ns+5400*NS,bell-LAT,r.signal_ns+int(round(r.next_minutes*60*NS)))
                if abs(h-nominal)>1000:
                    q["changed_deadline"]=True
                    if raw is None:raw,t,b,a,seg=tape(day)
                    si=asof(raw,t,seg,r.signal_ns);i=asof(raw,t,seg,r.entry_ns)
                    if min(si,i)>=0 and seg[si]==seg[i]:
                        j=t.searchsorted(h,"right")-1
                        breaks=np.flatnonzero(seg[i:j+1]!=seg[i])
                        if len(breaks): j=i+breaks[0]-1
                        full=not len(breaks) and h<=t[-1]
                        v=oracle(t,b if r.side==1 else a,i,j,a[i] if r.side==1 else b[i],r.side)
                        q.update(status=("complete" if h==bound else "time_cap") if full else "support_gap",
                                 end_ns=h if full else t[j],hit8_ns=v[12],stop4_ns=v[16],
                                 pre8_risk=v[13]/10 if v[12]>0 else np.nan,mfe=v[0]/10,mae=v[1]/10)
            results.append(q)
    pd.DataFrame(results).to_parquet(OUT/"calendar_horizons.parquet",index=False)


if __name__=="__main__":
    main()
