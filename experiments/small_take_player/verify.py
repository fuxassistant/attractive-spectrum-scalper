"""Independent array-based bracket replay, clock and strictly truncated observation audits."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .accounts import period
from .build import SPECS
from .context import Context
from .engine import CUT, LOCK, STOP, TAKE, TIMER, UNKNOWN
from .inputs import MS100, NS, OUT, STEP, book, is_sep
from .learn import KEY, memory, read_frames


class Reference:
    def __init__(self,raw,depth,signal,side,age=1,gap=5):
        self.signal=signal
        self.entry=signal+MS100
        self.side=side
        self.age=age*NS
        times=raw.available_ns.to_numpy()
        i=times.searchsorted(signal,"right")-1
        end=times.searchsorted(signal+303*NS,"right")+1
        q=raw.iloc[max(i,0):end]
        self.t=q.available_ns.to_numpy()
        self.b=q.bid_nano.to_numpy()
        self.a=q.ask_nano.to_numpy()
        valid=q.valid.to_numpy() & (self.b>0) & (self.a>self.b) & (q.bid_size.to_numpy()>0)&(q.ask_size.to_numpy()>0)
        boundary=~valid | (q.epoch.to_numpy()!=q.epoch.iat[0]) | np.r_[False,np.diff(self.t)>gap*NS]
        cuts=np.flatnonzero(boundary)
        self.n=int(cuts[0]) if len(cuts) else len(q)
        self.source_end=int(times[-1])
        self.b2=self.a2=None
        self.depth=depth
        self.why=""
        self.ok=i>=0 and self.n>0 and signal-self.t[0]<=NS
        self.e=self.asof(self.entry) if self.ok else -1
        self.paid=(self.a[self.e] if side>0 else self.b[self.e]) if self.e>=0 else 0

    def asof(self,when):
        k=np.searchsorted(self.t,when,"right")-1
        if k<0 or when>self.source_end or k>=self.n:
            self.why="support_break"
            return -1
        if when-self.t[k]>self.age:
            self.why="quote_age"
            return -1
        return int(k)

    def bracket(self,start,expiry,sign,size,base,bank,risk,tp,mode):
        i=self.asof(start)
        if i<0:
            return (UNKNOWN,-1,-1,None,-1)
        stop=min(self.n,self.t.searchsorted(expiry,"right"))
        tm=self.t[i:stop].copy()
        tm[0]=start
        if size==2 and self.b2 is None:
            dep=self.depth.reindex(self.t[:self.n])
            self.b2=dep.bid2.fillna(0).to_numpy(dtype="int64")*STEP
            self.a2=dep.ask2.fillna(0).to_numpy(dtype="int64")*STEP
        liq=(self.b if sign==1 else self.a) if size==1 else (self.b2 if sign==1 else self.a2)
        if (liq[i:stop]<=0).any():
            raise ValueError("Missing requested depth")
        cash=bank+sign*(size*liq[i:stop]-base)
        peak=np.maximum.accumulate(cash)
        floor=np.full(len(tm),-risk*STEP,dtype="int64")
        armed=(peak>=NS) if mode else np.zeros(len(tm),bool)
        if mode==1:
            floor[armed]=4*STEP
        elif mode==2:
            floor[armed]=np.maximum(6*STEP,peak[armed]-30*STEP)
        hits=np.flatnonzero((cash>=tp*STEP)|(cash<=floor))
        if len(hits):
            j=hits[0]
            why=TAKE if cash[j]>=tp*STEP else LOCK if armed[j] else STOP
            clock=tm[j]
            arm_ix=np.flatnonzero(armed[:j+(why!=TAKE)])
        else:
            if stop<len(self.t) and self.t[stop]<=expiry:
                self.why="support_break"
                return (UNKNOWN,-1,-1,None,-1)
            why=TIMER
            clock=expiry
            arm_ix=np.flatnonzero(armed)
        arm=int(tm[arm_ix[0]]) if len(arm_ix) else -1
        due=clock+MS100
        k=self.asof(due)
        if k<0:
            return (UNKNOWN,int(clock),-1,None,arm)
        return (why,int(clock),int(due),float((bank+sign*(size*liq[k]-base))/NS),arm)

    def run(self,name):
        if self.e<0:
            self.why=self.why or "entry_unavailable"
            return (UNKNOWN,-1,-1,None,-1)
        seconds,risk,tp,mode=SPECS.get(name,SPECS["small"])
        expiry=self.entry+seconds*NS
        primary=self.bracket(self.entry,expiry,self.side,1,self.paid,0,risk,tp,mode)
        if name in SPECS:
            return primary
        end=min(self.n,self.t.searchsorted(expiry,"left"))
        liq=self.b if self.side==1 else self.a
        values=self.side*(liq[self.e:end]-self.paid)
        hits=np.flatnonzero(np.abs(values)>=NS)
        if not len(hits) or values[hits[0]]>=0 or values[hits[0]]<=-4*NS:
            return primary
        decision=max(self.entry,self.t[self.e+hits[0]])
        due=decision+MS100
        if due>=expiry or 0<=primary[1]<=due:
            return primary
        h=self.asof(due)
        if h<0:
            return (UNKNOWN,int(decision),-1,None,-1)
        bank=self.side*(liq[h]-self.paid)
        if name=="close" or (name=="flip" and due+MS100>=expiry):
            return (CUT,int(decision),int(due),bank/NS,-1)
        if name=="add":
            cost=self.paid+(self.a[h] if self.side==1 else self.b[h])
            return self.bracket(due,expiry,self.side,2,cost,0,80,20,0)
        assert name=="flip"
        h=self.asof(due+MS100)
        if h<0:
            return (UNKNOWN,int(decision),-1,None,-1)
        return self.bracket(due+MS100,expiry,-self.side,1,liq[h],bank,80,20,0)


def main():
    x=read_frames("entries")
    s=read_frames("states")
    y=read_frames("paths")
    memory(x,y)
    full=x.merge(y,on=KEY,validate="one_to_one")
    checks=prefix=mem=0
    diagnostics=[]
    repairs={5:[],15:[]}
    names=list(SPECS)
    dates=("2026-05-12","2026-06-16","2026-08-11","2026-09-11","2026-09-22","2026-09-25")
    for day,g in full.groupby("day"):
        need_repair=(period(day)!="development" and
                     g.loc[g.relative.eq(1),[n+"_cash" for n in names]].isna().any().any())
        if day not in dates and not need_repair:
            continue
        q=book(day)
        if day in dates:
            depth=pd.read_parquet(OUT/"depth"/(day+".parquet")).set_index("t") if is_sep(day) else None
            sample=g[g.signal_ok].iloc[np.linspace(0,len(g[g.signal_ok])-1,11).astype(int)]
            for r in sample.itertuples():
                ref=Reference(q,depth,r.signal_ns,r.side)
                for name in [*names,"close","flip"]+(["add"] if depth is not None else []):
                    u=ref.run(name)
                    assert u[0]==getattr(r,name+"_reason") and u[2]==getattr(r,name+"_end"),(r.id,name,u)
                    if u[0]:
                        assert abs(u[3]-getattr(r,name+"_cash"))<1e-8
                        assert u[1]==getattr(r,name+"_trigger") and u[4]==getattr(r,name+"_arm")
                    checks+=1
            # Independent search of matured hypothetical experience without a cumulative index.
            for r in sample.itertuples():
                regime=np.trunc(np.clip(r.trend60,-1,1)) if np.isfinite(r.trend60) else 0
                z=full[(full.symbol==r.symbol)&(full.scale==r.scale)&(full.relative==r.relative)&
                       (np.trunc(full.trend60.fillna(0).clip(-1,1))==regime)&
                       full.small_cash.notna() & full.small_end.between(r.signal_ns-48*3600*NS,r.signal_ns-1)]
                z=z.sort_values(["small_end","id"]).tail(64)
                assert len(z)==r.past_n
                if len(z)>=5:
                    np.testing.assert_allclose([r.past_cash,r.past_hit],[z.small_cash.mean(),(z.small_reason==1).mean()])
                mem+=1
            sample_s=s[(s.day==day)].iloc[len(s[s.day==day])//2]
            for r in [sample.iloc[4],sample_s]:
                clk=int(r.clock)
                pre=Context(day,r.symbol,q[q.available_ns<=clk].copy(),cutoff=clk)
                v=pre.snapshot(clk,int(r.side))
                np.testing.assert_allclose([v[k] for k in v],[r[k] for k in v],equal_nan=True)
                prefix+=1
                del pre
        if need_repair:
            for r in g[g.relative.eq(1)&g.signal_ok].itertuples():
                todo=[n for n in names if not np.isfinite(getattr(r,n+"_cash"))]
                if not todo:
                    continue
                strict=Reference(q,None,r.signal_ns,r.side)
                relaxed=Reference(q,None,r.signal_ns,r.side,age=5,gap=5)
                wider=Reference(q,None,r.signal_ns,r.side,age=15,gap=15)
                for name in todo:
                    before=strict.run(name)
                    assert before[0]==UNKNOWN,(r.id,name,before)
                    result=relaxed.run(name)
                    extra=wider.run(name)
                    diagnostics.append(dict(day=day,id=r.id,plan=name,cause=strict.why,
                                            relaxed_cash=result[3],relaxed_end=result[2],cash_15=extra[3]))
                    for limit,u in [(5,result),(15,extra)]:
                        if u[0]:
                            repairs[limit].append((r.id,name,u[3],u[2]))
    pd.DataFrame(diagnostics).to_csv(OUT/"unknown_audit.csv",index=False)
    sens=[]
    for limit in repairs:
        corrected=full[(full.relative==1)&full.signal_ok].set_index("id").copy()
        for i,arm,cash,end in repairs[limit]:
            corrected.at[i,arm+"_cash"]=cash
            corrected.at[i,arm+"_end"]=end
        sens.extend(sensitivity(corrected,limit,names))
    pd.DataFrame(sens).to_csv(OUT/"freshness_sensitivity.csv",index=False)
    (OUT/"verification.json").write_text(json.dumps(dict(arm_checks=checks,
               physical_prefixes=prefix,matured_memory_checks=mem,late_offer_unknowns=len(diagnostics),
               observable_at_five_seconds=len(repairs[5]),observable_at_fifteen_seconds=len(repairs[15])),indent=2))
    example()


def sensitivity(corrected,limit,names):
    sens=[]
    for day,g in corrected.groupby("day"):
        if period(day)=="development":
            continue
        for plan in names:
            balance=n=missing=0
            free=-1
            for r in g.sort_values(["signal_ns","priority"]).itertuples():
                if r.signal_ns<free:
                    continue
                n+=1
                free=getattr(r,plan+"_end")
                if free<0:
                    free=r.entry_ns+SPECS[plan][0]*NS+MS100
                    missing+=1
                else:
                    balance+=getattr(r,plan+"_cash")
            sens.append(dict(day=day,period=period(day),limit_s=limit,plan=plan,n=n,unknown=missing,known_net=balance))
    return sens


def example():
    day="2026-09-25"
    signal=pd.Timestamp("2026-09-25 12:46:08Z").value
    ref=Reference(book(day),None,signal,1)
    rows=[]
    for name in SPECS:
        reason,trigger,exit_ns,cash,arm=ref.run(name)
        trig_i=ref.asof(trigger)
        end_i=ref.asof(exit_ns)
        rows.append(dict(plan=name,entry=ref.paid/NS,bid_at_signal=ref.b[0]/NS,
                         ask_at_signal=ref.a[0]/NS,bid_at_entry=ref.b[ref.e]/NS,ask_at_entry=ref.a[ref.e]/NS,
                         trigger=trigger,end=exit_ns,trigger_bid=ref.b[trig_i]/NS,exit_bid=ref.b[end_i]/NS,
                         reason=reason,cash=cash,arm=arm))
    cases=pd.DataFrame(rows).set_index("plan")
    assert cases.at["tight60","cash"]==-1 and cases.at["tight60","end"]==1790340377372249972
    cases.to_csv(OUT/"example.csv")
    fig,axes=plt.subplots(2,1,figsize=(10,6),layout="constrained")
    for ax,seconds in zip(axes,[60,300]):
        sl=(ref.t>=ref.entry)&(ref.t<=ref.entry+seconds*NS)
        ax.plot((ref.t[sl]-ref.entry)/NS,(ref.b[sl]-ref.paid)/NS,lw=.8,color="#324e69")
        ax.axhline(0,color="gray",linewidth=.7)
        for label,color,offset in [("tight60","#ab4034",90),("small","#2d8053",50),
                                   ("trail","#ae740f",17)]:
            r=cases.loc[label]
            x=(r.end-ref.entry)/NS
            if 0<=x<=seconds:
                ax.scatter(x,r.cash,s=34,c=color,zorder=4)
                title={"tight60":"Стоп −1","small":"Тейк +1","trail":"Трейлинг"}[label]
                ax.annotate(f"{title}  {r.cash:+.2f}",(x,r.cash),xytext=(.62,offset/100),
                            textcoords="axes fraction",fontsize=9,color=color,
                            arrowprops=dict(arrowstyle="-",color=color,lw=.8))
        ax.set_ylabel("Исполнимый результат, USD/oz")
        ax.set_xlim(0,seconds)
        ax.set_xlabel("Секунды после покупки")
    fig.suptitle("GCZ6 · 25 сентября, 12:46:08 UTC · покупка по 4339,60\n"
                 "Линия — bid минус цена покупки при удержании одной позиции")
    fig.savefig(OUT/"example.png",dpi=135)
    plt.close(fig)


if __name__=="__main__":
    main()
