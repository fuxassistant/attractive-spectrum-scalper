"""After settling the original winner, spend a bounded part of it on a confirmed breakout."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from numba import njit
from .paths import OUT,BASE,LAT,NS,tape,index_at
from .scores import choose,account,summarize

DEST=OUT/'reopen'


@njit(nogil=True)
def candidate(data,live,deadline,next_parent,side,old_center,target,reference,old_floor,brick,retest):
    raw,t,b,a,seg=data;k=index_at(raw,t,seg,live)
    if k<0 or not np.isfinite(target) or reference<=0:return -1,-1,0
    horizon=min(deadline,next_parent);seen=False;peak=-np.inf;pullback=False
    for j in range(k,np.searchsorted(t,horizon)):
        now=max(live,t[j]);mark=side*(b[j] if side>0 else a[j])/10.
        if seg[j]!=seg[k]:return -1,now,-1
        if mark<=old_floor+1e-8:return -1,now,2
        if mark>=side*target-1e-8:return -1,now,3
        if not seen and mark>=side*old_center+.5+brick-1e-8:
            seen=True;peak=mark
            if not retest and now+LAT<deadline:return now,now,1
        elif seen:
            if not pullback:
                peak=max(peak,mark)
                if mark<=peak-brick+1e-8:pullback=True
            elif mark>=peak+1e-8 and now+LAT<deadline:return now,now,1
    return -1,horizon,0


@njit(nogil=True)
def execute(data,stamp,deadline,next_parent,side,target,realized,gap):
    raw,t,b,a,seg=data;k=index_at(raw,t,seg,stamp);fill=stamp+LAT;i=index_at(raw,t,seg,fill)
    if min(k,i)<0 or seg[k]!=seg[i]:return np.nan,-1,-1,np.nan
    paid=side*(a[i] if side>0 else b[i])/10.;floor=paid-realized
    # A pending child order cannot be retroactively suppressed by a fresh parent signal.
    # Both orders published by the parent timestamp pay their respective native sides.
    trigger=min(deadline,max(fill,next_parent));why=4 if next_parent<deadline else 0
    for j in range(i,np.searchsorted(t,trigger)):
        if seg[j]!=seg[i]:return np.nan,-1,-1,np.nan
        mark=side*(b[j] if side>0 else a[j])/10.;when=max(t[j],fill)
        if mark<=floor+1e-8:trigger=when;why=2;break
        if mark>=side*target-1e-8:trigger=when;why=1;break
        floor=max(floor,mark-gap)
    end=trigger+LAT;out=index_at(raw,t,seg,end)
    if out<i or seg[out]!=seg[i]:return np.nan,-1,-1,np.nan
    take=side*(b[out] if side>0 else a[out])/10.
    return .5*(take-paid),end,why,paid*side


def build_day(day,g):
    tape_data=tape(day);rows=[]
    for r in g.itertuples():
        old_floor=r.side*r.entry_px+max(.5*r.gain,r.gain-r.gap)
        for typ,brick in [('fixed',.5),('adaptive',max(.5,2*r.spread,.5*r.gap))]:
            for method,twice in [('pass',False),('retest',True)]:
                signal,release,status=candidate(tape_data,r.close_end,r.deadline,r.next_parent,r.side,r.center,r.target,r.close,old_floor,brick,twice)
                pnl,end,reason,entry=(0.,release,-2,np.nan)
                if signal>=0:pnl,end,reason,entry=execute(tape_data,signal,r.deadline,r.next_parent,r.side,r.target,r.close,r.gap)
                rows.append(dict(day=day,split=r.split,quantile=r.quantile,id=r.id,side=r.side,signal=signal,
                    parent_signal=r.signal,contact=r.contact,settled=r.close_end,next_parent=r.next_parent,
                    family=typ,decision=method,brick=brick,source_profit=r.close,observed_gain=r.gain,
                    entry=entry,target=r.target,child_pnl=pnl,child_end=end,status=status,exit_reason=reason,
                    inflight_collision=signal>=0 and signal<r.next_parent<=signal+LAT))
    return rows


def run():
    DEST.mkdir(exist_ok=True)
    hist=pd.read_parquet(OUT/'paths.parquet');sept=pd.read_parquet(OUT/'forward/paths.parquet')
    f=pd.concat([hist,sept],ignore_index=True).query('cap==4')
    cutoff=pd.read_parquet(BASE/'predictions.parquet').query("split=='train' and model=='geometry'").prob
    calendar=pd.read_csv(BASE.parent/'session_poi_profile/sessions.csv')[['day','split']]
    dates=pd.DataFrame(json.loads((OUT.parent/'sixhour_forward/inputs/contract_census.json').read_text()))
    calendar=pd.concat([calendar,dates[['date']].rename(columns={'date':'day'}).assign(split='sept')])
    all_ledgers=[];features=[]
    for q in (.25,.75):
        z=f[f.prob>=cutoff.quantile(q)].copy();led=account(choose(z,np.full(len(z),'close'))).copy();led['quantile']=q
        # Shift as integers to preserve nanosecond causality in simultaneous-order checks.
        led['next_parent']=led.signal.astype('Int64').groupby(led.day).shift(-1).fillna(np.iinfo(np.int64).max).astype(np.int64)
        all_ledgers.append(led);features.append(led[led.contact.ge(0)&led.gain.gt(0)&led.close.gt(0)&led.distance.notna()])
    public=pd.concat(features);out=[]
    with ThreadPoolExecutor(2) as pool:
        for n,block in enumerate(pool.map(lambda kv:build_day(*kv),public.groupby('day')),1):
            out.extend(block)
            if n%50==0:print(n,flush=True)
    candidates=pd.DataFrame(out);candidates.to_parquet(DEST/'children.parquet',index=False)
    ledgers=pd.concat(all_ledgers,ignore_index=True);scores=[];weeks=[]
    for (q,split),g in ledgers.groupby(['quantile','split']):
        observed=calendar.loc[calendar.split==split,'day'];s0,_,w0=summarize(g,observed)
        for (kind,rule),p in candidates[(candidates['quantile']==q)&(candidates.split==split)].groupby(['family','decision']):
            z=g.merge(p[['id','child_pnl','signal','exit_reason','inflight_collision']].rename(columns={'signal':'child_signal'}),on='id',how='left',validate='one_to_one')
            actually=z.child_signal.ge(0);extra=z.child_pnl.where(actually,0.);z['pnl']=z.close+extra
            # The original book has priority on its own native order clock. Keep its fills and count the marginal child separately.
            z['end']=z.close_end
            stat,ledger,w=summarize(z,observed);assert len(ledger)==len(g) or z.pnl.isna().sum()>g.pnl.isna().sum()
            pair=pd.concat([w.cash,w0.cash],axis=1,keys=['new','old']).dropna();pair=pair[w.days.reindex(pair.index)>=3]
            scores.append(dict(quantile=q,split=split,family=kind,decision=rule,parents=len(g),contacts=len(p),
                children=int(actually.sum()),child_known=int(extra[actually].count()),child_sum=extra[actually].sum(min_count=1),
                child_mean=extra[actually].mean(),child_wins=int(extra[actually].gt(1e-8).sum()),
                half_escrow_exceeded=int((extra[actually]<-.5*z.loc[actually,'close']-1e-8).sum()),
                parent_signal_collisions=int(z.exit_reason.eq(4).sum()),inflight=int(z.loc[actually,'inflight_collision'].sum()),
                base_median=s0['weekly_median'],new_median=stat['weekly_median'],median_diff=(pair.new-pair.old).median(),
                full_new=stat['total'],unknown_days=stat['days']-stat['known_days'],known_weeks=stat['known_weeks']))
            weeks.append(w.reset_index().assign(split=split,quantile=q,family=kind,decision=rule))
    pd.DataFrame(scores).to_csv(DEST/'scores.csv',index=False);pd.concat(weeks).to_csv(DEST/'weeks.csv',index=False)


if __name__=='__main__':run()
