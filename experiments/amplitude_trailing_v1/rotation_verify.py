"""Independent native contact/settlement reconstruction and audit of actual account traces."""
from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_EVEN
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from .quote_null_verify import reconstruct
from .verify import Checks, NS, ROOT, _sources, _sha


def schedule(date,settings):
    def sec(x):
        h,m=map(int,x.split(':'));return 3600*h+60*m
    now=sec(settings['grid_start']);end=sec(settings['session_deadline']);group=0;out=[]
    combos=[(m,b) for m in settings['game_minutes'] for b in settings['fill_budgets']]
    while True:
        sha=hashlib.sha256(f'rotation-schedule:{date}:{group}'.encode()).digest()
        gen=np.random.default_rng(int.from_bytes(sha[:8],'little'))
        for k in gen.permutation(len(combos)):
            length,budget=combos[k];finish=now+length*60
            if finish>end:return out
            out.append((now,finish,budget));now=finish+settings['slot_cooldown_s']
        group+=1


@njit(cache=True)
def one_side(t,signed_position,origin,end):
    left=np.searchsorted(t,origin,side='right')-1
    arm=signed_position[left]>=.4
    pending=-1
    times=np.empty(len(t),dtype=np.int64);touches=np.empty(len(t),dtype=np.int64);count=0
    for i in range(left+1,len(t)):
        ts=t[i]
        if ts>=end:break
        distance=signed_position[i]
        if pending!=-1:
            if ts-pending>120*NS or distance<-.25:
                pending=-1;arm=False
            elif distance+1e-10>=.27:
                times[count],touches[count]=ts,pending;count+=1
                pending=-1;arm=False
        elif arm and distance<=.15+1e-10:
            arm=False
            if distance>=-.25:pending=ts
        if distance+1e-10>=.4:arm=True
    return times[:count],touches[:count]


def order(t,bid,ask,signal,end,side,lo,width,fraction,lat,fee,exact=False):
    snap=lambda v:round(float(np.rint(v/.1))*.1,8)
    edge=lo if side==1 else lo+width
    tp=snap(edge+side*fraction*width); sl=snap(edge-side*.1*width)
    guard=snap(edge)-side*.1;sl=min(sl,guard) if side==1 else max(sl,guard)
    if exact:
        dlow=Decimal(round(lo*20))/20;dw=Decimal(round(width*20))/20
        edge=dlow if side==1 else dlow+dw; tick=Decimal('.1')
        target=(edge+side*Decimal(str(fraction))*dw).quantize(tick,rounding=ROUND_HALF_EVEN)
        limit=(edge-side*Decimal('.1')*dw).quantize(tick,rounding=ROUND_HALF_EVEN)
        guard=edge.quantize(tick,rounding=ROUND_HALF_EVEN)-side*tick
        tp=float(target);sl=float(min(limit,guard) if side==1 else max(limit,guard))
    ret=dict(target=tp,stop=sl,status=2,entry_ns=-1,exit_ns=-1)
    fill=signal+lat
    if fill>=end:return dict(**{**ret,'status':3},reason=2,net=0.)
    if fill>t[-1]:return ret
    i=t.searchsorted(fill,side='right')-1;opened=(ask if side==1 else bid)[i];end=min(end,fill+540*NS)
    ret.update(entry_ns=fill,entry_px=opened)
    mark=(bid if side==1 else ask)
    n=t.searchsorted(end,side='left'); path=mark[i:max(i+1,n)]
    hit=np.flatnonzero((side*(path-tp)>=0)|(side*(path-sl)<=0))
    reason=7;out=end
    if len(hit):
        trigger=i+hit[0];at=max(fill,t[trigger]);arrival=at+lat
        if arrival<end:
            out=arrival;reason=3 if side*(mark[trigger]-tp)>=0 else 4
    if out>t[-1]:return ret
    j=t.searchsorted(out,side='right')-1;move=side*(mark[i:j+1]-opened);peaks=np.maximum.accumulate(np.maximum(0,move))
    ret.update(status=1,reason=reason,exit_ns=out,exit_px=mark[j],net=move[-1]-fee,
               mae=max(0.,-move.min()),mfe=max(0.,move.max()),giveback=(peaks-move).max())
    return ret


def ceiling(states,offers,budget):
    contacts=[]
    by=offers.set_index('cid')
    for a in states.loc[(states.cid>=0)&states.admitted].itertuples(index=False):
        o=by.loc[a.cid]
        if o.status==1: contacts.append((a.visit_ns,int(o.exit_ns)+NS,float(o.net)))
    @lru_cache(None)
    def solve(i,release,cap):
        if cap==0:return (0.,0)
        best=0.;count=0
        for j in range(i,len(contacts)):
            start,end,gain=contacts[j]
            if start<release:continue
            nxt,n=solve(j+1,end,cap-1);best=max(best,gain+nxt);count=max(count,int(gain>1e-8)+n)
        return best,count
    return *solve(0,-1,budget),len(contacts)


def trace_audit(head,states,fills,production,checker):
    # Only the system under test is called here. Inputs, clocks, choices and equity checks below
    # are reconstructed from the saved economic records, independently of replay's state machine.
    from . import rotation_play as rp
    model=np.zeros((3,rp.P));ctx=dict(date=head.date,world=head.world,gid=int(head.gid))
    if head.reason!='OK' or not len(states):return 0
    count=0
    for template,cost,pack in [('center','base',0),('far','stress',3)]:
        offers=fills[(fills.template==template)&(fills.cost==cost)].set_index('cid',drop=False)
        fee=.30 if cost=='base' else .50
        hi=rp.hindsight(production.st,production.f[pack],production.g)
        exact=ceiling(states,offers,head.budget)
        checker('oracle_known_ceiling',np.isclose(exact,hi,rtol=0,atol=1e-7),ctx)
        for policy in ['take_all','first_only','first_loss','two_losses','structural','rest_damaged_side','cash','collect_coin']:
            yy,tr,_,_=rp.replay(production.st,production.x,production.f[pack],production.g,rp.POLICIES[policy],0.,False,model,27,fee,False,True)
            y=dict(zip(rp.OUTPUT,yy));table=pd.DataFrame(tr,columns=rp.TRACE)
            last_release=head.origin_ns; fills_seen=0;value=peak=debt=lowmark=0.;streak=0;strict=favorable=0;occupied_ns=0
            for row in table.itertuples(index=False):
                a=states.iloc[int(row.state_i)];clock=int(a.clock_ns)
                checker('own_accessible_state',bool(a.public) or clock==last_release,ctx)
                checker('busy_inaccessible',clock>=last_release,ctx)
                if policy=='cash':continue
                live=a.cid>=0 and bool(a.admitted) and a.visit_ns>=last_release
                checker('new_visit_after_own_release',live==bool(row.fresh),ctx)
                checker('own_bank_before_action',np.isclose([fills_seen,value,streak,debt],
                        [row.before_fills,row.banked_before,row.loss_streak,row.before_drawdown],atol=1e-7,rtol=0),ctx)
                if row.action==1: break
                if row.action!=2:continue
                checker('enter_only_known_public_signal',live and a.public and a.side in [1,-1],ctx)
                f=offers.loc[a.cid]
                if f.status==2:break
                if f.status!=1:continue
                # Independent union of opening cash, earlier account peak and this path's peak-to-later-mark.
                low=value-fee-f.mae;high=value-fee+f.mfe
                debt=max(debt,peak-low,f.giveback);peak=max(peak,high,value+f.net)
                lowmark=min(lowmark,low,value+f.net)
                fills_seen+=1;value+=f.net;streak=streak+1 if f.net<-1e-8 else 0;last_release=int(f.exit_ns)+NS
                occupied_ns+=int(f.exit_ns)-int(f.entry_ns)
                strict+=f.net+1e-8>=.5*head.risk and f.mae<=.75*head.risk+1e-8 and f.giveback<=head.risk+1e-8
                favorable+=f.net>1e-8 and f.mae<=1.5*head.risk+1e-8 and f.giveback<=2*head.risk+1e-8
            checker('economic_account',np.isclose([value,fills_seen,debt,peak,lowmark],
                    [y['banked_net'],y['fills'],y['drawdown'],y['peak'],y['lowest_equity']],rtol=0,atol=1e-7),ctx)
            checker('fill_budget',fills_seen<=head.budget,ctx)
            if 'position_seconds' in y:
                checker('paid_occupancy_and_grades',np.isclose([occupied_ns/NS,fills_seen*fee,strict,favorable],
                       [y['position_seconds'],y['paid_roundtrip_fees'],y['strict_trade_count'],y['favorable_trade_count']],atol=1e-7),ctx)
            checker('terminal_cap',y['terminal_clock_s']<=head.minutes*60+1e-8,ctx)
            checker('realizable_below_oracle',value<=exact[0]+1e-8,ctx)
            count+=1
    return count


def verify(study,out,dates):
    from .rotation_play import read_dates
    if not dates or max(dates)>='2026-03-01':raise ValueError('Development dates only')
    cfg=json.loads((study/'protocol.json').read_text())['config']
    exact='lattice' in cfg
    sources=_sources({'start_date':'2025-10-01','end_exclusive':'2026-03-01'})
    c=Checks(); sample_games=[]; paths=0;account_traces=0
    for date in dates:
        day=study/'days'/date;receipt=json.loads((day/'receipt.json').read_text());src=sources[date]
        for name,h in receipt['files'].items():c('source_checkpoint',_sha(day/name)==h)
        games=pd.read_parquet(day/'games.parquet');states=pd.read_parquet(day/'states.parquet');f=pd.read_parquet(day/'fills.parquet')
        dirs=['real','b060_s029'];origin_date=pd.Timestamp(date,tz='UTC').value
        raw=pd.read_parquet(ROOT/src['market']/'quotes.parquet',columns=['available_ns','bid_nano','ask_nano','valid','epoch'])
        af=pd.read_parquet(ROOT/src['features']/'features.parquet',columns=['available_ns','epoch','entry_allowed']).sort_values('available_ns',kind='stable')
        af_t=af.available_ns.to_numpy();af_e=af.epoch.to_numpy();af_ok=af.entry_allowed.to_numpy();epoch=raw.epoch.to_numpy()
        for world in dirs:
            t,b,a,starts,ends,digest=reconstruct(raw,date,world)
            if world!='real':c('independent_quote_projection',digest==receipt['path_hash'][world])
            g=games[games.world.eq(world)].sort_values('gid');world_states=states[states.world.eq(world)];world_f=f[f.world.eq(world)]
            opts=read_dates(study,[date],world); sched=np.asarray(schedule(date,cfg))
            c('exogenous_schedule',np.array_equal(np.column_stack([(g.origin_ns-origin_date)//NS,(g.end_ns-origin_date)//NS,g.budget]),sched))
            selected=pd.concat([g[g.reason=='OK'].groupby('minutes').head(1),g[g.reason=='OK'].groupby('minutes').tail(1),g[g.reason!='OK'].head(1)]).drop_duplicates('gid')
            for h in selected.itertuples(index=False):
                ctx=dict(date=date,world=world,gid=int(h.gid));origin=int(h.origin_ns);end=int(h.end_ns)
                ix=t.searchsorted(origin,side='right')-1;si=starts.searchsorted(ix,'right')-1
                has=ix>=0 and si>=0 and ends[si]>ix and origin-t[ix]<=5*NS
                admitted=False
                if has:
                    ai=af_t.searchsorted(origin,'right')-1
                    admitted=ai>=0 and origin-af_t[ai]<=2*NS and epoch[ix]==af_e[ai] and bool(af_ok[ai])
                past=origin+np.arange(-720,1)*NS;inx=t.searchsorted(past,'right')-1
                supported=has and np.all(inx>=starts[si]) and np.all((past-t[inx])<=5*NS)
                reason='OK'
                if origin<int(src['entry']['selection']['selection_available_ns']):reason='CONTRACT_NOT_SELECTED'
                elif not (admitted and has):reason='NOT_ADMITTED'
                elif not supported:reason='UNSUPPORTED_PAST'
                else:
                    # Recorded convention performs the two native quote conversions separately before adding them.
                    history=(b[inx]+a[inx])/20 if exact else (b[inx]/10+a[inx]/10)*.5
                    low=float(history[:360].min());high=float(history[:360].max());w=round(20*(high-low))/20 if exact else high-low
                    if w+1e-9<.5:reason='NARROW'
                c('observed_game_admission',reason==h.reason,ctx)
                if reason!='OK':continue
                c('formation_edges',np.isclose([low,high,w],[h.lower,h.upper,h.width],atol=1e-9,rtol=0),ctx)
                # Native publications as-of the last event at each timestamp. Calculate midpoint via prices
                # in original quote units to preserve the value at exact comparison boundaries.
                stop=ends[si];k=starts[si];finish=min(stop,t.searchsorted(end+6*NS,'right'))
                li=max(k,t.searchsorted(origin-721*NS,'left')-1);tt=t[li:finish]
                last=np.r_[tt[1:]!=tt[:-1],True];tt=tt[last];bb=(b[li:finish][last])/10;aa=(a[li:finish][last])/10
                support=min(end,int(tt[-1]));c('tape_support_end',support==h.support_end_ns,ctx)
                z=((bb+aa)/2-low)/w
                if exact:z=(np.rint(10*bb)+np.rint(10*aa)-round(20*low))/round(20*w)
                signals=[]
                for side,v in [(1,z),(-1,1-z)]:
                    times,touches=one_side(tt,np.round(v,12) if exact else v,origin,end)
                    signals.extend(zip(times,touches,np.full(len(times),side)))
                signals.sort();sig=np.asarray(signals,dtype=np.int64).reshape(-1,3)
                events=world_states[world_states.gid.eq(h.gid)].sort_values('clock_ns').reset_index(drop=True)
                taken=events[events.cid>=0]
                c('confirmed_native_visits',np.array_equal(sig,taken[['clock_ns','visit_ns','side']].to_numpy()),ctx)
                public=np.union1d(np.arange(origin,min(support+1,end),60*NS,dtype=np.int64),sig[:,0]);private=[]
                fills=world_f[world_f.gid.eq(h.gid)].copy()
                for candidate in fills.itertuples(index=False):
                    ix_sig=int(candidate.cid)
                    if ix_sig>=len(sig):continue
                    ts,touch,side=map(int,sig[ix_sig]);lag,fee=(100_000_000,.30) if candidate.cost=='base' else (250_000_000,.50)
                    expected=order(tt,bb,aa,ts,end,side,low,w,.5 if candidate.template=='center' else .85,lag,fee,exact)
                    for key,v in expected.items():
                        got=getattr(candidate,key)
                        if isinstance(v,(int,np.integer)):
                            c('exact_trade_'+key,got==v,{**ctx,'cid':ix_sig,'actual':str(got),'expected':str(v)})
                        else:c('trade_'+key,np.isclose(got,v,rtol=0,atol=1e-8),ctx)
                    if expected['status']==1:
                        release=expected['exit_ns']+NS
                        if release<end and release<=support:private.append(release)
                    paths+=1
                c('all_public_heartbeats_signals',np.array_equal(public,events.loc[events.public,'clock_ns']),ctx)
                c('only_public_or_any_release',np.array_equal(np.union1d(public,np.asarray(private,dtype=np.int64)),events.clock_ns),ctx)
                sr=events.iloc[::max(1,len(events)//12)]
                for ev in sr.itertuples(index=False):
                    clock=int(ev.clock_ns);j=tt.searchsorted(clock,'right')-1;zi=(.5*(bb[j]+aa[j])-low)/w
                    prev_sec=(clock//NS-np.arange(120,0,-1))*NS;ids=tt.searchsorted(prev_sec,'right')-1
                    observed=(.5*(bb[ids]+aa[ids])-low)/w;seen=sig[:,0].searchsorted(clock,'right')
                    if exact:
                        zi=np.round(z[j],12);observed=np.round(z[ids],12)
                    lo,hi=observed.min(),observed.max();travel=np.abs(np.diff(observed)).sum();dt=zi-observed[0]
                    facts=[zi,(aa[j]-bb[j])/w,lo,hi-1,hi-lo,np.mean(observed<-.10),np.mean(observed>1.10),dt,
                          abs(dt)/max(1e-8,travel+abs(zi-observed[-1])),travel,seen,np.count_nonzero(np.diff(sig[:seen,2]))]
                    got=[getattr(ev,n) for n in ['pos','spread','lower_shift','upper_shift','width_ratio','lower_out','upper_out',
                          'drift','efficiency','recent_travel','seen_contacts','seen_alternations']]
                    c('observable_state',np.isclose(facts,got,rtol=0,atol=1e-8),ctx)
                    ai=af_t.searchsorted(clock,'right')-1;qi=t.searchsorted(clock,'right')-1
                    c('admission_asof',ev.admitted==(ai>=0 and clock-af_t[ai]<=2*NS and epoch[qi]==af_e[ai] and bool(af_ok[ai])),ctx)
                account_traces+=trace_audit(h,events,fills,opts[h.gid],c);sample_games.append(ctx)
    report={**c.record(),'native_fill_scenarios':paths,'accounts':account_traces,'games_with_native_paths':sample_games}
    out.mkdir(parents=True,exist_ok=False);(out/'rotation_independent.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--dates',nargs='+',default=['2025-10-01','2025-12-03']);a=p.parse_args();r=verify(a.study,a.out,a.dates)
    print(json.dumps({k:v for k,v in r.items() if k!='games_with_native_paths'},indent=2));raise SystemExit(r['status']!='PASS')
