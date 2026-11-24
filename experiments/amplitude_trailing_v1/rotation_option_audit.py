"""Independent replay of frozen rotation choices with two execution targets."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .verify import Checks, NS, _sha


@dataclass
class Bank:
    fills: int = 0
    streak: int = 0
    last_side: int = 0
    last_net: float = 0.
    net: float = 0.
    drawdown: float = 0.
    peak: float = 0.
    low: float = 0.
    long_net: float = 0.
    short_net: float = 0.
    first: float = 0.
    release: int = 0
    held_ns: int = 0
    strict: int = 0
    favorable: int = 0

    def settle(self, o, side, origin, risk, fee):
        valley = self.net - fee - o.mae
        self.drawdown = max(self.drawdown, self.peak - valley, o.giveback)
        self.peak = max(self.peak, self.net - fee + o.mfe, self.net + o.net)
        self.low = min(self.low, valley, self.net + o.net)
        self.net += o.net
        self.long_net += o.net if side == 1 else 0.
        self.short_net += o.net if side == -1 else 0.
        self.last_side, self.last_net = side, o.net
        self.streak = self.streak + 1 if o.net < -1e-8 else 0
        if self.fills == 0:
            self.first = o.net
        self.fills += 1
        self.release = int(o.exit_ns) + NS - origin
        self.held_ns += int(o.exit_ns) - int(o.entry_ns)
        self.strict += o.net >= .5*risk-1e-8 and o.mae <= .75*risk+1e-8 and o.giveback <= risk+1e-8
        self.favorable += o.net > 1e-8 and o.mae <= 1.5*risk+1e-8 and o.giveback <= 2*risk+1e-8


def predict(h, s, a, b, t, weights):
    """Independent feature expansion and frozen histogram-basis readout."""
    start = pd.Timestamp(h.origin_ns, unit='ns', tz='UTC')
    roll = 2*np.pi*((h.origin_ns//NS) % 86400)/86400
    times = []
    for zone, anchors in [('Asia/Shanghai', (540,615,855,1200)),
                          ('Europe/London',(480,630,900,960)),
                          ('America/New_York',(500,510,570,600,809))]:
        local = start.tz_convert(zone)
        minute = 60*local.hour + local.minute + t/NS/60
        nearest = min(((minute-base+720)%1440-720 for base in anchors),key=abs)
        times.append((1 if nearest>=0 else -1) if abs(nearest)<15 else 0)
    bottom,top = max(0.,s.lower_shift),max(0.,-s.upper_shift)
    lo,hi = sorted([bottom,top])
    risk = h.risk
    features = [(h.minutes*60-t/NS)/(h.minutes*60),(h.budget-b.fills)/6,h.minutes/60,np.sin(roll),
                np.cos(roll),np.log1p(h.width)/2,h.initial_cycles/2,h.initial_crosses/4,s.pos,s.spread,
                s.lower_shift,s.upper_shift,s.width_ratio,s.lower_out,s.upper_out,s.drift,s.efficiency,
                s.recent_travel/4,s.seen_contacts/5,s.seen_alternations/3,a,a*s.drift,
                s.lower_out if a==1 else s.upper_out if a==-1 else max(s.lower_out,s.upper_out),
                bottom if a==1 else top if a==-1 else hi,top if a==1 else bottom if a==-1 else lo,
                b.fills/h.budget,b.streak/2,b.last_net/risk,b.net/risk,b.drawdown/risk,b.long_net/risk,
                b.short_net/risk,b.last_side,min(3.,(t-b.release)/NS/180),
                (s.clock_ns-s.visit_ns)/NS/60 if a else 0.,lo,hi-lo,*times]
    cuts = [-1.,-.4,-.1,.015,.18,.42,.72,1.,1.8,3.5]
    columns = np.arange(len(features))*11+np.searchsorted(cuts,features,side='right')
    return weights[:,-1]+weights[:,columns].sum(axis=1)


def own_trace(head, states, offers, ledger, ref, role, spec, model, checks):
    bank = Bank()
    method, threshold, mandatory, restriction = spec
    assert method in ('value','no_retire','first_only')
    origin, fee = int(head.origin_ns), .3 if ref.cost=='base' else .5
    saved = list(ledger.itertuples(index=False));ctx=[head.date,int(head.gid),ref.cost,role]
    n = 0;counts=Counter();known=True;reason=0;terminal=head.end_ns-origin
    for i, s in enumerate(states.itertuples(index=False)):
        t = int(s.clock_ns)-origin
        if t<bank.release or (not s.public and (bank.release==0 or t!=bank.release)):
            continue
        if n == len(saved):
            checks('own_all_reachable_clocks',False,ctx); break
        q = saved[n]
        n += 1
        fresh = s.cid>=0 and bool(s.admitted) and s.visit_ns>=origin+bank.release
        checks('own_clock_candidate', np.array_equal([i,t,s.cid,s.side,fresh],
               [q.state_i,q.clock_off,q.cid,q.side,q.fresh]),ctx)
        checks('own_bank_input',np.isclose([bank.fills,bank.net,bank.streak,head.budget-bank.fills,bank.release,bank.drawdown],
               [q.before_fills,q.banked_before,q.loss_streak,q.remaining_budget,q.last_release,q.before_drawdown],rtol=0,atol=1e-8),ctx)
        ys = predict(head,s,s.side if fresh else 0,bank,t,model) if method!='first_only' else np.zeros(5)
        checks('frozen_scores',np.isclose(ys,[q.q_wait,q.enter_advantage,q.far_advantage,q.q_immediate,q.immediate_far],
               atol=1e-10,rtol=0),ctx)
        if method=='first_only' and bank.fills>0: action=1
        elif mandatory and not bank.fills: action=2 if fresh else 0
        else:
            which = restriction if restriction>=0 else int(ys[2]>ys[1])
            gain = ys[which+1]
            action = 2+which if fresh and gain>threshold and ys[0]+gain>threshold else int(method=='value' and ys[0]<-threshold)
        checks('own_decision',action==q.action,ctx)
        counts[action]+=1; counts['fresh']+=fresh
        if action==0:continue
        if action==1:
            reason=1;terminal=t;break
        o=offers.loc[(s.cid,('center','far')[action-2])]
        if o.status==2:
            known=False;reason=4;terminal=head.support_end_ns-origin;break
        if o.status!=1:continue
        checks('paid_native_clocks',int(o.entry_ns)>=int(s.clock_ns) and int(o.exit_ns)-int(o.entry_ns)<=540*NS and
               int(o.exit_ns)<=int(head.end_ns),ctx)
        bank.settle(o,s.side,origin,head.risk,fee)
        if bank.fills==head.budget:
            reason=2;terminal=int(o.exit_ns)-origin;break
        if bank.release>=head.end_ns-origin:break
    else:
        if head.support_end_ns<head.end_ns:
            known=False;reason=3;terminal=max(0,head.support_end_ns-origin)
    checks('entire_trace',n==len(saved),ctx)
    checks('own_economic_result',np.isclose([known,bank.net,bank.fills,counts[2]+counts[3],n,counts['fresh'],counts[0],
           counts[1],bank.drawdown,bank.peak,bank.low,bank.streak,terminal/NS,reason,bank.first,bank.net-bank.first,
           bank.strict,bank.favorable,bank.held_ns/NS,fee*bank.fills],[ref.known,ref.banked_net,ref.fills,
           ref.entered,ref.decision_count,ref.candidate_count,ref.skip_count,ref.stop_count,ref.drawdown,ref.peak,
           ref.lowest_equity,ref.loss_streak,ref.terminal_clock_s,ref.reason,ref.first_net,ref.post_first_net,
           ref.strict_trade_count,ref.favorable_trade_count,ref.position_seconds,ref.paid_roundtrip_fees],
           rtol=0,atol=1e-8),ctx)
    return counts


def hindsight(states, offers, cap):
    pairs=[]
    for s in states[(states.cid>=0)&states.admitted].itertuples(index=False):
        alternatives = []
        for target in ('center','far'):
            o = offers.loc[(s.cid,target)]
            if o.status==1: alternatives.append((int(o.exit_ns)+NS,o.net))
        if alternatives:pairs.append((int(s.visit_ns),alternatives))
    @lru_cache(None)
    def solve(k,free,budget):
        if budget==0 or k==len(pairs):return 0.,0
        best,n = solve(k+1,free,budget)
        touch,possible = pairs[k]
        if touch>=free:
            for release,net in possible:
                take,c = solve(k+1,release,budget-1)
                best=max(best,net+take);n=max(n,c+int(net>1e-8))
        return best,n
    return solve(0,-1,cap)


def tiny_cases(checks):
    from .rotation_option import options
    st=np.array([[t*NS,1,j,visit*NS,1,1] for j,(t,visit) in enumerate([(2,1),(6,5),(9,8)])],np.int64)
    x=np.zeros((3,12));g=np.array([1,2,20*NS,20*NS,1.,1.,1.,2.,.1,.9,1.])
    f=np.empty((4,3,7))
    for arm in range(4):
        for j,(entry,exit_ns,gain) in enumerate([(2,3,1),(6,8,3),(9,14,-4)]):
            if arm>=2 and j==0:exit_ns,gain=9,2
            f[arm,j]=[1,gain,0.,max(0.,gain),0.,entry*NS,exit_ns*NS]
    teacher=np.zeros((5,441));teacher[4,-1]=1.
    checks('future_paid_path_sensitive',np.isclose(options(st,x,f,g,0,np.zeros(15),True,teacher,.3,0),[3,1,-1,1,2]))
    teacher[3:,-1]=-1
    checks('future_skip_sensitive',np.isclose(options(st,x,f,g,0,np.zeros(15),True,teacher,.3,0),[0,1,2,1,2]))


def run(base, out):
    dr=base/'optional'/'worlds'/'real';c=Checks();tiny_cases(c)
    fr=json.loads((dr/'frozen.json').read_text());ev=json.loads((dr/'evaluated.json').read_text())
    seal=json.loads((base/'optional'/'all_frozen.json').read_text())
    c('freeze_integrity',ev['frozen']==_sha(dr/'frozen.json')==next(r['hash'] for r in seal['models'] if r['world']=='real'))
    c('chronology',max(fr['development_dates'])<min(ev['dates']) and max(ev['dates'])<'2026-05-01')
    for mo,info in fr['teachers'].items():c('teacher_fit_strictly_earlier',info['through']<mo+'-01')
    for name,hsh in {**fr['files'],**ev['files']}.items():c('checkpoint',_sha(dr/name)==hsh)
    accounts=pd.read_parquet(dr/'accounts.parquet');tr=pd.read_parquet(dr/'decisions.parquet');oracle=pd.read_parquet(dr/'joint_ceiling.parquet')
    weights=np.load(dr/'weights.npz')['model'];pick=tr[tr.role.isin(['full_active_probe','mandatory_active_probe']) & (tr.action>=2)]
    sample=pd.concat([pick[pick.role.eq('full_active_probe') & pick.action.eq(3)],
                      pick.groupby(['role','cost','action']).head(2)]).drop_duplicates(['date','gid'])
    keys=sample[['date','gid']].to_records(index=False); total=Counter(); traced=0
    for date,group in pd.DataFrame(keys).groupby('date'):
        dd=base/'days'/date
        tables=[pd.read_parquet(dd/(name+'.parquet'),filters=[('world','=','real')]) for name in ('games','states','fills')]
        for gid in group.gid:
            head=tables[0][tables[0].gid==gid].iloc[0];states=tables[1][tables[1].gid==gid];fills=tables[2][tables[2].gid==gid]
            ta=tr[(tr.date==date)&(tr.gid==gid)];ac=accounts[(accounts.date==date)&(accounts.gid==gid)]
            for cost in ('base','stress'):
                offered=fills[fills.cost==cost].set_index(['cid','template']);mx=oracle[(oracle.date==date)&(oracle.gid==gid)&(oracle.cost==cost)].iloc[0]
                c('joint_hindsight',np.isclose(hindsight(states,offered,head.budget),[mx.peak_hindsight_net,mx.positive_intervals]))
                for role in ('full_active_probe','mandatory','mandatory_active_probe','full_active_probe_no_retire'):
                    spec=list(fr['policies'][role.replace('_no_retire','')])
                    if role.endswith('_no_retire'):spec[0]='no_retire'
                    ledger=ta[(ta.cost==cost)&(ta.role==role)]
                    ref=ac[(ac.cost==cost)&(ac.role==role)].iloc[0]
                    total.update(own_trace(head,states,offered,ledger,ref,role,spec,weights,c));traced+=1
                one=ta[(ta.cost==cost)&ta.role.isin(['mandatory','mandatory_active_probe'])&(ta.action>=2)].groupby('role').first()
                if len(one)==2:c('mandatory_first_same_center',one.cid.nunique()==1 and one.clock_off.nunique()==1 and one.action.eq(2).all())
    r=dict(**c.record(),games=[dict(date=d,gid=int(g)) for d,g in keys],account_traces=traced,
           observed_actions={str(k):int(v) for k,v in total.items()},evaluation_dates=len(ev['dates']))
    out.mkdir(exist_ok=True,parents=True);(out/'optional_rotation_audit.json').write_text(json.dumps(r,indent=2))
    return r


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    result=run(a.study,a.out);print(json.dumps(result,indent=2));raise SystemExit(result['status']!='PASS')
