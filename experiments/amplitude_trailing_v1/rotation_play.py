"""State-dependent rotation account, finite-horizon controls and retrospective ceiling."""
from dataclasses import dataclass
from pathlib import Path

from numba import njit
import numpy as np
import pandas as pd

from .rotation_data import CFG, NS

SCOLS=("pos","spread","lower_shift","upper_shift","width_ratio","lower_out","upper_out",
       "drift","efficiency","recent_travel","seen_contacts","seen_alternations")
FCOLS=("status","net","mae","mfe","giveback","entry_offset","exit_offset")
FEATURES=("time_left","budget_left","game_length","clock_sin","clock_cos","log_width",
          "formation_cycles","formation_crossings","position","relative_spread","lower_shift","upper_shift",
          "width_ratio","lower_break","upper_break","drift","efficiency","travel","seen_contacts",
          "seen_alternations","side","side_drift","side_break","near_side_compression","other_wall_compression",
          "filled_fraction","loss_streak","last_return","own_net","drawdown","long_net","short_net",
          "own_last_side","since_last_exit","signal_wait","both_walls_compressed","one_wall_compressed",
          "shanghai_clock_window","london_clock_window","new_york_clock_window")
NFEAT=len(FEATURES)
TEMPLATES=("center","far")
COSTS=("base","stress")
ACTION_NAMES=("SKIP","STOP_GAME","ENTER")
REASONS=("DEADLINE","STOP_GAME","BUDGET","UNKNOWN_END","UNKNOWN_ORDER","ORIGIN_INELIGIBLE")
OUTPUT=("known","banked_net","fills","entered","decision_count","candidate_count","skip_count",
        "stop_count","drawdown","peak","lowest_equity","loss_streak","live_seconds","reason",
        "first_net","post_first_net","strict_trade_count","favorable_trade_count","terminal_clock_s",
        "position_seconds","paid_roundtrip_fees")
TRACE=("state_i","clock_off","cid","side","fresh","action","before_fills","banked_before","loss_streak",
       "q_wait","enter_advantage","q_immediate","remaining_budget","last_release","before_drawdown")
POLICIES={"take_all":0,"collect_coin":1,"collect_sparse":2,"cash":3,"first_only":4,
          "first_loss":5,"two_losses":6,"structural":7,"rest_damaged_side":8,
          "value":9,"selective":10,"value_no_retire":11,"selective_no_retire":12}
CUTS=np.array([-1.,-.40,-.10,.015,.18,.42,.72,1.,1.8,3.5])
NBIN=len(CUTS)+1
P=NFEAT*NBIN+1


@dataclass
class Game:
    day: str
    world: str
    gid: int
    origin: int
    st: np.ndarray
    x: np.ndarray
    f: np.ndarray
    g: np.ndarray


def read_dates(base, dates, world):
    games=[]
    for date in dates:
        path=Path(base)/"days"/date
        frames=[]
        for table in ("games","states","fills"):
            file=path/(table+".parquet")
            frames.append(pd.read_parquet(file,filters=[("world","=",world)]) if file.exists() else pd.DataFrame())
        meta,states,fills=frames
        sc=dict(tuple(states.groupby("gid",sort=False))) if not states.empty else {}
        fc=dict(tuple(fills.groupby("gid",sort=False))) if not fills.empty else {}
        for row in meta.itertuples(index=False):
            sx=sc.get(row.gid)
            fx=fc.get(row.gid)
            if sx is None:
                st=np.zeros((0,6),np.int64); x=np.zeros((0,len(SCOLS)))
            else:
                st=sx[["clock_ns","public","cid","visit_ns","side","admitted"]].to_numpy(dtype=np.int64)
                st[:,0]-=row.origin_ns
                st[:,3]=np.where(st[:,3]>=0,st[:,3]-row.origin_ns,-1)
                x=sx[list(SCOLS)].to_numpy(dtype=float)
            n=int(st[:,2].max()+1) if len(st) else 0
            f=np.full((4,n,len(FCOLS)),np.nan)
            if fx is not None:
                fx=fx.copy()
                fx["entry_offset"]=np.where(fx.entry_ns>=0,fx.entry_ns-row.origin_ns,-1)
                fx["exit_offset"]=np.where(fx.exit_ns>=0,fx.exit_ns-row.origin_ns,-1)
                for ti,template in enumerate(TEMPLATES):
                    for ci,cost in enumerate(COSTS):
                        fy=fx[(fx.template==template)&(fx.cost==cost)].sort_values("cid")
                        if len(fy)!=n or not np.array_equal(fy.cid,np.arange(n)):
                            raise ValueError("Unpaired candidate panel")
                        f[ti*2+ci]=fy[list(FCOLS)].to_numpy(float)
            phase=(row.origin_ns//NS)%86400/86400*2*np.pi
            risk=float(row.risk) if np.isfinite(row.risk) else CFG["risk_floor"]
            stamp=pd.Timestamp(row.origin_ns,unit="ns",tz="UTC")
            local=[stamp.tz_convert(zone) for zone in ("Asia/Shanghai","Europe/London","America/New_York")]
            local_minutes=[v.hour*60+v.minute for v in local]
            g=np.array([row.minutes,row.budget,row.end_ns-row.origin_ns,row.support_end_ns-row.origin_ns,
                        risk,row.width if np.isfinite(row.width) else 0.,row.initial_cycles,row.initial_crosses,
                        np.sin(phase),np.cos(phase),row.reason=="OK",*local_minutes],float)
            games.append(Game(date,world,row.gid,row.origin_ns,np.ascontiguousarray(st),
                              np.ascontiguousarray(x),np.ascontiguousarray(f),g))
    return games


@njit(cache=True)
def encode(x):
    codes=np.empty(NFEAT,np.int32)
    for k in range(NFEAT):
        codes[k]=k*NBIN+np.searchsorted(CUTS,x[k],"right")
    return codes


@njit(cache=True)
def scores(model,codes):
    y=model[:,-1].copy()
    for j in codes:
        for k in range(len(y)):
            y[k]+=model[k,j]
    return y


@njit(cache=True)
def slot_clock(minute, anchors):
    distance=1000.
    nearest=0.
    for anchor in anchors:
        d=(minute-anchor+720.)%1440.-720.
        if abs(d)<distance:
            distance=abs(d); nearest=d
    if distance>=15.:
        return 0.
    return 1. if nearest>=0. else -1.


@njit(cache=True)
def observe(st,x,g,i,side,n,streak,last_side,last_net,pnl,dd,long_net,short_net,release):
    z=x[i]
    t=st[i,0]/NS
    risk=g[4]
    side_break=z[5] if side==1 else z[6] if side==-1 else max(z[5],z[6])
    low_c=max(0.,z[2]); high_c=max(0.,-z[3])
    own_c=low_c if side==1 else high_c if side==-1 else max(low_c,high_c)
    other_c=high_c if side==1 else low_c if side==-1 else min(low_c,high_c)
    local=np.zeros(3)
    if len(g)>=14:
        local[0]=slot_clock(g[11]+t/60,(540,615,855,1200))
        local[1]=slot_clock(g[12]+t/60,(480,630,900,960))
        local[2]=slot_clock(g[13]+t/60,(500,510,570,600,809))
    return np.array([(g[0]*60-t)/(g[0]*60),(g[1]-n)/6,g[0]/60,g[8],g[9],np.log1p(g[5])/2,
                     g[6]/2,g[7]/4,z[0],z[1],z[2],z[3],z[4],z[5],z[6],z[7],z[8],z[9]/4,
                     z[10]/5,z[11]/3,side,side*z[7],side_break,own_c,other_c,n/g[1],
                     streak/2,last_net/risk,pnl/risk,dd/risk,long_net/risk,short_net/risk,last_side,
                     min(3.,(st[i,0]-max(0,release))/NS/180),((st[i,0]-st[i,3])/NS/60 if side else 0.),
                     min(low_c,high_c),abs(low_c-high_c),local[0],local[1],local[2]])


@njit(cache=True)
def continuation(st,f,g,begin,release,budget):
    """Value under take-every-fresh-contact. Future payoffs never enter online features."""
    pnl=0.
    if budget==0:
        return pnl
    for i in range(begin,len(st)):
        cid=st[i,2]
        if cid<0 or not st[i,5] or st[i,3]<release:
            continue
        y=f[cid]
        if y[0]==2:
            return np.nan
        if y[0]==3:
            continue
        pnl+=y[1]
        budget-=1
        if budget==0 or y[6]+NS>=g[2]:
            return pnl
        release=int(y[6])+NS
    return pnl if g[3]>=g[2] else np.nan


@njit(cache=True)
def labels(st,f,g,i,release,budget,fresh):
    wait=continuation(st,f,g,i+1,release,budget)
    adv=immediate=np.nan
    if fresh:
        y=f[st[i,2]]
        if y[0]==1:
            future=continuation(st,f,g,i+1,int(y[6])+NS,budget-1) if y[6]+NS<g[2] else 0.
            immediate=y[1]
            adv=immediate+future-wait
        elif y[0]==3:
            immediate=adv=0.
    return np.array([wait,adv,immediate])/g[4]


@njit(cache=True)
def _action(policy,threshold,mandatory,fresh,side,x,st,i,n,streak,last_net,model_y,coin,fee_scale,lower_pnl,upper_pnl):
    if policy==3:
        return 1
    if mandatory and n==0:
        return 2 if fresh else 0
    if policy==4 and n>=1 or policy==5 and n>=1 and last_net<0 or policy==6 and streak>=2:
        return 1
    low_c=max(0.,x[i,2]); high_c=max(0.,-x[i,3])
    broken=max(x[i,5],x[i,6])>=.70
    both=min(low_c,high_c)>=.18 and x[i,4]<=.60
    one=max(low_c,high_c)>=.45 and min(low_c,high_c)<.12 and x[i,4]<=.65
    if policy in (7,8) and (streak>=2 or broken or both or (policy==7 and one)):
        return 1
    if policy==8 and fresh:
        damaged=(side==1 and (low_c>=.45 or lower_pnl< -fee_scale)) or (side==-1 and (high_c>=.45 or upper_pnl< -fee_scale))
        if damaged: return 0
    if policy in (9,11):
        enter=model_y[0]+model_y[1]
        if fresh and model_y[1]>threshold and enter>threshold:
            return 2
        if policy==9 and model_y[0]<-threshold:
            return 1
        return 0
    if policy in (10,12):
        if policy==10 and n>0 and (streak>=2 or broken or both) and model_y[0]<-threshold:
            return 1
        return 2 if fresh and model_y[2]>threshold else 0
    if not fresh:
        return 0
    if policy==1:
        return 2 if coin<.50 else 0
    if policy==2:
        return 2 if (side==1 and coin<.68) or (side==-1 and coin<.20) else 0
    return 2


@njit(cache=True)
def replay(st,x,f,g,policy,threshold,mandatory,model,seed,fee,collect,trace_on):
    """Only the current client's own release, paid fills and observed public clock are visible."""
    nst=len(st)
    trace=np.full((nst if trace_on else 0,len(TRACE)),np.nan)
    codes=np.empty((nst if collect else 0,NFEAT),np.int32)
    targets=np.empty((nst if collect else 0,3))
    known=True
    pnl=peak=lowest=dd=long_net=short_net=last_net=0.
    reason=0
    n=enters=ndec=ncands=nskip=nstop=streak=last_side=0
    strict=favorable=0
    release=0
    first=position_seconds=0.
    terminal=g[2]
    if g[10]==0:
        reason=5
        terminal=0.
    elif policy==3:
        reason=1
        nstop=ndec=1
        terminal=0.
        if trace_on and nst>0:
            trace[0]=np.array([0.,0.,-1.,0.,0.,1.,0.,0.,0.,np.nan,np.nan,np.nan,g[1],0.,0.])
    else:
        for i in range(nst):
            clock,public,cid,touch,side,admitted=st[i]
            if clock<release or (not public and (release<=0 or clock!=release)):
                continue
            fresh=cid>=0 and touch>=release and admitted!=0
            use_side=side if fresh else 0
            code=encode(observe(st,x,g,i,use_side,n,streak,last_side,last_net,pnl,dd,long_net,short_net,release))
            ys=scores(model,code) if policy>=9 else np.zeros(3)
            if collect:
                codes[ndec]=code
                targets[ndec]=labels(st,f,g,i,release,int(g[1])-n,fresh)
            # Independent of price path and collector state, stable across platforms.
            h=(seed%104729+int(clock//1_000_000)%104729*8191+113*(cid+1))%104729
            act=_action(policy,threshold,mandatory,fresh,side,x,st,i,n,streak,last_net,ys,h/104729.,g[4],long_net,short_net)
            if trace_on:
                trace[ndec]=np.array([float(i),float(clock),float(cid),float(side),1. if fresh else 0.,float(act),
                                      float(n),pnl,float(streak),ys[0],ys[1],ys[2],g[1]-n,float(release),dd])
            ndec+=1
            ncands+=int(fresh)
            if act==1:
                reason=1; nstop+=1; terminal=clock
                break
            if act==0:
                nskip+=1
                continue
            enters+=1
            y=f[cid]
            if y[0]==2:
                known=False; reason=4; terminal=g[3]
                break
            if y[0]==3:
                continue
            n+=1
            if n==1: first=y[1]
            low=pnl-fee-y[2]
            dd=max(dd,peak-low,y[4])
            lowest=min(lowest,low)
            peak=max(peak,pnl-fee+y[3])
            pnl+=y[1]
            peak=max(peak,pnl)
            lowest=min(lowest,pnl)
            last_net=y[1]
            streak=streak+1 if last_net<-1e-8 else 0
            if side==1: long_net+=last_net
            else: short_net+=last_net
            last_side=side
            position_seconds+=(y[6]-y[5])/NS
            strict+=int(y[1]+1e-8>=.5*g[4] and y[2]<=.75*g[4]+1e-8 and y[4]<=g[4]+1e-8)
            favorable+=int(y[1]>1e-8 and y[2]<=1.5*g[4]+1e-8 and y[4]<=2*g[4]+1e-8)
            release=int(y[6])+NS
            if n>=g[1]:
                reason=2; terminal=y[6]
                break
            if release>=g[2]:
                terminal=g[2]
                break
        else:
            if g[3]<g[2]:
                known=False; reason=3; terminal=max(0.,g[3])
    result=np.array([1. if known else 0.,pnl,float(n),float(enters),float(ndec),float(ncands),float(nskip),
                     float(nstop),dd,peak,lowest,float(streak),max(0.,terminal/NS),float(reason),
                     first,pnl-first,float(strict),float(favorable),max(0.,terminal)/NS,position_seconds,n*fee])
    return result,trace[:ndec],codes[:ndec],targets[:ndec]


@njit(cache=True)
def hindsight(st,f,g):
    """Two exact constrained interval ceilings on known outcomes. Unseen tail remains flagged."""
    valid=[]
    for i in range(len(st)):
        cid=st[i,2]
        if cid>=0 and st[i,5] and f[cid,0]==1:
            valid.append(i)
    n=len(valid)
    # Optimal cash return and maximum count of positive completed trades on genuinely disjoint visits.
    cap=int(g[1])
    value=np.zeros((n,cap+1)); positives=np.zeros((n,cap+1),np.int64)
    best=0.; count=0
    for a in range(n-1,-1,-1):
        i=valid[a]; cid=st[i,2]
        next_clock=int(f[cid,6])+NS
        for b in range(1,cap+1):
            v=0.; m=0
            for z in range(a+1,n):
                if st[valid[z],3]>=next_clock:
                    v=max(v,value[z,b-1]); m=max(m,positives[z,b-1])
            value[a,b]=f[cid,1]+v
            positives[a,b]=int(f[cid,1]>1e-8)+m
        best=max(best,value[a,cap]);count=max(count,positives[a,cap])
    return best,count,n
