"""Two entry targets and temporally cross-fitted selective future branches."""
from numba import njit
import numpy as np

from . import rotation_play as p
from .rotation_data import NS

METHOD={"cash":-4,"first_only":-3,"always_center":-2,"always_far":-1,"teacher":0,
        "value":1,"patient":2,"no_retire":3,"coin":4}
ACTIONS=("SKIP","STOP_GAME","ENTER_CENTER","ENTER_FAR")
TRACE=p.TRACE+("far_advantage","immediate_far")


@njit(cache=True)
def apply_trade(h,y,side,fee,risk):
    pnl=h[4]
    low=pnl-fee-y[2]
    h[5]=max(h[5],h[9]-low,y[4])
    h[10]=min(h[10],low)
    h[9]=max(h[9],pnl-fee+y[3])
    h[4]+=y[1]
    h[9]=max(h[9],h[4]);h[10]=min(h[10],h[4])
    h[0]+=1
    h[1]=h[1]+1 if y[1]<-1e-8 else 0.
    h[2]=side;h[3]=y[1]
    h[6 if side==1 else 7]+=y[1]
    h[8]=y[6]+NS
    if h[0]==1:
        h[11]=y[1]
    h[12]+=(y[6]-y[5])/NS
    h[13]+=int(y[1]+1e-8>=.5*risk and y[2]<=.75*risk+1e-8 and y[4]<=risk+1e-8)
    h[14]+=int(y[1]>1e-8 and y[2]<=1.5*risk+1e-8 and y[4]<=2*risk+1e-8)


@njit(cache=True)
def encode_state(st,x,g,i,h,fresh):
    side=st[i,4] if fresh else 0
    return p.encode(p.observe(st,x,g,i,side,int(h[0]),int(h[1]),int(h[2]),h[3],h[4],h[5],h[6],h[7],int(h[8])))


@njit(cache=True)
def decide(st,x,g,i,h,fresh,method,th,mandatory,restriction,ys,seed):
    if method==-4: return 1
    if method==-3 and h[0]>0: return 1
    if mandatory and h[0]==0:
        return 2 if fresh else 0
    if method in (-3,-2): return 2 if fresh else 0
    if method==-1: return 3 if fresh else 0
    if method==4:
        if not fresh: return 0
        coin=(seed%104729+int(st[i,0]//1_000_000)%104729*8191+(st[i,2]+1)*113)%104729
        return 0 if coin<52365 else 2 if coin<78547 else 3
    if method==0:
        if not fresh: return 0
        best=0 if ys[3]>=ys[4] else 1
        return 2+best if ys[3+best]>0. else 0
    if fresh:
        best=0 if ys[1]>=ys[2] else 1
        if restriction>=0: best=restriction
        adv=ys[1+best]
        if adv>th and ys[0]+adv>th: return 2+best
    if ys[0] < -th:
        if method==1: return 1
        broken=max(x[i,5],x[i,6])>=.7
        squeezed=min(max(0.,x[i,2]),max(0.,-x[i,3]))>=.18 and x[i,4]<=.60
        if method==2 and (h[1]>=2 or broken or squeezed): return 1
    return 0


@njit(cache=True)
def future_teacher(st,x,f,g,begin,h,teacher,fee,cost_idx):
    """Selective teacher sees only future gates as they arrive on this hypothetical paid path."""
    if h[0]>=g[1] or h[8]>=g[2]:
        return 0.
    before=h[4]
    for i in range(begin,len(st)):
        c=st[i,2]
        if c<0 or not st[i,5] or st[i,3]<h[8]:
            continue
        code=encode_state(st,x,g,i,h,True)
        ys=p.scores(teacher,code)
        choice=decide(st,x,g,i,h,True,0,0.,False,-1,ys,0)
        if choice<2: continue
        y=f[(choice-2)*2+cost_idx,c]
        if y[0]==2: return np.nan
        if y[0]==3: continue
        apply_trade(h,y,st[i,4],fee,g[4])
        if h[0]>=g[1] or h[8]>=g[2]: return h[4]-before
    return h[4]-before if g[3]>=g[2] else np.nan


@njit(cache=True)
def options(st,x,f,g,i,h,fresh,teacher,fee,cost):
    wait=future_teacher(st,x,f,g,i+1,h.copy(),teacher,fee,cost)
    out=np.full(5,np.nan)
    out[0]=wait
    if fresh:
        for arm in range(2):
            y=f[arm*2+cost,st[i,2]]
            if y[0]==3:
                out[1+arm]=out[3+arm]=0.
            elif y[0]==1:
                post=h.copy()
                apply_trade(post,y,st[i,4],fee,g[4])
                later=future_teacher(st,x,f,g,i+1,post,teacher,fee,cost)
                out[1+arm]=y[1]+later-wait
                out[3+arm]=y[1]
    return out/g[4]


@njit(cache=True)
def play(st,x,f,g,method,th,mandatory,restriction,model,subsequent,seed,fee,cost,collect,trace_on):
    n=len(st);h=np.zeros(15)
    trace=np.full((n if trace_on else 0,len(TRACE)),np.nan)
    codes=np.empty((n if collect else 0,p.NFEAT),np.int32)
    labels=np.full((n if collect else 0,5),np.nan)
    ndec=enters=fresh_count=skips=stops=reason=0
    known=True;terminal=g[2]
    if not g[10]:
        reason=5;terminal=0.
    elif method==-4:
        reason=1;stops=ndec=1;terminal=0.
        if n and trace_on:
            trace[0]=np.array([0.,0.,-1.,0.,0.,1.,0.,0.,0.,np.nan,np.nan,np.nan,g[1],0.,0.,np.nan,np.nan])
    else:
        for i in range(n):
            clock,public,c,touch,side,admitted=st[i]
            if clock<h[8] or (not public and (h[8]<=0 or clock!=h[8])): continue
            fresh=c>=0 and touch>=h[8] and admitted!=0
            code=encode_state(st,x,g,i,h,fresh)
            ys=p.scores(model,code) if 0<=method<=3 else np.zeros(5)
            if collect:
                codes[ndec]=code
                labels[ndec]=options(st,x,f,g,i,h,fresh,subsequent,fee,cost)
            act=decide(st,x,g,i,h,fresh,method,th,mandatory,restriction,ys,seed)
            if trace_on:
                trace[ndec]=np.array([float(i),float(clock),float(c),float(side),1. if fresh else 0.,float(act),
                                      h[0],h[4],h[1],ys[0],ys[1],ys[3],g[1]-h[0],h[8],h[5],ys[2],ys[4]])
            ndec+=1;fresh_count+=int(fresh)
            if act==1:
                reason=1;stops+=1;terminal=clock
                break
            if act==0:
                skips+=1
                continue
            enters+=1
            y=f[(act-2)*2+cost,c]
            if y[0]==2:
                known=False;reason=4;terminal=g[3]
                break
            if y[0]==3: continue
            apply_trade(h,y,side,fee,g[4])
            if h[0]>=g[1]:
                reason=2;terminal=y[6]
                break
            if h[8]>=g[2]: break
        else:
            if g[3]<g[2]:
                known=False;reason=3;terminal=max(0.,g[3])
    out=np.array([1. if known else 0.,h[4],h[0],float(enters),float(ndec),float(fresh_count),float(skips),
                  float(stops),h[5],h[9],h[10],h[1],max(0.,terminal)/NS,float(reason),h[11],h[4]-h[11],
                  h[13],h[14],max(0.,terminal)/NS,h[12],h[0]*fee])
    return out,trace[:ndec],codes[:ndec],labels[:ndec]


@njit(cache=True)
def joint_ceiling(st,f,g,cost):
    """Exhaustive-compatible DAG dynamic program with distinct center/far liquidation clocks."""
    valid=[]
    for i in range(len(st)):
        c=st[i,2]
        if c>=0 and st[i,5]:
            for arm in range(2):
                if f[2*arm+cost,c,0]==1: valid.append((i,arm))
    n=len(valid); budget=int(g[1])
    value=np.zeros((n,budget+1));positive=np.zeros((n,budget+1),np.int64)
    for a in range(n-1,-1,-1):
        i,arm=valid[a];c=st[i,2]
        y=f[2*arm+cost,c]
        for b in range(1,budget+1):
            v=0.;pmax=0
            for k in range(a+1,n):
                j,_=valid[k]
                if st[j,3]>=y[6]+NS:
                    v=max(v,value[k,b-1]);pmax=max(pmax,positive[k,b-1])
            value[a,b]=y[1]+v
            positive[a,b]=int(y[1]>1e-8)+pmax
    return ((max(0.,np.max(value)) if n else 0.),(int(np.max(positive)) if n else 0))
