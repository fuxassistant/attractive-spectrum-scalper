"""Delayed activity and net-entry admission. Each estimator reads one closed-minute state."""
import numpy as np
from numba import njit
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import roc_auc_score
from .state import FEATURES, FEATURE_GROUPS

HORIZON = 15
CONFIDENCE_LIFE = 6
FEE = .50

@njit(cache=True)
def _labels(valid, touch, lo, hi, mark, opens):
    """Privileged labels: frozen-wall roundtrip; one actual hard-stop midpoint entry."""
    n = len(valid)
    activity = np.full(n,np.nan)
    net = np.full(n,np.nan)
    for t in range(n):
        if not valid[t]:
            continue
        width = hi[t]-lo[t]
        if width<=0:
            continue
        if t+HORIZON<n:
            kept = 0
            changes = 0
            prev = 0
            complete = True
            for j in range(t,t+HORIZON+1):
                if not np.isfinite(mark[j]) or not np.isfinite(opens[j]):
                    complete = False
                    break
                pos = (mark[j]-lo[t])/width
                kept += int(-.1 <= pos <= 1.1)
                zone = -1 if pos <= .35 else (1 if pos >= .65 else 0)
                if zone:
                    changes += int(prev == -zone)
                    prev = zone
            if complete:
                activity[t] = 1. if kept>=12 and changes>=2 else 0.
        side = touch[t]
        if side==0 or t+9>n or not np.isfinite(opens[t]):
            continue
        mid = (lo[t]+hi[t])*.5
        stop = lo[t]-.1*width if side==1 else hi[t]+.1*width
        for j in range(t+1,t+10):
            if not np.isfinite(opens[j]):
                break
            if j==n or j==t+9:
                net[t] = side*(opens[j]-opens[t])-FEE
                break
            if not np.isfinite(mark[j]):
                break
            if not valid[j] or side*(mark[j]-mid)>=0 or side*(mark[j]-stop)<=0:
                net[t] = side*(opens[j]-opens[t])-FEE
                break
    return activity,net


def labels(slot):
    return _labels(*(slot[k] for k in ("valid","touch","lower","upper","signal_close","opens")))


def _fit_rows(slots,ix):
    ax,ex,ay,ey,aw,ew = [],[],[],[],[],[]
    for k,s in enumerate(slots):
        a,e=labels(s)
        # Stratify over minute-of-slot using the slot ordinal; keep empirical target balance.
        ia=np.flatnonzero(np.isfinite(a)&((np.arange(len(a))+k)%4==0))
        ie=np.flatnonzero(np.isfinite(e)&((np.arange(len(e))+k)%2==0))
        for idx,x,y,w,target in [(ia,ax,ay,aw,a),(ie,ex,ey,ew,e)]:
            if len(idx):
                x.append(s["x"][np.ix_(idx,ix)])
                y.append(target[idx])
                w.append(np.full(len(idx),1/len(idx)))
    return [np.concatenate(v) for v in (ax,ay,aw,ex,ey,ew)]


def _scores(slots,model):
    activity,entry=[],[]
    ix=model["indices"]
    for start in range(0,len(slots),256):
        chunk=slots[start:start+256]
        x=np.concatenate([s["x"][:,ix] for s in chunk]).reshape(-1,len(ix))
        # Output preserves all chronological states, including idle slots.
        activity.append(model["activity"].predict(x).reshape(len(chunk),120))
        entry.append(model["entry"].predict(x).reshape(len(chunk),120))
    return np.vstack(activity),np.vstack(entry)


@njit(cache=True)
def _gates(a,valid,touch,threshold):
    """Activate on 2 consecutive high-confidence observations; allow 6 later entry clocks."""
    onset=np.full(a.shape,-1)
    first=np.full(len(a),-1)
    for k in range(len(a)):
        recent=-100
        birth=-1
        for t in range(a.shape[1]):
            if not valid[k,t]:
                recent=-100
                birth=-1
                continue
            if t>recent+CONFIDENCE_LIFE:
                birth=-1
            if birth>=0 and touch[k,t] and t<=111:
                onset[k,t]=birth
            if t>0 and valid[k,t-1] and min(a[k,t-1],a[k,t])>=threshold:
                if birth<0:
                    birth=t
                recent=t
                if first[k]<0:
                    first[k]=t
    return first,onset


def _choose(first,onset,e,floor):
    ok=(onset>=0)&(e>floor)
    any_entry=ok.any(1)
    start=np.where(any_entry,ok.argmax(1),-1)
    activation=np.where(any_entry,onset[np.arange(len(ok)),np.maximum(start,0)],first)
    return activation,start


def _masks(slots):
    return tuple(np.stack([s[k] for s in slots]) for k in ("valid","touch"))


def fit_admission(train,cal,variant="all"):
    groups={"base":["base"],"multi":["base","multi"],"all":["base","multi","vwap"],
            "vwap":["base","vwap"]}
    cols=sum((FEATURE_GROUPS[g] for g in groups[variant]),[]) if isinstance(variant,str) else list(variant)
    ix=[FEATURES.index(f) for f in cols]
    ax,ay,aw,ex,ey,ew=_fit_rows(train,ix)
    def forest(seed):
        return ExtraTreesRegressor(n_estimators=16,max_depth=12,min_samples_leaf=48,n_jobs=3,random_state=seed)
    a=forest(1021).fit(ax,ay,sample_weight=aw)
    e=forest(1031).fit(ex,ey,sample_weight=ew)
    model=dict(indices=ix,features=cols,activity=a,entry=e,
               train_activity_n=len(ay),train_entry_n=len(ey),train_activity_rate=float(ay.mean()))
    pa,pe=_scores(cal,model)
    valid,touch=_masks(cal)
    activity_floor=float(np.quantile(pa[valid],.65))
    first,onset=_gates(pa,valid,touch,activity_floor)
    eligible=onset>=0
    active_floor=float(np.quantile(pe[eligible],.75)) if eligible.any() else np.inf
    model.update(activity_floor=activity_floor,active_floor=active_floor,primary_floor=np.inf)
    metrics=[]
    best=0.
    known=np.stack([labels(s)[1] for s in cal])
    minutes=np.asarray([s["episode_id"] for s in cal])
    for cutoff in (0.,.05,.10,.20):
        _,entries=_choose(first,onset,pe,cutoff)
        entered=entries>=0
        pnl=known[np.where(entered)[0],entries[entered]]
        cash=float(np.nansum(pnl))
        weeks=len(np.unique(minutes[entered]//10080))
        metrics.append(dict(cutoff=cutoff,trades=len(pnl),unknown=int(np.isnan(pnl).sum()),weeks=weeks,net=cash))
        if len(pnl)>=30 and weeks>=8 and np.isfinite(pnl).all() and cash>best:
            best=cash
            model["primary_floor"]=cutoff
    model.update(calibration=metrics,cal_activated=int((first>=0).sum()),cal_supported=int(eligible.any(1).sum()))
    return model


def _pack(slots,model):
    pa,pe=_scores(slots,model)
    first,onset=_gates(pa,*_masks(slots),model["activity_floor"])
    return first,onset,pe


def both_decisions(slots,model):
    args=_pack(slots,model)
    return {m:_choose(*args,model[m+"_floor"]) for m in ("primary","active")}


def decide(slots,model,active=False):
    return _choose(*_pack(slots,model),model["active_floor" if active else "primary_floor"])


def both_starts(slots,model):
    return {k:v[1] for k,v in both_decisions(slots,model).items()}


def starts(slots,model,active=False):
    return decide(slots,model,active)[1]


def start_index(slot,model,active=False):
    return int(starts([slot],model,active)[0])


def evaluate_admission(slots,model):
    pa,pe=_scores(slots,model)
    ys=[labels(s) for s in slots]
    res={}
    for j,(name,scores) in enumerate([("activity",pa),("entry",pe)]):
        y=np.stack([v[j] for v in ys])
        known=np.isfinite(y)
        truth=y[known]>0
        res[name+"_n"]=int(known.sum())
        res[name+"_rate"]=float(truth.mean()) if len(truth) else None
        res[name+"_auc"]=float(roc_auc_score(truth,scores[known])) if len(np.unique(truth))==2 else None
    return res

