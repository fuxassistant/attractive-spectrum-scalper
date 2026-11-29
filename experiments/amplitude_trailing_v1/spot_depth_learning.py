"""Train on earlier cTrader projected depth; lock five later native-packet dates before opening their outcomes."""
import argparse
import json
from pathlib import Path

from catboost import CatBoostRegressor
import joblib
import numpy as np
import pandas as pd

from .build import sha256, write_json
from . import spot_depth_game as game

MENU=np.array(game.ARMS)
SPECS=[dict(rep=r,target=y,depth=d) for d in (3,5) for y in ("cash","risk","downside") for r in ("geometry","life","depth")]
MARGINS=(0.,.05,.20)
MECH=game.ARMS.index((0,0,0,1,0))
FAST=game.ARMS.index((0,0,0,1,1))


def dataset(xroot, yroot=None):
    days=sorted(json.loads((xroot/"complete.json").read_text()))
    if yroot and days!=sorted(json.loads((yroot/"complete.json").read_text())):raise ValueError("X/Y dates differ")
    blocks=[]
    for date in days:
        with np.load(xroot/(date+".npz")) as a:
            t,geo,book=a["stamps"],a["x"],a["book"]
        z=dict(date=np.repeat(date,len(t)),t=t,geo=geo,book=book)
        if yroot:
            with np.load(yroot/(date+".npz")) as f:z["y"]=f["y"]
        blocks.append(z)
    if not blocks:raise ValueError("No admissible depth dates")
    return {k:np.concatenate([v[k] for v in blocks]) for k in blocks[0]}


def design(data,idx,rep):
    n=len(idx);arms=len(MENU);shape,angle,side,mode,trail=MENU.T
    x=data["geo"][idx[:,None],shape,angle]
    ok=np.isfinite(x[:,:,0])
    risk=np.maximum(.20,.25*x[:,:,0])
    parts=[x[:,:,[0,1,2,23]],np.broadcast_to(MENU,(n,*MENU.shape))]
    if rep!="geometry":
        parts.append(x[:,:,3:23])
        dt=pd.to_datetime(data["t"][idx],utc=True)
        hours=[]
        for tz in ("Asia/Shanghai","Europe/London","America/New_York"):
            v=dt.tz_convert(tz)
            angle_day=(v.hour.to_numpy()+v.minute.to_numpy()/60.)*(np.pi/12)
            hours.extend([np.sin(angle_day),np.cos(angle_day)])
        parts.append(np.broadcast_to(np.stack(hours,axis=1)[:,None,:],(n,arms,len(hours))))
    if rep=="depth":
        b=data["book"][idx]
        parts.append(np.broadcast_to(b[:,None,:],(n,arms,b.shape[-1])))
    matrix=np.concatenate(parts,axis=2)
    return np.nan_to_num(matrix,nan=-1000.).astype("float32"),ok,risk


def fit(data,idx,spec):
    x,ok,r=design(data,idx,spec["rep"])
    y=data["y"][idx];net=y[:,:,1].copy()
    if spec["target"]=="risk":net=net/r
    elif spec["target"]=="downside":net=(net-.15*np.nan_to_num(y[:,:,2])-.10*np.nan_to_num(y[:,:,3]))/r
    known=ok & np.isfinite(net)
    ix,aa=np.where(known)
    date=data["date"][idx][ix]
    _,inv,cnt=np.unique(date,return_inverse=True,return_counts=True)
    weights=1./cnt[inv]
    model=CatBoostRegressor(depth=spec["depth"],iterations=110,learning_rate=.045,l2_leaf_reg=10,
                            thread_count=1,verbose=False,allow_writing_files=False,random_seed=1761)
    model.fit(x[ix,aa],net[ix,aa],sample_weight=weights/weights.mean())
    return model


def predict(model,data,idx,spec):
    x,ok,r=design(data,idx,spec["rep"])
    output=np.full(ok.shape,-np.inf)
    if ok.any():
        output[ok]=model.predict(x[ok],thread_count=1)
        if spec["target"]!="cash":output[ok]*=r[ok]
    return np.round(output,7)


def pick(scores,margin):
    a=scores.argmax(1)
    return np.where(scores.max(1)>margin,a,-1)


def ledger(data,idx,a):
    sub=data["y"][idx,np.maximum(a,0)].copy()
    sub[a<0]=np.nan;sub[a<0,0]=4;sub[a<0,1]=0
    r=np.maximum(.20,.25*data["geo"][idx,MENU[np.maximum(a,0),0],MENU[np.maximum(a,0),1],0])
    df=pd.DataFrame(sub,columns=game.FIELDS)
    df["date"]=data["date"][idx];df["stamp"]=data["t"][idx];df["phase"]=((df.stamp//(60*game.NS)-15)//6)%2
    df["action"]=a;df["order"]=a>=0;df["fill"]=df.entry.notna();df["strict"]=(df.net>=.5*r-1e-7)&(df.mae<=.75*r+1e-7)&(df.giveback<=r+1e-7)
    df["favorable"]=(df.net>1e-7)&(df.mae<=1.5*r+1e-7)&(df.giveback<=2*r+1e-7)
    df["unknown"]=df.status==2;df["complete"]=df.status==1
    if (df.holding.dropna()>540+1e-7).any():raise AssertionError("Overlong position")
    return df


def daily(df):
    return df.groupby(["date","phase"],as_index=False).agg(slots=("stamp","size"),orders=("order","sum"),
        fills=("fill","sum"),complete=("complete","sum"),unknown=("unknown","sum"),net=("net","sum"),
        strict=("strict","sum"),favorable=("favorable","sum"),movement=("mid_drift","sum"),entry_halfspread=("spread_in","sum"),
        exit_halfspread=("spread_out","sum"),mae=("mae","sum"),giveback=("giveback","sum"))


def masks(data,idx):
    g=data["geo"][idx[:,None],MENU[:,0],MENU[:,1],0]
    return np.isfinite(g)


def fit_and_seal(train_x, train_y,test_x,out):
    out.mkdir(parents=True,exist_ok=False)
    train=dataset(train_x,train_y);dates=sorted(np.unique(train["date"]))
    if any(d>="2026-04-01" for d in dates) or len(dates)<8:raise ValueError("Need eight independently admitted pre-April training dates")
    splits=np.array_split(dates,3)
    write_json(out/"protocol.json",dict(source=sha256(Path(__file__)),train=sha256(train_x/"complete.json"),labels=sha256(train_y/"complete.json"),
           specs=SPECS,margins=MARGINS,fold_dates=[v.tolist() for v in splits],primary="best mean daily cash minus standard error over two expanding folds; positive gate else WAIT",
           forced="best compulsory action on available geometry; diagnostic",new_market="true XAUUSD cTrader visible positive depth, Jan-Mar fitting, August quoted-price replay"))
    folds=[];declared_best=[]
    for i,spec in enumerate(SPECS):
        for period in splits[1:]:
            tr=np.flatnonzero(train["date"]<period[0]);val=np.flatnonzero(np.isin(train["date"],period))
            model=fit(train,tr,spec);values=predict(model,train,val,spec)
            for margin in [*MARGINS,-1e8]:
                d=daily(ledger(train,val,pick(values,margin)))
                folds.append(d.assign(spec=i,margin=margin))
    fd=pd.concat(folds);fd.to_csv(out/"development_daily.csv",index=False)
    ranked=[]
    for (i,m),g in fd.groupby(["spec","margin"]):
        v=g.groupby("date").net.sum()/2; fills=int(g.complete.sum())
        ranked.append(dict(spec=int(i),margin=float(m),score=v.mean()-v.sem(),net=v.sum(),fills=fills,days=int((g.groupby("date").complete.sum()>0).sum())))
    rank=pd.DataFrame(ranked).sort_values(["score","spec","margin"],ascending=[False,True,False])
    rank.to_csv(out/"ranking.csv",index=False)
    active=rank[rank.margin.ge(0) & rank.fills.ge(30) & rank.days.ge(5)]
    forced=rank[rank.margin.lt(0)].iloc[0]
    roles={"forced":(int(forced.spec),float(forced.margin))}
    if len(active):
        champion=active.iloc[0];roles["support_diagnostic"]=(int(champion.spec),float(champion.margin))
        if champion.score>0:roles["primary"]=roles["support_diagnostic"]
    selected_models={}
    for i,_ in set(roles.values()):
        if i in selected_models:continue
        selected_models[i]=fit(train,np.arange(len(train["date"])),SPECS[i])
        joblib.dump(selected_models[i],out/f"model_{i}.joblib",compress=3)
    write_json(out/"frozen.json",dict(roles=roles,primary=roles.get("primary","WAIT"),ranking=sha256(out/"ranking.csv"),
                   models={str(i):sha256(out/f"model_{i}.joblib") for i in selected_models}))
    test=dataset(test_x)
    if list(np.unique(test["date"]))!=game_dates():raise ValueError("Unexpected assessment dates")
    ix=np.arange(len(test["date"]));allowed=masks(test,ix)
    actions=pd.DataFrame(dict(date=test["date"],stamp=test["t"],wait=-1,primary=-1,
                              hard=np.where(allowed[:,MECH],MECH,-1),fast=np.where(allowed[:,FAST],FAST,-1)))
    for role,(i,m) in roles.items():actions[role]=pick(predict(selected_models[i],test,ix,SPECS[i]),m)
    # Same enrollment clocks and availability. No outcome influences the sampled control.
    rng=np.random.default_rng(3743)
    control=np.full(len(ix),-1)
    for k in np.flatnonzero(actions.forced>=0):control[k]=rng.choice(np.flatnonzero(allowed[k]))
    actions["random_forced"]=control
    actions.to_parquet(out/"actions.parquet",index=False)
    write_json(out/"seal.json",dict(actions=sha256(out/"actions.parquet"),frozen=sha256(out/"frozen.json"),
            features=sha256(test_x/"complete.json"),columns=["stamps","x","book"],evaluation_outcomes_read=[]))


def game_dates():
    from .spot_depth_tape import DATES
    return DATES


def score(test_x,test_y,out):
    locked=json.loads((out/"seal.json").read_text())
    if locked["actions"]!=sha256(out/"actions.parquet") or locked["features"]!=sha256(test_x/"complete.json"):
        raise ValueError("Previously frozen dates/choices changed")
    cfg=json.loads((test_y/"protocol.json").read_text());dest=out/f"score_{cfg['latency_ms']}ms_{cfg['fee']:.2f}"
    dest.mkdir(parents=True,exist_ok=False)
    data=dataset(test_x,test_y);ix=np.arange(len(data["date"]));choices=pd.read_parquet(out/"actions.parquet")
    if not np.array_equal(data["t"],choices.stamp):raise ValueError("Clock mismatch")
    all_d=[];all_rows=[]
    for role in choices.columns.drop(["date","stamp"]):
        z=ledger(data,ix,choices[role].to_numpy());all_rows.append(z.assign(role=role));all_d.append(daily(z).assign(role=role))
    d=pd.concat(all_d);d.to_csv(dest/"daily.csv",index=False)
    q=pd.concat(all_rows,ignore_index=True);q.to_parquet(dest/"ledger.parquet",index=False)
    d.drop(columns=["date"]).groupby(["role","phase"],as_index=False).sum().to_csv(dest/"summary.csv",index=False)
    pairs=[]
    for role,ref in [("fast","hard"),("forced","hard"),("forced","random_forced"),("primary","wait")]:
        a=q[q.role.eq(role)].merge(q[q.role.eq(ref)],on=["date","stamp","phase"],suffixes=("_a","_b"),validate="one_to_one")
        for phase,g in a.groupby("phase"):
            m=g.net_a.notna()&g.net_b.notna()
            daily_delta=(g.net_a-g.net_b)[m].groupby(g.date[m]).sum()
            pairs.append(dict(role=role,reference=ref,phase=phase,known=int(m.sum()),common_closed=int((g.complete_a&g.complete_b).sum()),
                              delta=(g.net_a-g.net_b)[m].sum(),positive_dates=int((daily_delta>1e-7).sum()),
                              min_day=daily_delta.min(),max_day=daily_delta.max()))
    pd.DataFrame(pairs).to_csv(dest/"paired.csv",index=False)
    write_json(dest/"receipt.json",dict(seal=sha256(out/"seal.json"),outcomes=sha256(test_y/"complete.json"),summary=sha256(dest/"summary.csv")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=["seal","score"]);p.add_argument("paths",type=Path,nargs="+")
    a=p.parse_args();(fit_and_seal if a.mode=="seal" else score)(*a.paths)
