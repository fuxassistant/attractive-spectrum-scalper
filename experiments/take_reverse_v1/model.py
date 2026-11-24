"""Fit expected one-leg after-cost cash from reverse and from waiting; finishing has value zero."""
from copy import deepcopy
from time import perf_counter
import json
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler
from .data import OUT,STATIC
from experiments.amplitude_context_v2.context import OUT as V2
from experiments.amplitude_player_v1.account import cohort_dates,date_interval

class GateGRU(nn.Module):
    def __init__(self,static_size,seq_size):
        super().__init__()
        self.gru=nn.GRU(seq_size,16,batch_first=True)
        self.head=nn.Sequential(nn.Linear(static_size+16,24),nn.ReLU(),nn.Linear(24,2))

    def forward(self,s,x):
        _,state=self.gru(x)
        return self.head(torch.cat((s,state[-1]),dim=1))


def run(last_only=False):
    dest=OUT/"last_only" if last_only else OUT
    dest.mkdir(exist_ok=True)
    torch.manual_seed(183)
    torch.set_num_threads(3)
    rng=np.random.default_rng(183)
    df=pd.read_parquet(OUT/"gates.parquet")
    seq=np.load(OUT/"sequence.npy")
    if last_only:
        seq=np.repeat(seq[:,-1:,:],seq.shape[1],axis=1)
    static=df[STATIC+["first_hold"]].to_numpy(dtype="float32")
    train=df.year.isin(map(str,range(2013,2022))).to_numpy()
    val=df.year.eq("2022").to_numpy()
    scale=1+df.width.to_numpy()
    target=df[["reverse","wait"]].to_numpy()/scale[:,None]
    complete=np.isfinite(target).all(axis=1)
    train &= complete
    val &= complete
    weights=1/df.groupby(["year","episode_id"]).event_id.transform("count").to_numpy()
    weights=weights/weights[train].mean()
    def scaler(values,ix):
        model=StandardScaler().fit(values[ix].reshape(-1,values.shape[-1]))
        return model,np.clip(model.transform(values.reshape(-1,values.shape[-1])).reshape(values.shape),-10,10)
    ss,static=scaler(static,train)
    sx,seq=scaler(seq,train)
    joblib.dump((ss,sx),dest/"scalers.joblib")
    pred={}
    times={}
    for trees in (8,16):
        key=f"trees{trees}"
        t=perf_counter()
        x=np.column_stack([static,seq.reshape(len(seq),-1)])
        model=ExtraTreesRegressor(n_estimators=trees,min_samples_leaf=40,max_depth=9,n_jobs=3,random_state=183)
        model.fit(x[train],target[train],sample_weight=weights[train])
        pred[key]=model.predict(x)
        joblib.dump(model,dest/(key+".joblib"))
        times[key]=perf_counter()-t
    s,x,y,w=[torch.from_numpy(a.astype("float32")) for a in (static,seq,target,weights)]
    model=GateGRU(static.shape[-1],seq.shape[-1])
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002)
    best=np.inf
    curve=[]
    t=perf_counter()
    for epoch in range(1,17):
        model.train()
        for batch in np.array_split(rng.permutation(np.flatnonzero(train)),int(np.ceil(train.sum()/256))):
            p=model(s[batch],x[batch])
            loss=((p-y[batch]).square().mean(1)*w[batch]).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            err=(model(s[val],x[val])-y[val]).square().mean(1)
            mse=float((err*w[val]).sum()/w[val].sum())
        curve.append(dict(epoch=epoch,val_mse=mse,sec=perf_counter()-t))
        if mse<best:
            best=mse
            best_epoch=epoch
            state=deepcopy(model.state_dict())
    model.load_state_dict(state)
    torch.save(state,dest/"gru.pt")
    with torch.no_grad():
        pred["gru"]=torch.cat([model(a,b) for a,b in zip(s.split(1024),x.split(1024))]).numpy()
    times["gru"]=perf_counter()-t
    pd.DataFrame(curve).to_csv(dest/"epochs.csv",index=False)
    decisions=df[["event_id","episode_id","gate","year","reverse","wait","chain","n_chain","wait_id"]].copy()
    decisions["finish"]=0.
    arm_cash=np.column_stack((np.zeros(len(df)),df.reverse,df.wait))
    for name,p in pred.items():
        choice=np.column_stack((np.zeros(len(df)),p)).argmax(axis=1)
        decisions[name+"_action"]=choice
        decisions[name]=arm_cash[np.arange(len(df)),choice]
    decisions.to_parquet(dest/"decision_log.parquet",index=False)
    info=dict(train_known=int(train.sum()),train_episodes=int(df[train].episode_id.nunique()),validation=int(val.sum()),
              best_epoch=best_epoch,seconds=times)
    (dest/"training.json").write_text(json.dumps(info,indent=2))
    print(info)
    book=pd.read_parquet(V2/"corridors.parquet").query("role=='day_vwap_active_one_managed'").copy()
    historic=pd.read_parquet(V2/"corridors.parquet").query("role=='day_vwap_active_alt_managed'").set_index("episode_id")
    outer=decisions[decisions.year.isin(["2024","2025","2026","q1"])]
    book=book.merge(outer.drop(columns="year"),on="episode_id",how="left",validate="1:1")
    book["historical_alt"]=book.episode_id.map(historic.net)-book.net
    cohorts=cohort_dates()
    for year in ("2024","2025"):
        cohorts[year]=set(book.loc[book.date.str.startswith(year),"date"])
    cohorts["q1"]=set(pd.bdate_range("2026-01-01","2026-03-31").strftime("%Y-%m-%d"))
    rows=[]
    for cohort,dates in cohorts.items():
        sample=book[book.date.isin(dates)]
        gate=sample.gate.notna()
        for policy in ["finish","reverse","chain","wait","historical_alt",*pred]:
            inc=sample[policy].where(gate,0.) if policy!="historical_alt" else sample[policy]
            wait=sample.wait.where(gate,0.)
            d=(inc-wait).groupby(sample.date).sum()
            low,high=date_interval(d)
            acts=sample.loc[gate,policy+"_action"] if policy in pred else pd.Series(dtype=int)
            rows.append(dict(cohort=cohort,policy=policy,slots=len(sample),first=int(sample.n.sum()),gates=gate.sum(),
                             reversed=(acts==1).sum(),waited=(acts==2).sum(),finished=(acts==0).sum(),
                             unknown=inc.isna().sum(),delta=inc.sum(),net=(sample.net+inc).sum(),
                             paired_wait=d.sum(),low=low,high=high))
    book.to_parquet(dest/"corridors.parquet",index=False)
    pd.DataFrame(rows).to_csv(dest/"results.csv",index=False)

if __name__=="__main__":
    import sys
    run(last_only="--last-only" in sys.argv)

