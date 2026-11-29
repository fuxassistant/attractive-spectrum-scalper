"""One paired experiment: add packet-wise contracts per dollar to price, clock and spread."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier,CatBoostRegressor
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
BANK=HERE.parent/"small_bricks"
CAP=24_000
CONFIG=dict(iterations=32,depth=4,learning_rate=.09,l2_leaf_reg=5.,border_count=32,random_seed=117,
            thread_count=1,verbose=False,allow_writing_files=False,bootstrap_type="No",random_strength=0.)
GEOMETRY=["side_direction","log_seconds","log_renko_bodies","side_progress_re","log_actual_path_usd",
          "side_early_progress_re","side_late_progress_re","observed"]
EXCLUDE={"run_log_volume","run_log_contracts_per_dollar","run_aggressor"}


class Bank:
    def __init__(self):
        self.meta=pd.read_parquet(BANK/"meta.parquet",
                               columns=["origin_id","date","family","scale","signal_ns","fold_id","label_available_ns"])
        schema=json.loads((BANK/"schema.json").read_text(encoding="utf-8"))
        self.folds=json.loads((BANK/"folds.json").read_text())
        with np.load(BANK/"arrays.npz") as source:
            np.testing.assert_array_equal(source["origin_id"],self.meta.origin_id)
            self.seq=source["seq"];self.static=source["static"]
            self.direction=source["y_dir"]
            self.money=np.column_stack([source["cash_follow"],source["cash_invert"]])/self.meta.scale.to_numpy()[:,None]
        self.money=np.clip(self.money,-6,6).astype(np.float32)
        early=pd.read_parquet(BANK/"early_break.parquet",columns=["origin_id","fast_signal","fast_signal_mature_ns"])
        np.testing.assert_array_equal(early.origin_id,self.meta.origin_id)
        self.fast=early.fast_signal.to_numpy(np.float32)
        self.fast_maturity=early.fast_signal_mature_ns.to_numpy()
        self.channels=schema["channels"]
        self.static_names=schema["static_names"]
        self.g_idx=[self.channels.index(c) for c in GEOMETRY]
        self.e_idx=self.channels.index("log_contracts_per_dollar")
        self.s_idx=[i for i,c in enumerate(self.static_names) if c not in EXCLUDE and not c.startswith("o_")]
        self.s_effort=self.static_names.index("run_log_contracts_per_dollar")
        self.group=self.meta.groupby(["date","scale","family"],sort=False).ngroup().to_numpy()
        random=np.random.default_rng(281070).random(len(self.meta))
        self.rank=pd.Series(random).groupby(self.group,sort=False).rank(method="first").to_numpy(np.int32)
        self.price_names=[self.static_names[i] for i in self.s_idx]+[
            f"packet_{k+1}_{c}" for k in range(self.seq.shape[1]) for c in GEOMETRY]
        self.extra_names=[f"packet_{k+1}_log_contracts_per_dollar" for k in range(self.seq.shape[1])]+["run_log_contracts_per_dollar"]

    def inputs(self,index):
        seq=self.seq[index]
        geometry=seq[:,:,self.g_idx].reshape(len(index),-1)
        basic=np.column_stack([self.static[np.ix_(index,self.s_idx)],geometry]).astype(np.float32,copy=False)
        extra=np.column_stack([seq[:,:,self.e_idx],self.static[index,self.s_effort]])
        return basic,np.column_stack([basic,extra]).astype(np.float32,copy=False)

    def sample(self,fold):
        stop=fold["train_stop"]
        blocks=np.unique(self.group[:stop]).size
        quota=max(1,CAP//blocks)
        selected=np.flatnonzero(self.rank[:stop]<=quota)
        assert len(selected)<=CAP and selected[-1]<stop
        assert self.meta.label_available_ns.to_numpy()[selected].max()<self.meta.signal_ns.iat[fold["test_start_idx"]]
        assert self.fast_maturity[selected].max()<self.meta.signal_ns.iat[fold["test_start_idx"]]
        return selected,quota,blocks

    def weights(self,index):
        m=self.meta.iloc[index]
        group=m.groupby(["date","family","scale"],sort=False).origin_id.transform("size")
        v=1/group
        v=v/v.groupby(m.date).transform("sum")
        return (v/v.mean()).to_numpy()


def classifier(x,xt,y,weights):
    if np.unique(y).size==1:
        return np.full(len(xt),(y.sum()+1)/(len(y)+2)),None
    model=CatBoostClassifier(loss_function="Logloss",**CONFIG)
    model.fit(x,y,sample_weight=weights)
    return model.predict_proba(xt,thread_count=1)[:,1],model


def run_fold(b,fold):
    selected,quota,blocks=b.sample(fold)
    test=np.arange(fold["test_start_idx"],fold["test_stop"])
    tr0,tr1=b.inputs(selected);te0,te1=b.inputs(test)
    valid=[np.isfinite(t[selected]) for t in [b.fast,b.direction,b.money[:,0]]]
    weights=[b.weights(selected[keep]) for keep in valid]
    frames=[]
    for variant,tr,te in [("price",tr0,te0),("price_effort",tr1,te1)]:
        event,mb=classifier(tr[valid[0]],te,b.fast[selected][valid[0]],weights[0])
        direction,md=classifier(tr[valid[1]],te,b.direction[selected][valid[1]],weights[1])
        cash=CatBoostRegressor(loss_function="MultiRMSE",**CONFIG)
        cash.fit(tr[valid[2]],b.money[selected][valid[2]],sample_weight=weights[2])
        ev=cash.predict(te,thread_count=1)*b.meta.scale.to_numpy()[test,None]
        frames.append(pd.DataFrame(dict(origin_id=b.meta.origin_id.to_numpy()[test],fold_id=fold["fold_id"],
               variant=variant,p_fast=event,p_follow=direction,ev_follow=ev[:,0],ev_invert=ev[:,1])))
        if fold["fold_id"] in [0,43]:
            for head,model in [("fast",mb),("side",md),("cash",cash)]:
                if model is not None:model.save_model(str(HERE/"weekly"/f'{fold["test_start"]}_{variant}_{head}.cbm'))
    receipt=dict(fold_id=fold["fold_id"],test_start=fold["test_start"],n_history=fold["train_stop"],n_selected=len(selected),
                 past_day_families=blocks,quota=quota,break_known=int(valid[0].sum()),side_known=int(valid[1].sum()),
                 cash_known=int(valid[2].sum()),n_test=len(test),train_row_sha=hashlib.sha256(selected.tobytes()).hexdigest())
    return pd.concat(frames,ignore_index=True),receipt


def main():
    opt=argparse.ArgumentParser();opt.add_argument("--start",type=int,default=0);opt.add_argument("--stop",type=int,default=44)
    args=opt.parse_args()
    b=Bank();weekly=HERE/"weekly";weekly.mkdir(exist_ok=True)
    now=time.monotonic()
    with threadpool_limits(1):
        for w in b.folds[args.start:args.stop]:
            key=weekly/w["test_start"]
            if key.with_suffix(".parquet").exists() and key.with_suffix(".json").exists():
                continue
            out,summary=run_fold(b,w)
            stage=key.with_suffix(".part");out.to_parquet(stage,index=False);stage.replace(key.with_suffix(".parquet"))
            key.with_suffix(".json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
            print("effort",w["fold_id"]+1,"/44",summary["n_selected"],round(time.monotonic()-now,1),flush=True)
    if all((weekly/(w["test_start"]+".json")).exists() for w in b.folds):
        combined=pd.concat([pd.read_parquet(weekly/(w["test_start"]+".parquet")) for w in b.folds],ignore_index=True)
        checks=[json.loads((weekly/(w["test_start"]+".json")).read_text()) for w in b.folds]
        totals=combined.groupby("variant").origin_id.nunique()
        assert totals.eq(b.meta.fold_id.ge(0).sum()).all() and len(combined)==totals.sum()
        combined.to_parquet(HERE/"predictions.parquet",index=False)
        pd.DataFrame(checks).to_csv(HERE/"weekly_samples.csv",index=False)
    (HERE/"feature_names.json").write_text(json.dumps({"price":b.price_names,"additional":b.extra_names},indent=2),encoding="utf-8")


if __name__=="__main__":main()
