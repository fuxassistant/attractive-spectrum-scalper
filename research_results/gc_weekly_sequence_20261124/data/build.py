"""Causal native-minute sequences and expanding, whole-week cross-fitted reversal probabilities."""
from pathlib import Path
import hashlib
import importlib.util
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent.parent
OLD = ARCHIVE / "gc_session_trend_20261124"
LABELS = ARCHIVE / "gc_break_risk_20261124/data/paths.parquet"
MIN = 60_000_000_000
NS = 1_000_000_000
STEPS = 60
HORIZONS = [5, 15, 30]
CHANNELS = ["move", "range", "close_loc", "log_volume", "log_contracts_per_dollar",
            "aggressor", "vwap_dist", "log_effort_per_range", "mask"]
DESCRIPTIONS = [
    "signal side times (min close - open) divided by brick size",
    "minute high minus low divided by brick size",
    "signal side times (2*(close-low)/(high-low)-1); flat range gives 0",
    "log1p(sum executed contracts in minute)",
    "log1p(contracts / abs(close-open) in USD per oz); missing for zero move",
    "signal side times (buyer minus seller initiated contracts) / all executed contracts",
    "signal side times (minute close - trade VWAP in this minute)/brick size",
    "log1p(contracts / minute high-low in USD per oz); missing for zero range",
    "observed, complete, contiguous, same quote segment and contract minute",
]
spec = importlib.util.spec_from_file_location("prior_gc_model", OLD/"model/train.py")
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def divide(a,b):
    return np.divide(a,b, where=b>0, out=np.full(np.broadcast_shapes(np.shape(a),np.shape(b)),np.nan))


def sequences(rows, minutes):
    data=np.full((len(rows),STEPS,len(CHANNELS)),np.nan,np.float32)
    data[:,:,-1]=0.
    audit=pd.DataFrame(index=rows.index, columns=["available_history_minutes","last_minute_end_ns",
                        "last_minute_available_ns","physical_age_s","publication_age_s"])
    for utc, g in rows.groupby("utc_date",sort=False):
        m=minutes[minutes.utc_date.eq(utc)].sort_values("t_ns")
        assert g.symbol.nunique()==1 and m.symbol.nunique()==1 and g.symbol.iat[0]==m.symbol.iat[0]
        t=m.t_ns.to_numpy(); av=m.available_ns.to_numpy(); epoch=m.epoch.to_numpy(); valid=m.valid.to_numpy()
        assert (np.diff(t)>0).all() and (np.diff(av)>=0).all() and (av>=t).all()
        run=np.r_[True,(np.diff(t)!=MIN)|(np.diff(epoch)!=0)|~valid[1:]|~valid[:-1]].cumsum()
        at=g.signal_ns.to_numpy()
        anchor=av.searchsorted(at,side="right")-1
        last=anchor.clip(min=0)
        eligible=(anchor>=0)&valid[last]&(epoch[last]==g.epoch.to_numpy())&(at-t[last]<=75*NS)
        eligible &= at>=m.selector_ns.iat[0]
        ix=anchor[:,None]-np.arange(STEPS-1,-1,-1)[None,:]; s=ix.clip(min=0)
        mask=eligible[:,None]&(ix>=0)&(run[s]==run[last,None])&(t[s]-MIN>=g.segment_start.to_numpy()[:,None])
        assert not np.any(mask & (av[s]>at[:,None]))
        assert not np.any(mask & (~valid[s] | (epoch[s]!=g.epoch.to_numpy()[:,None])))
        assert np.all(np.diff(mask.astype(int),axis=1)>=0)
        side=g.side.to_numpy()[:,None]; step=g.scale.to_numpy()[:,None]
        o=m.o.to_numpy(); c=m.c.to_numpy(); h=m.h.to_numpy(); l=m.l.to_numpy()
        qty=m.qty.to_numpy(); flow=m.imb.to_numpy(); pv=m.turnover.to_numpy()
        dx=c-o; width=h-l; vwap=divide(pv,qty)
        loc=np.where(width>0,2*divide(c-l,width)-1,0.)
        values=[side*dx[s]/step,width[s]/step,side*loc[s],np.log1p(qty)[s],
                np.log1p(divide(qty,np.abs(dx)))[s],side*divide(flow,qty)[s],
                side*(c-vwap)[s]/step,np.log1p(divide(qty,width))[s]]
        for j,val in enumerate(values):
            data[g.index,:,j]=np.where(mask,val,np.nan)
        data[g.index,:,-1]=mask
        audit.loc[g.index,"available_history_minutes"]=mask.sum(axis=1)
        active=mask[:,-1]
        audit.loc[g.index,"last_minute_end_ns"]=np.where(active,t[last],-1)
        audit.loc[g.index,"last_minute_available_ns"]=np.where(active,av[last],-1)
        audit.loc[g.index,"physical_age_s"]=np.where(active,(at-t[last])/NS,np.nan)
        audit.loc[g.index,"publication_age_s"]=np.where(active,(at-av[last])/NS,np.nan)
    return data,audit.astype({"available_history_minutes":"int16","last_minute_end_ns":"int64",
                              "last_minute_available_ns":"int64","physical_age_s":"float32","publication_age_s":"float32"})


def build_frame():
    opportunities=prior.read_data()
    opportunities=opportunities[opportunities.fixed_slot].copy()
    path=pd.read_parquet(LABELS)
    rows=opportunities.merge(path,on=prior.KEYS+["origin_id","utc_date","segment_start","epoch","entry_ns"],
                            validate="one_to_one").sort_values(["signal_ns","origin_id"]).reset_index(drop=True)
    assert len(rows)==len(path)==len(opportunities)
    session=pd.read_parquet(OLD/"features/features.parquet",columns=["origin_id","session_bucket"])
    rows=rows.merge(session,on="origin_id",validate="one_to_one",sort=False)
    assert rows.date.is_monotonic_increasing and rows.origin_id.is_unique
    np.testing.assert_allclose(rows.net_base,rows.follow,equal_nan=True)
    fields=prior.field_groups(rows)[0]
    assert len(fields["C"])==65 and len(fields["CT"])==205
    return rows,fields


def targets(d):
    reached=np.full((len(d),len(HORIZONS)),np.nan,np.float32)
    direction=np.full_like(reached,np.nan)
    for i,h in enumerate(HORIZONS):
        first=d[f"first_{h}"]
        hit=first.isin(["up","down"])
        no=first.eq("none")
        assert d.loc[no,f"complete_{h}"].all()
        reached[hit,i]=1.; reached[no,i]=0.
        direction[hit,i]=((first.eq("up") & d.side.eq(1)) | (first.eq("down") & d.side.eq(-1)))[hit]
    invert=np.where(d.side.eq(1),d.short,d.long)
    np.testing.assert_allclose(np.where(d.side.eq(1),d.long,d.short),d.follow,equal_nan=True)
    return dict(origin_id=d.origin_id.to_numpy(np.int64),y_reach=reached,y_dir=direction,
                y_break=prior.targets(d).astype("float32"),
                cash_follow=d.follow.to_numpy("float32"),cash_invert=invert.astype("float32"))


def make_folds(d):
    first=pd.Timestamp(d.date.min())
    forecast_start=first+pd.offsets.MonthBegin(1)
    clock=d.signal_ns.to_numpy()
    max_maturity=d[["label_available_ns",*[f"maturity_{h}_ns" for h in HORIZONS]]].max(axis=1).to_numpy(np.int64)
    fold_ids=np.full(len(d),-1,dtype=int)
    folds=[]; all_blocks=[]
    dates=pd.to_datetime(d.date)
    for monday, group in d.groupby(dates-pd.to_timedelta(dates.dt.weekday,unit="d"),sort=True):
        start=int(group.index[0]); end=int(group.index[-1])+1
        assert np.array_equal(group.index,np.arange(start,end))
        freeze=int(clock[start])-31*MIN
        train_stop=int(clock.searchsorted(freeze,"right"))
        if train_stop: assert max_maturity[:train_stop].max()<clock[start]
        primary=monday>=forecast_start
        fold_id=len(folds) if primary else -1
        week=dict(fold_id=fold_id,test_start=str(monday.date()),test_end=str((monday+pd.Timedelta(days=6)).date()),
                  train_end_ns=freeze,train_stop=train_stop,test_start_idx=start,test_stop=end,
                  observed_start=d.date.iat[start],observed_end=d.date.iat[end-1],
                  train_dates=int(d.iloc[:train_stop].date.nunique()),test_dates=int(group.date.nunique()),
                  n_train=train_stop,n_test=end-start)
        all_blocks.append(week)
        if primary:
            fold_ids[start:end]=fold_id
            folds.append(week)
    assert d[fold_ids==-1].date.max()=="2025-10-31"
    assert folds[-1]["test_stop"]==len(d)
    return folds,all_blocks,fold_ids


def generate_break(rows,cols,break_y,all_blocks):
    x=rows[cols].to_numpy(np.float32)
    numbers=np.arange(len(x)); p=np.full(len(x),np.nan,np.float32)
    settings=dict(prior.SETTINGS)
    receipts=[]
    dest=HERE/"break_models"
    dest.mkdir(exist_ok=True)
    def one(week):
        start,stop=week["test_start_idx"],week["test_stop"]
        train=(numbers<week["train_stop"]) & np.isfinite(break_y)
        name=week["test_start"]
        record=dict(**week,train_known=int(train.sum()),first_train_label_ns=-1,max_train_label_ns=-1)
        if train.sum()<100 or np.unique(break_y[train]).size<2:
            return start,stop,None,dict(**record,scored=0)
        record["first_train_label_ns"]=int(rows.loc[train,"label_available_ns"].min())
        record["max_train_label_ns"]=int(rows.loc[train,"label_available_ns"].max())
        assert record["max_train_label_ns"]<rows.signal_ns.iat[start]
        w=prior.sample_weights(rows[train])
        model=HistGradientBoostingClassifier(**settings)
        model.fit(x[train],break_y[train],sample_weight=w)
        predicted=model.predict_proba(x[start:stop])[:,1].astype(np.float32)
        staged=dest/(name+".part")
        joblib.dump(model,staged,compress=2)
        staged.replace(dest/(name+".joblib"))
        y=break_y[start:stop]; known=np.isfinite(y)
        record.update(scored=stop-start,known=int(known.sum()),p_mean=float(predicted.mean()),
                      observed=float(y[known].mean()),brier=float(brier_score_loss(y[known],predicted[known])),
                      auc=float(roc_auc_score(y[known],predicted[known])) if np.unique(y[known]).size==2 else None)
        return start,stop,predicted,record
    # HGB OpenMP limits are per calling thread on Windows. Train in the main thread.
    with threadpool_limits(limits=2):
        for idx,w in enumerate(all_blocks):
            a,b,score,r=one(w)
            if score is not None: p[a:b]=score
            receipts.append(r)
            if (idx+1)%5==0: print("OOF break complete",idx+1,"/",len(all_blocks),flush=True)
    return p,receipts,settings


def dump(name,data):
    (HERE/name).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")


def main():
    start=time.monotonic()
    rows,groups=build_frame()
    folds,weeks,fold_id=make_folds(rows)
    dump("folds.json",folds)
    minutes_path=OLD/"features/minutes.parquet"
    minutes=pd.read_parquet(minutes_path)
    seq,audit=sequences(rows,minutes)
    arrays=targets(rows)
    arrays.update(seq=seq,static=rows[groups["C"]].to_numpy(np.float32))
    keep=["origin_id","date","utc_date","signal_ns","symbol","epoch","segment_start","side","family",
          "scale","session_bucket","entry_ns","exit_ns","exit_reason","label_available_ns","x_spread",
          "mid","long","short","follow","path_class30",*[f"maturity_{h}_ns" for h in HORIZONS]]
    meta=pd.concat([rows[keep].copy(),audit],axis=1)
    meta["fold_id"]=fold_id
    meta.to_parquet(HERE/"meta.parquet",index=False)
    manifest=dict(static_names=groups["C"],seq_names=CHANNELS,seq_descriptions=DESCRIPTIONS,
                  seq_shape=list(seq.shape),static_shape=list(arrays["static"].shape),horizons=HORIZONS,
                  source_files={str(p.resolve()):sha(p) for p in [minutes_path,OLD/"features/sources.json",
                         OLD/"features/features.parquet",OLD/"data/opportunities.parquet",LABELS]},
                  visibility="Ordered exact closed minutes (native minute_end-60s,minute_end], "
                  "published by native available_ns, most recent end age <=75s, coverage>=.98, "
                  "all minute starts >= origin physical segment_start, no symbol/UTC source/run "
                  "or epoch joins. Raw features contain NaN for unobserved channel, mask binary "
                  "for supported minute. x/o/c static columns published before signal; dates, "
                  "future labels, end-of-segment fields and native money excluded from X.",
                  embargo_minutes=31,fee_roundtrip=0,latency_ns_per_side=100000000,
                  source_capture_index=str((OLD/"features/sources.json").resolve()),
                  break_features=groups["CT"],direction_semantics="1 means first ±4 midpoint hit "
                  "was in mechanical side, 0 means opposite, NaN means censored or neither hit. "
                  "y_reach 0 only for fully observed timeout. cash_invert is contemporaneous "
                  "opposite executable trade to SAME mechanical exit, including real spread.",
                  row_order=["signal_ns","origin_id"],weekly_slices="[0,train_stop), [test_start_idx,test_stop)",
                  fold_train_sample="expanding all original rows; apply finite mask separately per target",
                  p_break="weekly out-of-time forecast using past-known native mechanical reverse/timer exits. "
                  "October warmup scored in previous-closed-week increments after initial 3-day block. "
                  "The weekly predictor stays fixed through each scored calendar week.")
    dump("schema.json",manifest)
    print("static and labels ready:",len(rows),len(folds),flush=True)
    p,receipts,settings=generate_break(rows,groups["CT"],arrays["y_break"],weeks)
    arrays["p_break"]=p
    tmp=HERE/"tmp_arrays.npz"
    np.savez(tmp,**arrays)
    tmp.replace(HERE/"arrays.npz")
    pd.DataFrame(receipts).to_csv(HERE/"break_oof_weeks.csv",index=False)
    manifest["break_settings"]=settings
    dump("schema.json",manifest)
    print("finished seconds",round(time.monotonic()-start,1), "oof",np.isfinite(p).sum(),flush=True)


if __name__=="__main__": main()
