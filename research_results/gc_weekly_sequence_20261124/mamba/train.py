"""Causal weekly Mamba-2 training and chronological generation snapshots."""
import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import msvcrt
import os
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from mixer import MarketSSD, opt_groups, substitute_lstm

HERE = Path(__file__).resolve().parent
DATA = HERE.parent/"data"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 2183


@dataclass(frozen=True)
class Config:
    name: str
    with_risk: bool = True
    width: int = 24
    layers: int = 1
    dropout: float = .1
    lr: float = .001
    batch: int = 128
    schedule: str = "constant"
    regime: str = "rehearsal"
    grad: str = "shared"
    seed: int = SEED
    mixture: bool = False
    representation: str = "minutes"
    ssl: bool = False
    risk_form: str = "raw"
    d_state: int = 8
    backbone: str = "ssd"
    epoch_multiplier: int = 1
    race: bool = False


base = Config("core")
options = [base, replace(base,name="no_break",with_risk=False),
           replace(base,name="decay_cycle",schedule="cycle"),
           replace(base,name="two_layers",layers=2),
           replace(base,name="batch256",batch=256), replace(base,name="lr_low",lr=.0003),
           replace(base,name="lr_high",lr=.002),
           replace(base,name="dropout0",dropout=0),replace(base,name="dropout25",dropout=.25),
           replace(base,name="decay_calendar",schedule="calendar"),
           replace(base,name="lighter_aux",grad="lighter"),replace(base,name="direction_only",grad="direction"),
           replace(base,name="cash_heavier",grad="cash"),
           replace(base,name="recent_only",regime="recent"),
           replace(base,name="core_seed2",seed=7321),replace(base,name="no_break_seed2",with_risk=False,seed=7321),
           replace(base,name="mixture",mixture=True),
           replace(base,name="mixture_internal",mixture=True,with_risk=False),
           replace(base,name="fresh",regime="fresh")]
CONFIGS = {c.name:c for c in options}
# Separate representation cohort; do not silently alter the main candidate bank.
REPRESENTATIONS = {c.name:c for c in [replace(base,name="bricks",representation="bricks"),
        replace(base,name="hybrid",representation="hybrid"),replace(base,name="bricks_no_break",
        representation="bricks",with_risk=False),replace(base,name="hybrid_no_break",
        representation="hybrid",with_risk=False),replace(base,name="ssl",ssl=True),
        replace(base,name="mean_cycle_lr",lr=.0006),replace(base,name="break_rank",risk_form="rank"),
        replace(base,name="mixture_recal",mixture=True,risk_form="recal"),
        replace(base,name="state32",d_state=32),
        replace(base,name="wide48",width=48,d_state=32,layers=2,batch=256,dropout=.2),
        replace(base,name="matched_lstm",backbone="lstm"),
        replace(base,name="matched_lstm_seed2",backbone="lstm",seed=7321),
        replace(base,name="batch256_double",batch=256,epoch_multiplier=2),
        replace(base,name="race",race=True),replace(base,name="flat_break_source",risk_form="flat")]}


def stats(values, dims):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        q=np.nanquantile(values,[.25,.5,.75],axis=dims)
        fallback=np.nanstd(values,axis=dims)
    center=np.nan_to_num(q[1],nan=0.)
    spread=q[2]-q[0]
    scale=np.where(spread>.001,spread,np.where(fallback>.001,fallback,1.))
    return center.astype(np.float32),scale.astype(np.float32)


def normalized(values, center, scale):
    absent=~np.isfinite(values)
    norm=np.clip(np.nan_to_num((values-center)/scale,nan=0.,posinf=0.,neginf=0.),-8,8)
    return np.concatenate([norm,(~absent).astype(np.float32)],axis=-1).astype(np.float32)


def t32(value):
    return torch.as_tensor(value,device=DEVICE,dtype=torch.float32)


class Archive:
    def __init__(self):
        self.meta=pd.read_parquet(DATA/"meta.parquet").reset_index(drop=True)
        folds=json.loads((DATA/"folds.json").read_text(encoding="utf-8"))
        self.folds=folds if isinstance(folds,list) else folds["folds"]
        self.meta["date"]=self.meta.date.astype(str)
        self.inner_stop=int(np.flatnonzero(self.meta.date.ge("2025-10-27"))[0])
        initial=self.folds[0]["train_stop"]
        assert self.inner_stop<initial
        with np.load(DATA/"arrays.npz") as f:
            raw=f["seq"].astype(np.float32)
            valid=raw[...,-1]>.5
            raw=raw[...,:-1]
            raw[~valid]=np.nan
            static=f["static"].astype(np.float32)
            c,s=stats(raw[:self.inner_stop],(0,1))
            lc,ls=stats(static[:self.inner_stop],0)
            seq=normalized(raw,c,s)
            ages=np.broadcast_to(np.linspace(-1.,0.,seq.shape[1],dtype=np.float32)[None,:,None],(*seq.shape[:2],1))
            seq=np.concatenate([seq,valid[...,None].astype(np.float32),ages],axis=-1)
            self.seq=t32(seq)
            self.local=t32(normalized(static,lc,ls))
            np.savez(HERE/"normalization.npz",seq_center=c,seq_scale=s,local_center=lc,local_scale=ls,
                     cutoff=self.inner_stop)
            risk=f["p_break"].astype(np.float32)
            self.risk=t32(np.stack([np.nan_to_num((risk-.5)*2,nan=0),np.isfinite(risk)],axis=1))
            self.y_break=t32(f["y_break"].reshape(-1))
            self.y_reach=t32(f["y_reach"])
            self.y_dir=t32(f["y_dir"])
            assert all(np.isin(v[torch.isfinite(v)].unique().cpu().numpy(),[0,1]).all()
                       for v in (self.y_break,self.y_reach,self.y_dir))
            original=np.stack([f["cash_follow"],f["cash_invert"]],axis=1).reshape(len(self.meta),2)
            money=original/self.meta.scale.to_numpy()[:,None]
            target=np.concatenate([np.maximum(money,0),np.maximum(-money,0)],axis=1)
            self.y_cash=t32(np.minimum(target,12))
            assert np.array_equal(f["origin_id"].reshape(-1),self.meta.origin_id)
        self.origin_ids=self.meta.origin_id.to_numpy()
        self.scale=self.meta.scale.to_numpy()
        self.strata=pd.factorize(self.meta.date+"|"+self.meta.scale.astype(str)+"|"+self.meta.family.astype(str))[0]
        self.days=pd.factorize(self.meta.date)[0]
        self.digests=[]
        cumulative=hashlib.sha256()
        start=0
        for fold in self.folds:
            end=fold["test_stop"]
            cumulative.update(self.origin_ids[start:end].tobytes())
            for array in [self.seq,self.local,self.risk,self.y_break,self.y_reach,self.y_dir,self.y_cash]:
                cumulative.update(array[start:end].cpu().contiguous().numpy().tobytes())
            self.digests.append(cumulative.hexdigest())
            start=end

    def prepare_bricks(self):
        if hasattr(self,"bricks"):return
        source=HERE.parent/"path/bricks.npz"
        with np.load(source) as f:
            n=len(self.meta)
            np.testing.assert_array_equal(f["origin_id"][:n],self.origin_ids)
            raw=f["seq"][:n].astype(np.float32)
        support=raw[...,-1]>.5
        values=raw[...,:-1]
        values[~support]=np.nan
        c,s=stats(values[:self.inner_stop],(0,1))
        durations=np.where(support,np.expm1(values[...,1]),0.)
        # Brick at the last event is known on the decision clock. Earlier event ages
        # accumulate durations of later packets only; each duration is already observed.
        seconds=np.cumsum(durations[:,::-1],axis=1)[:,::-1]-durations
        age=-np.log1p(np.maximum(seconds,0))/np.log1p(3600.)
        seq=np.concatenate([normalized(values,c,s),support[...,None],age[...,None]],axis=2).astype(np.float32)
        self.bricks=t32(seq)
        assert torch.isfinite(self.bricks).all()
        np.savez(HERE/"brick_normalization.npz",center=c,scale=s,cutoff=self.inner_stop)

    def prepare_race(self):
        if hasattr(self,"race_y"):return
        race=pd.read_parquet(HERE.parent/"data/race_labels.parquet").set_index("origin_id")
        assert race.index.is_unique
        aligned=race.loc[self.origin_ids]
        y=aligned.race_class.to_numpy(dtype=int)
        assert np.isin(y,[-1,0,1,2,3,4,5]).all()
        first=self.meta.signal_ns.to_numpy()
        assert (aligned.race_maturity_ns.to_numpy()[y>=0]>=first[y>=0]).all()
        self.race_y=torch.as_tensor(y,device=DEVICE)

    def adapt_priors(self):
        if hasattr(self,"rank_risk"):return
        from sklearn.linear_model import LogisticRegression
        # Preceding four calendar weeks from each scoring week's Monday. Match the
        # originating base and require mature outcomes for empirical recalibration.
        dates=pd.to_datetime(self.meta.date)
        monday=(dates-pd.to_timedelta(dates.dt.dayofweek,unit="d"))
        prob=self.risk[:,0].cpu().numpy()*.5+.5
        support=self.risk[:,1].cpu().numpy()>.5
        prob=np.where(support,prob,np.nan)
        y=self.y_break.cpu().numpy()
        rank=np.full(len(y),np.nan,dtype=np.float32)
        recal=prob.copy()
        counts=[]
        for week,ix in self.meta.groupby(monday).groups.items():
            historical=(monday<week)&(monday>=week-pd.Timedelta(weeks=4))
            cutoff=self.meta.loc[ix,"signal_ns"].min()
            for (scale,family),g in self.meta.loc[ix].groupby(["scale","family"]):
                same=self.meta.scale.eq(scale)&self.meta.family.eq(family)
                known=support & historical & same & self.meta.label_available_ns.lt(cutoff) & np.isfinite(y)
                dest=g.index[support[g.index]]
                if not len(dest):continue
                past=prob[known]
                p=prob[dest]
                if len(past)>=40:
                    sample=np.sort(past)
                    rank[dest]=.5*(sample.searchsorted(p,side="right")+sample.searchsorted(p,side="left"))/len(sample)
                adequate=len(past)>=80 and np.bincount(y[known].astype(int),minlength=2).min()>=5
                if adequate:
                    f=lambda v:np.log(np.clip(v,1e-5,1-1e-5)/np.clip(1-v,1e-5,1))[:,None]
                    calibrator=LogisticRegression(C=.5,max_iter=100).fit(f(past),y[known])
                    recal[dest]=calibrator.predict_proba(f(p))[:,1]
                counts.append(dict(test_start=str(week.date()),scale=scale,family=family,n_scored=len(dest),
                                   calibration=int(known.sum()),fitted=bool(adequate)))
        def to_channel(p):
            return t32(np.stack([np.nan_to_num((p-.5)*2),np.isfinite(p)],axis=1))
        self.rank_risk=to_channel(rank)
        self.recal_risk=to_channel(recal)
        pd.DataFrame(counts).to_csv(HERE/"prior_windows.csv",index=False)
        pd.DataFrame(dict(origin_id=self.origin_ids,raw=prob,rank=rank,recal=recal)).to_parquet(
                HERE/"adapted_priors.parquet",index=False)

    def load_flat_prior(self):
        if hasattr(self,"flat_risk"):return
        archive=HERE.parent/"data/flat/break_flat.parquet"
        saved=pd.read_parquet(archive).set_index("origin_id")
        assert saved.index.is_unique and len(set(self.origin_ids)-set(saved.index))==0
        aligned=saved.loc[self.origin_ids]
        np.testing.assert_array_equal(aligned.fold_id,self.meta.fold_id)
        flat=aligned.p_flat.to_numpy(np.float32)
        original=self.risk.cpu().numpy()
        np.testing.assert_array_equal(np.isfinite(flat),original[:,1]>.5)
        np.testing.assert_allclose(aligned.p_balanced[original[:,1]>.5],
            (original[:,0][original[:,1]>.5]+1)/2,rtol=1e-5,atol=1e-7)
        assert np.isfinite(flat[self.meta.fold_id.ge(0)]).all()
        self.flat_risk=t32(np.stack([np.nan_to_num((flat-.5)*2),np.isfinite(flat)],axis=1))

    def view(self, ids, with_risk, representation="minutes",risk_form="raw"):
        if risk_form=="raw":channel=self.risk
        elif risk_form=="rank":channel=self.rank_risk
        elif risk_form=="flat":channel=self.flat_risk
        else:channel=self.recal_risk
        r=channel[ids]
        if representation=="bricks":seq=self.bricks[ids]
        elif representation=="hybrid":seq=(self.seq[ids],self.bricks[ids])
        else:seq=self.seq[ids]
        return seq,self.local[ids],r if with_risk else torch.zeros_like(r)

    def weights(self, ids):
        # Equal mass for a day and equal mass for each supported mechanism in that day.
        groups=self.strata[ids]
        dates=self.days[ids]
        count=np.bincount(groups)[groups]
        daily=np.unique(np.stack([dates,groups],axis=1),axis=0)
        groups_in_day=np.bincount(daily[:,0])[dates]
        w=1/(count*groups_in_day)
        return t32(w/w.mean())


def risk_loss(logits, target, weights):
    mask=torch.isfinite(target)
    safe=torch.nan_to_num(target)
    raw=F.binary_cross_entropy_with_logits(logits,safe,reduction="none")
    w=weights if target.ndim==1 else weights[:,None]
    return (raw*w*mask).sum(0)/((w*mask).sum(0).clamp_min(1e-7))


def training_loss(nn_outputs, data, ids, weights, mode):
    broke,reach,direction,cash=nn_outputs[:4]
    v=risk_loss(direction,data.y_dir[ids],weights)
    main=(v[0]+2*v[1]+v[2])/4
    if mode=="direction": return main
    aux={"shared":(.35,.35,.10),"lighter":(.10,.10,.025),"cash":(.35,.35,.45)}[mode]
    reach_loss=risk_loss(reach,data.y_reach[ids],weights).mean()
    break_loss=risk_loss(broke,data.y_break[ids],weights)
    actual=data.y_cash[ids]
    known=torch.isfinite(actual)
    cash_error=(cash-torch.nan_to_num(actual)).square()
    cash_loss=((cash_error*known*weights[:,None]).sum(0)/
               (known*weights[:,None]).sum(0).clamp_min(1e-7)).mean()
    marginal=main+aux[0]*reach_loss+aux[1]*break_loss+aux[2]*cash_loss
    if len(nn_outputs)==4:return marginal
    if isinstance(nn_outputs[4],dict):
        extra=nn_outputs[4]
        y=data.race_y[ids]
        known=y>=0
        loss=F.cross_entropy(extra["race"],y.clamp_min(0),reduction="none")
        race=(loss*weights*known).sum()/(weights*known).sum().clamp_min(1e-7)
        after=weights*y.eq(2)
        post_reach=risk_loss(extra["after"][:,0],data.y_reach[ids,1],after)
        post_dir=risk_loss(extra["after"][:,1],data.y_dir[ids,1],after)
        return marginal+.45*race+.2*post_reach+.2*post_dir
    if len(nn_outputs)==5:
        estimate=nn_outputs[-1]
        seq=data.seq[ids]
        cols=[0,1,5,4]
        # Targets are next already observed minute INSIDE the historical training context.
        actual=seq[:,1:,cols].clamp(-4,4)
        known=(seq[:,:-1,-2:-1]>.5)&(seq[:,1:,-2:-1]>.5)&(seq[:,1:,[8+i for i in cols]]>.5)
        local=F.smooth_l1_loss(estimate,actual,reduction="none")
        weighted=known*weights[:,None,None]
        cost=(local*weighted).sum((0,1))/weighted.sum((0,1)).clamp_min(1e-7)
        return marginal+.30*cost.mean()
    # Historical observed branch supervises two experts; no realized branch enters forward().
    expert_reach,expert_dir=nn_outputs[4:]
    for branch in [0,1]:
        branch_w=weights*data.y_break[ids].eq(branch)
        marginal=marginal+.15*risk_loss(expert_reach[:,branch],data.y_reach[ids],branch_w).mean()
        marginal=marginal+.25*risk_loss(expert_dir[:,branch],data.y_dir[ids],branch_w).mean()
    return marginal


def initialized(data, cfg):
    torch.manual_seed(cfg.seed)
    if cfg.representation!="minutes":data.prepare_bricks()
    if cfg.risk_form=="flat":data.load_flat_prior()
    elif cfg.risk_form!="raw":data.adapt_priors()
    if cfg.race:data.prepare_race()
    width=data.bricks.shape[-1] if cfg.representation=="bricks" else data.seq.shape[-1]
    m=MarketSSD(width,data.local.shape[-1],cfg.width,cfg.layers,cfg.dropout,d_state=cfg.d_state,mixture=cfg.mixture,
                other_width=data.bricks.shape[-1] if cfg.representation=="hybrid" else 0,ssl=cfg.ssl,race=cfg.race)
    if cfg.backbone=="lstm":substitute_lstm(m,cfg.width,cfg.seed)
    m=m.to(DEVICE)
    opt=torch.optim.AdamW(opt_groups(m),lr=cfg.lr)
    return m,opt


def weekly_sample(lo, hi, cfg, fold_num):
    recent=np.arange(lo,hi)
    if cfg.regime=="fresh" or lo==0:
        return np.arange(hi)
    if cfg.regime=="recent":return recent
    rng=np.random.default_rng(9033 + fold_num)
    replay=rng.choice(lo,size=min(lo,len(recent)),replace=False)
    return np.concatenate([recent,replay])


def weekly_weights(data,ids,old_stop,cfg):
    is_new=ids>=old_stop
    if cfg.regime!="rehearsal" or is_new.all() or not is_new.any():
        return data.weights(ids)
    # Equal mass to current-week and archive replay. Otherwise balancing EACH past day
    # against EACH current day would starve recent losses as the archive becomes long.
    result=torch.empty(len(ids),dtype=torch.float32,device=DEVICE)
    for part in [is_new,~is_new]:
        result[torch.as_tensor(part,device=DEVICE)]=data.weights(ids[part])*(len(ids)/(2*part.sum()))
    return result


def rate(cfg, fold, epoch, epochs):
    if cfg.schedule=="cycle" and epochs>1:
        return cfg.lr*(1-.8*epoch/(epochs-1))
    if cfg.schedule=="calendar":
        return cfg.lr*(.5 if fold>=12 else 1.)*(.5 if fold>=25 else 1.)
    return cfg.lr


def train_epoch(data, model, opt, indices, weights, cfg, fold, epoch, epochs):
    model.train()
    lr=rate(cfg,fold,epoch,epochs)
    for group in opt.param_groups:group["lr"]=lr
    shuffled=np.random.default_rng(889201+fold*31+epoch).permutation(len(indices))
    total=0.
    steps=0
    for beg in range(0,len(indices),cfg.batch):
        loc=shuffled[beg:beg+cfg.batch]
        ids=torch.as_tensor(indices[loc],device=DEVICE)
        w=weights[torch.as_tensor(loc,device=DEVICE)]
        out=model(*data.view(ids,cfg.with_risk,cfg.representation,cfg.risk_form))
        loss=training_loss(out,data,ids,w,cfg.grad)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        total+=float(loss.detach())*len(loc)
        steps+=1
    return dict(lr=lr,loss=total/len(indices),steps=steps,n=len(indices))


@torch.no_grad()
def predict(data,model,lo,hi,cfg):
    model.eval()
    parts=[]
    race_parts=[]
    for start in range(lo,hi,256):
        ids=torch.arange(start,min(hi,start+256),device=DEVICE)
        outputs=model(*data.view(ids,cfg.with_risk,cfg.representation,cfg.risk_form))
        br,re,dr,ca=outputs[:4]
        parts.append(torch.cat([br.sigmoid()[:,None],re.sigmoid(),dr.sigmoid(),ca],dim=1).cpu().numpy())
        if cfg.race:
            extra=outputs[4]
            probabilities=extra["race"].softmax(-1)
            post=extra["after"].sigmoid()
            first_touch=probabilities[:,0]+probabilities[:,1]+probabilities[:,3]+probabilities[:,4]
            all_touch=first_touch+probabilities[:,2]*post[:,0]
            favored=probabilities[:,0]+probabilities[:,3]+probabilities[:,2]*post[:,0]*post[:,1]
            race_parts.append(torch.cat([probabilities,post,all_touch[:,None],(favored/all_touch.clamp_min(1e-7))[:,None]],1).cpu().numpy())
    pred=np.concatenate(parts)
    known=data.scale[lo:hi]
    frame=pd.DataFrame(dict(origin_id=data.origin_ids[lo:hi],p_break=pred[:,0],
                       p_reach5=pred[:,1],p_reach=pred[:,2],p_reach30=pred[:,3],
                       p_follow5=pred[:,4],p_follow=pred[:,5],p_follow30=pred[:,6],
                       ev_follow=(pred[:,7]-pred[:,9])*known,ev_invert=(pred[:,8]-pred[:,10])*known))
    if cfg.grad=="direction":
        frame[["p_break","p_reach5","p_reach","p_reach30","ev_follow","ev_invert"]]=np.nan
    if cfg.race:
        keys=["race_follow_first","race_opp_first","race_flip_first","race_tie_follow","race_tie_opp","race_none",
              "reach_after_flip_first","follow_after_flip_first_touch","race_reach","race_follow"]
        frame[keys]=np.concatenate(race_parts)
        # Conservative fixed readout: abstain if flip strictly first or complete
        # no-event is more probable than either first-touch side considered separately.
        favored=frame.race_follow_first+frame.race_tie_follow
        opposed=frame.race_opp_first+frame.race_tie_opp
        indeterminate=frame.race_flip_first+frame.race_none
        frame["action_race_rule"]=np.where(indeterminate>=np.maximum(favored,opposed),0,
                                          np.where(favored>=opposed,1,-1)).astype(np.int8)
    return frame


def direction_loss(data,pred,lo,hi):
    y=data.y_dir[lo:hi,1].cpu().numpy()
    mask=np.isfinite(y)
    if not mask.any(): return np.nan
    p=np.clip(pred.p_follow.to_numpy()[mask],1e-7,1-1e-7)
    return float(-(y[mask]*np.log(p)+(1-y[mask])*np.log1p(-p)).mean())


def run(data,cfg,partial=False):
    output=HERE/"runs"/cfg.name
    output.mkdir(exist_ok=True,parents=True)
    fin=output/"predictions.parquet"
    if fin.exists():
        print("already complete",cfg.name,flush=True)
        return
    start_time=time.perf_counter()
    (output/"config.json").write_text(json.dumps(asdict(cfg),indent=2),encoding="utf-8")
    model,opt=initialized(data,cfg)
    checkpoint=output/"resume.pt"
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location="cpu",weights_only=False)
        prior_cfg=asdict(Config(**saved["config"]))
        assert saved["source"]==data.digests[saved["next"]-1] and prior_cfg==asdict(cfg)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        if DEVICE=="cuda":torch.cuda.set_rng_state(saved["cuda_rng"])
        last,next_gen=saved["last"],saved["next"]
    else:
        inner=[]
        ids=np.arange(data.inner_stop)
        w=data.weights(ids)
        initial_epochs=8*cfg.epoch_multiplier
        for epoch in range(initial_epochs):
            stat=train_epoch(data,model,opt,ids,w,cfg,0,epoch,initial_epochs)
            preds=predict(data,model,data.inner_stop,data.folds[0]["train_stop"],cfg)
            stat.update(epoch=epoch+1,inner_dir_ll=direction_loss(data,preds,data.inner_stop,data.folds[0]["train_stop"]))
            inner.append(stat)
        pd.DataFrame(inner).to_csv(output/"inner_october.csv",index=False)
        model,opt=initialized(data,cfg)
        last,next_gen=0,0
    for num,fold in enumerate(data.folds):
        if num<next_gen:continue
        steps=[]
        stop,lo,hi=(fold[k] for k in ("train_stop","test_start_idx","test_stop"))
        assert last<=stop<=lo<hi
        if cfg.regime=="fresh" and num:
            model,opt=initialized(data,cfg)
        ids=weekly_sample(last,stop,cfg,num)
        if len(ids):
            w=weekly_weights(data,ids,last,cfg)
            epochs=(8 if num==0 or cfg.regime=="fresh" else 3)*cfg.epoch_multiplier
            for e in range(epochs):
                stat=train_epoch(data,model,opt,ids,w,cfg,num,e,epochs)
                stat.update(generation=num,epoch=e+1,prior_stop=last,train_stop=stop,
                            test_start=fold["test_start"])
                steps.append(stat)
        pred=predict(data,model,lo,hi,cfg)
        pred["fold"]=str(fold["test_start"])[:10]
        pred["fold_id"]=fold["fold_id"]
        pred["variant"]="mamba_"+cfg.name
        pred.to_parquet(output/f"oof_{num:02d}.parquet",index=False)
        pd.DataFrame(steps).to_csv(output/f"epoch_{num:02d}.csv",index=False)
        torch.save(model.state_dict(),output/f"gen_{num:02d}.pt")
        last=stop
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                   cuda_rng=torch.cuda.get_rng_state() if DEVICE=="cuda" else None,
                   source=data.digests[num],config=asdict(cfg),last=last,next=num+1),output/"resume.tmp.pt")
        (output/"resume.tmp.pt").replace(checkpoint)
        if num%5==0:
            print(cfg.name,num,fold["test_start"],len(ids),round(time.perf_counter()-start_time,1),flush=True)
    rows=pd.concat([pd.read_parquet(p) for p in sorted(output.glob("oof_*.parquet"))],ignore_index=True)
    rows.to_parquet((output/"partial.parquet") if partial else fin,index=False)
    pd.concat([pd.read_csv(p) for p in sorted(output.glob("epoch_*.csv"))],ignore_index=True).to_csv(output/"generations.csv",index=False)
    print("partial" if partial else "completed",cfg.name,len(data.folds),round(time.perf_counter()-start_time,1),flush=True)


def merge():
    paths=sorted((HERE/"runs").glob("*/predictions.parquet"))
    if not paths:return
    parts=[pd.read_parquet(p) for p in paths]
    for g in list(parts):
        if g.variant.iat[0]=="mamba_race":
            parts.append(g.assign(variant="mamba_race_structural",p_follow=g.race_follow,p_reach=g.race_reach))
    rows=pd.concat(parts,ignore_index=True)
    out=HERE/f"predictions.{os.getpid()}.tmp.parquet"
    rows.to_parquet(out,index=False)
    out.replace(HERE/"predictions.parquet")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--variants",nargs="+",default=list(CONFIGS))
    parser.add_argument("--prefix",choices=["initial","interim","spring","summer"])
    parser.add_argument("--lane",choices=["primary","secondary"],default="primary")
    cli=parser.parse_args()
    torch.set_num_threads(2)
    if cli.prefix: DATA=DATA/cli.prefix
    # The last source arrives asynchronously. Its fit stays on the primary GPU
    # queue while the independent LSTM experiment uses the released secondary lane.
    lane = "primary" if cli.variants == ["flat_break_source"] else cli.lane
    lane_lock="device_lock" if lane=="primary" else "secondary_device_lock"
    with (HERE/lane_lock).open("a+b") as lock:
        if not lock.tell():lock.write(b"0");lock.flush()
        lock.seek(0)
        while True:
            try:
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
                break
            except OSError:
                time.sleep(2)
        data=Archive()
        for v in cli.variants:
            cfg=CONFIGS.get(v) or REPRESENTATIONS[v]
            # Per-candidate lock also protects a resumed scan if independent
            # compute lanes request a completed or recovering variant together.
            folder=HERE/"runs"/v
            folder.mkdir(parents=True,exist_ok=True)
            with (folder/"writer_lock").open("a+b") as writer:
                if not writer.tell():writer.write(b"0");writer.flush()
                writer.seek(0)
                while True:
                    try:
                        msvcrt.locking(writer.fileno(),msvcrt.LK_NBLCK,1)
                        break
                    except OSError:time.sleep(2)
                run(data,cfg,partial=bool(cli.prefix))
            if not cli.prefix:merge()
