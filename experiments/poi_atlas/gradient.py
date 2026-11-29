"""Reproduce the archived GRU training and record its actual gradients and optimizer updates."""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from experiments.poi_range_ssl.data import CHANNELS, CONTEXT, OUT as SOURCE
from experiments.poi_range_ssl.learn import (SEEDS, Predictor, masked_loss, monotone_excursion,
                                            predict, scaling, transform)


OUT = Path("research_results/poi_atlas/gradient")
HEADS = ["endpoint", "visited_up", "visited_down", "expansion", "large_move", "compression", "rotation"]
SEQ = CHANNELS + ["mask_" + k for k in CHANNELS]
CTX = CONTEXT + ["mask_" + k for k in CONTEXT]


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pieces(net, seq, levels, ctx, states):
    left, right = net(seq, ctx)
    losses = [masked_loss(z, levels[:, :, k]) for k, z in enumerate(left)]
    total = sum(losses)/len(losses)
    if states is not None:
        state_loss = [masked_loss(z, states[:, k]) for k, z in enumerate(right)]
        total = total*.4 + sum(state_loss)/len(state_loss)
        losses.extend(state_loss)
    return total, losses, list(left)+list(right)


def vector(params):
    return torch.cat([p.detach().flatten() for p in params])


def cosine(a, b):
    return (a*b).sum()/(a.norm()*b.norm()).clamp_min(1.e-25)


def replay(net, train_x, train_y, indices, epochs, shuffle_seed, ctx, state, val, name, seed, tables):
    """Match the original loss expression, mini-batches, optimizer and clipping."""
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=.0025, weight_decay=.002)
    batch = 256 if ctx is None else 96
    batch_rng = np.random.default_rng(shuffle_seed)
    ntask = 3 if ctx is None else 7
    head_weights = ([1/3]*3) if ctx is None else ([.4/3]*3+[.25]*4)
    net.train()
    for epoch in range(1, epochs+1):
        base = dict(seed=seed,stage=name,epoch=epoch)
        order = batch_rng.permutation(indices)
        stats = []
        sensitivity = {}
        abs_time = None
        weight_steps=[]
        for off in range(0, len(order), batch):
            ids = order[off:off+batch]
            sx = train_x[ids].detach().requires_grad_(True)
            cx = None if ctx is None else ctx[ids].detach().requires_grad_(True)
            ey = None if state is None else state[ids]
            objective, per_head, _ = pieces(net,sx,train_y[ids],cx,ey)
            opt.zero_grad()
            if name=="ssl" or (off == 0 and name!="frozen"):
                head_grad = [vector(torch.autograd.grad(loss*weight, tuple(net.encoder.parameters()),
                                    retain_graph=True)) for loss,weight in zip(per_head,head_weights)]
                for j,k in itertools.combinations(range(ntask),2):
                    tables["conflicts"].append(dict(**base,batch=off//batch+1,left=HEADS[j],right=HEADS[k],
                        cosine=float(cosine(head_grad[j],head_grad[k]))))
                for task, g in zip(HEADS,head_grad):
                    tables["components"].append(dict(**base,batch=off//batch+1,task=task,norm=float(g.norm())))
            objective.backward()
            active = [p for p in params if p.grad is not None]
            grad = vector([p.grad for p in active])
            start = vector(active)
            tracked=[net.encoder.weight_ih_l0, net.state[0].weight]
            original=[w.detach().clone() for w in tracked]
            # Clone before clipping because clip_grad_norm_ operates in place.
            raw_grads=[w.grad.detach().clone() if w.grad is not None else torch.zeros_like(w) for w in tracked]
            n = nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
            by_channel=[]
            for block,(w,old,raw) in enumerate(zip(tracked,original,raw_grads)):
                first=0 if block==0 else net.encoder.hidden_size
                raw=raw[:,first:]
                delta=w.detach()[:,first:]-old[:,first:]
                by_channel.append(torch.stack([raw.norm(dim=0),delta.norm(dim=0),
                    (-raw*delta).sum(dim=0)/(raw.norm(dim=0)*delta.norm(dim=0)).clamp_min(1.e-25)]))
            weight_steps.append(torch.cat(by_channel,dim=1))
            change = vector(active)-start
            stats.append(torch.stack([n.detach(),change.norm(),cosine(-grad,change),
                                      objective.detach(),*[z.detach() for z in per_head]]))
            for key, source in (("seq",sx),("ctx",cx)):
                if source is None:
                    continue
                # Per-minibatch objective already averages over valid labels.
                # Multiplication by minibatch size removes its nominal sample-count scale.
                g = source.grad.detach()*len(ids)
                reduction = tuple(range(g.ndim-1))
                contribution = torch.stack([g.abs().sum(reduction),g.sum(reduction)])
                if key not in sensitivity:
                    sensitivity[key] = torch.zeros_like(contribution)
                sensitivity[key] += contribution
                if key=="seq":
                    temporal = g.abs().sum((0,2))
                    abs_time = temporal if abs_time is None else abs_time+temporal
        all_steps = torch.stack(stats).cpu().numpy()
        for batch_id, row in enumerate(all_steps):
            tables["steps"].append(dict(**base,batch=batch_id+1,norm=row[0],step_norm=row[1],
                alignment=row[2],loss=row[3]))
        xv,yv,cv,ev = val
        with torch.no_grad():
            vloss, vheads, _ = pieces(net,xv,yv,None if ctx is None else cv,None if ctx is None else ev)
        tables["epochs"].append(dict(**base,batches=len(all_steps),norm=np.median(all_steps[:,0]),
            clipped=np.sum(all_steps[:,0]>2),step_norm=np.median(all_steps[:,1]),
            alignment=np.median(all_steps[:,2]),train_loss=all_steps[:,3].mean(),probe_loss=vloss.item()))
        for j,(task,vl) in enumerate(zip(HEADS,vheads)):
            tables["losses"].append(dict(**base,head=task,train_ce=all_steps[:,4+j].mean(),probe_ce=vl.item()))
        for key, arr in sensitivity.items():
            g=arr.cpu().numpy() / (len(order)*(30 if key=="seq" else 1))
            for j,feature in enumerate(SEQ if key=="seq" else CTX):
                tables["sensitivity"].append(dict(**base,part=key,feature=feature,mean_abs=g[0,j],mean_signed=g[1,j]))
        temporal=abs_time.cpu().numpy()
        for k, fraction in enumerate(temporal/temporal.sum()):
            tables["time"].append(dict(**base,packet=k+1,fraction=fraction))
        arr=torch.stack(weight_steps).cpu().numpy()
        for k,feat in enumerate(SEQ+CTX):
            valid=(arr[:,0,k]>0)&(arr[:,1,k]>0)
            tables["input_weights"].append(dict(**base,part="seq" if k<len(SEQ) else "ctx",feature=feat,
                param_grad_norm_mean=arr[:,0,k].mean(),param_step_norm_mean=arr[:,1,k].mean(),
                alignment_on_nonzero=arr[valid,2,k].mean() if valid.any() else np.nan,
                batches_nonzero=int(valid.sum())))


def probe_heads(net,val,meta,seed,tables):
    sx,y,ctx,ev=val
    sx=sx.detach().requires_grad_(True)
    ctx=ctx.detach().requires_grad_(True)
    _,losses,logits=pieces(net,sx,y,ctx,ev)
    for j,(name,loss,z) in enumerate(zip(HEADS,losses,logits)):
        w=.4/3 if j<3 else .25
        parts=torch.autograd.grad(loss*w,(sx,ctx),allow_unused=True,retain_graph=True)
        for part,features,g in zip(("seq","ctx"),(SEQ,CTX),parts):
            if g is None:
                continue
            a=g.detach().cpu().numpy()*len(meta)
            axes=tuple(range(a.ndim-1))
            for k,(mag,sign) in enumerate(zip(np.mean(np.abs(a),axis=axes),a.mean(axis=axes))):
                tables["probe_sensitivity"].append(dict(seed=seed,head=name,part=part,feature=features[k],
                                                       mean_abs=mag,mean_signed=sign))
        gold=y[:,:,j] if j<3 else ev[:,j-3]
        prob=z.detach().softmax(-1)
        nvalid=(gold>=0).sum().item()
        # CE identity vs actual autograd through the same masked target and task mixing.
        analytic=prob.clone()
        analytic.scatter_add_(-1,gold.clamp_min(0).unsqueeze(-1),-torch.ones_like(gold,dtype=z.dtype).unsqueeze(-1))
        analytic*=((gold>=0)*w/max(1,nvalid)).unsqueeze(-1)
        actual=torch.autograd.grad(loss*w,z,retain_graph=True)[0]
        np.testing.assert_allclose(actual.detach().cpu().numpy(),analytic.cpu().numpy(),atol=2.e-9,rtol=2.e-5)
        for h,minutes in (enumerate((1,5,15,30,60,90)) if j<3 else [(None,0)]):
            label=(gold if h is None else gold[:,h]).cpu().numpy()
            p=(prob if h is None else prob[:,h]).cpu().numpy()
            ok=label>=0
            ii=np.flatnonzero(ok)
            true=p[ii,label[ii]]
            for i,py in zip(ii,true):
                tables["examples"].append(dict(seed=seed,head=name,minutes=minutes,episode_id=meta.episode_id.iat[i],
                    cls=int(label[i]),argmax=int(p[i].argmax()),p_true=py,ce=-np.log(py),
                    correct_logit_grad=(py-1)*w/nvalid,unit_deficit=1-py))


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    manifest=json.loads((SOURCE/"learning.json").read_text())
    hashes={k:file_sha(SOURCE/k) for k in manifest["input_sha256"]}
    assert hashes==manifest["input_sha256"]
    torch.set_num_threads(3)
    device="cuda" if torch.cuda.is_available() else "cpu"
    def tensor(a):
        return torch.from_numpy(a).to(device)
    meta=pd.read_parquet(SOURCE/"origins.parquet")
    ix=np.flatnonzero(meta.date.between("2026-07-06","2026-08-30"))
    tr=np.flatnonzero(meta.split.eq("train"))
    fut=np.flatnonzero(meta.split.ne("train"))
    select=np.isin(fut,ix)
    actual_meta=meta.iloc[ix].reset_index(drop=True)
    assert (actual_meta.split=="test").all() and meta.iloc[tr].date.max()<"2026-04-01"
    pre=np.load(SOURCE/"pretrain.npz"); mainset=np.load(SOURCE/"visits.npz")
    raw=meta[CONTEXT].to_numpy(dtype="float32");xp=pre["X"]
    assert max(pre["day"])<"2026-04-01" and np.array_equal(mainset["day"],meta.date)
    scale, cscale=scaling(xp[::4]),scaling(raw[tr])
    archive=np.load(SOURCE/"scaling.npz")
    for key,a in zip(("sequence_center","sequence_scale","ctx_center","ctx_scale"),[*scale,*cscale]):
        np.testing.assert_array_equal(archive[key],a)
    X,Y,C,E=(tensor(a) for a in (transform(mainset["X"],scale),mainset["levels"].astype("int64"),
                           transform(raw,cscale),mainset["events"].astype("int64")))
    Xp,Yp=tensor(transform(xp,scale)),tensor(pre["levels"].astype("int64"))
    val=X[ix],Y[ix],C[ix],E[ix]
    tables={s:[] for s in ("epochs","steps","losses","conflicts","components","time","sensitivity","input_weights","probe_sensitivity","examples")}
    reference=torch.load(SOURCE/"weights.pt",map_location="cpu",weights_only=True)
    saved=np.load(SOURCE/"probabilities.npz")
    checks=[]
    for seed in SEEDS:
        for stage in ("pre","scratch","ssl","frozen"):
            torch.manual_seed(seed if stage=="pre" else seed+1)
            net=Predictor(X.shape[-1],C.shape[-1]).to(device)
            if stage in ("ssl","frozen"):
                net.encoder.load_state_dict(transfer)
            if stage=="frozen":
                net.encoder.requires_grad_(False)
            if stage=="pre":
                replay(net,Xp,Yp,np.arange(len(xp)),6,seed,None,None,val,stage,seed,tables)
                transfer={k:v.clone() for k,v in net.encoder.state_dict().items()}
            else:
                replay(net,X,Y,tr,8,seed+2,C,E,val,stage,seed,tables)
            ref=reference[f"{stage}_{seed}"]
            diff=max((v.cpu()-ref[k]).abs().max().item() for k,v in net.state_dict().items())
            if stage=="ssl":
                net.train()
                probe_heads(net,val,actual_meta,seed,tables)
            levels,states=predict(net,val[0],None if stage=="pre" else val[2])
            error=0.
            for k,a in enumerate(levels):
                out=a if k==0 else monotone_excursion(a,levels[0],k==1)
                error=max(error,float(np.max(np.abs(out-saved[f"{stage}_{seed}_L{k}"][select]))))
            for k,a in enumerate(states):
                error=max(error,float(np.max(np.abs(a-saved[f"{stage}_{seed}_E{k}"][select]))))
            checks.append(dict(stage=stage,seed=seed,param_max_abs=diff,prob_max_abs=error))
            print(checks[-1],flush=True)
    for name,rows in tables.items():
        df=pd.DataFrame(rows)
        if name=="examples": df.to_parquet(OUT/"examples.parquet",index=False)
        else: df.to_csv(OUT/f"{name}.csv",index=False)
    audit=dict(device=device,hardware=torch.cuda.get_device_name() if device=="cuda" else "CPU",
        torch=torch.__version__,hashes=hashes,archived_weights_sha256=file_sha(SOURCE/"weights.pt"),
        normalization_exact=True,train_dates=[meta.date.iloc[tr].min(),meta.date.iloc[tr].max()],
        probe_rows=len(ix),probe_days=actual_meta.date.nunique(),weeks=8,
        checkpoint_comparisons=checks)
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2),encoding="utf8")
    assert max(x["param_max_abs"] for x in checks)<1.e-4
    assert max(x["prob_max_abs"] for x in checks)<1.e-4


if __name__=="__main__":
    main()
