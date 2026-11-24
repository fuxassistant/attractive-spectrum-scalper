"""Freeze FQI policies, seal actions at every causally reached state, then replay actual account paths."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from . import inposition_learn as rl, inposition_graph as env
from .build import write_json
from experiments.amplitude_oracle_v1.run import sha256


def freeze(train,search,out):
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for f in sorted(search.glob("trial_*.parquet")):
        spec=rl.strategy_menu()[int(f.stem[-3:])]
        for (it,margin),g in pd.read_parquet(f).groupby(["iteration","margin"]):
            delta=g.delta.to_numpy(float)
            rows.append(dict(**spec,iteration=int(it),margin=float(margin),
                score=float(delta.mean()-delta.std(ddof=1)/np.sqrt(len(delta))),delta=delta.sum(),changed=int(g.changed.sum())))
    rank=pd.DataFrame(rows).sort_values(["score","trial","iteration","margin"],ascending=[False,True,True,False])
    rank.to_csv(out/"ranking.csv",index=False)
    ranked={k:g.iloc[0].to_dict() for k,g in rank.groupby("mode")}
    primary=rank.iloc[0].to_dict();ranked["candidate"]=primary
    for k in ["raw","shaped"]:
        if k not in ranked:raise ValueError("No comparison of raw and potential learning")
    match=rank[(rank.trees==primary["trees"])&(rank.budget==primary["budget"])&(rank["iteration"]==primary["iteration"])&
               (rank.margin==primary["margin"])]
    for k,g in match.groupby("mode"):ranked["matched_"+k]=g.iloc[0].to_dict()
    also={k:{"trial":int(v["trial"]),"iteration":int(v["iteration"]),"margin":float(v["margin"])} for k,v in ranked.items()}
    cfg=dict(source=sha256(Path(__file__)),model_source=sha256(Path(rl.__file__)),training=sha256(train/"complete.json"),
             search=sha256(search/"protocol.json"),rank=sha256(out/"ranking.csv"),choices=also,active=bool(primary["score"]>0))
    write_json(out/"frozen.json",cfg)


def fit(train,out):
    cfg=json.loads((out/"frozen.json").read_text())
    if cfg["training"]!=sha256(train/"complete.json") or cfg["model_source"]!=sha256(Path(rl.__file__)):
        raise ValueError("Frozen training or source changed")
    data=rl.load(train);items={}
    for v in cfg["choices"].values():
        items.setdefault(v["trial"],set()).add(v["iteration"])
    manifest={}
    for trial,iterations in items.items():
        spec=rl.strategy_menu()[trial]
        for step,m in rl.fits(data,spec,limit=max(iterations)):
            if step in iterations:
                dest=out/f"model_{trial:03d}_{step:02d}.joblib";joblib.dump(m,dest,compress=3)
                manifest[dest.name]=sha256(dest)
    write_json(out/"fitted.json",dict(freeze=sha256(out/"frozen.json"),models=manifest))


def seal(test,out):
    if (out/"seal.json").exists():raise FileExistsError("Already sealed")
    cfg=json.loads((out/"frozen.json").read_text())
    fit=json.loads((out/"fitted.json").read_text())
    g=rl.load(test,decisions_only=True)
    if min(g.positions.date)<"2026-03-01" or max(g.positions.date)>="2026-05-01":
        raise ValueError("Wrong testing range")
    choices={}
    for role,v in cfg["choices"].items():
        name=f"model_{v['trial']:03d}_{v['iteration']:02d}.joblib"
        if sha256(out/name)!=fit["models"][name]:raise ValueError("Model mismatch")
        m=joblib.load(out/name)
        choices[role]=rl.choice(rl.calc_q(m,g),v["margin"]).astype(np.int8)
    n=len(g.x);hold=np.zeros(n,np.int8)
    choices["primary"]=choices["candidate"] if cfg["active"] else hold
    choices["hard"]=hold;choices["immediate"]=np.full(n,env.CLOSE,np.int8)
    choices["always_tight"]=np.where(g.allowed[:,env.TIGHT],env.TIGHT,env.HOLD).astype(np.int8)
    choices["profit_tight"]=np.where(g.allowed[:,env.TIGHT]&(g.x[:,0]>=.5),env.TIGHT,env.HOLD).astype(np.int8)
    for c in choices.values():
        if not g.allowed[np.arange(n),c].all():raise ValueError("Invalid sealed action")
    np.savez_compressed(out/"decisions.npz",**choices)
    write_json(out/"seal.json",dict(model_fit=sha256(out/"fitted.json"),choices=sha256(out/"decisions.npz"),
        test=sha256(test/"complete.json"),nodes=n,columns_used=["x","mask"],outcome_arrays_read=[]))


def score(test,out):
    if (out/"receipt.json").exists():raise FileExistsError("Already scored")
    seal=json.loads((out/"seal.json").read_text())
    if seal["choices"]!=sha256(out/"decisions.npz") or seal["test"]!=sha256(test/"complete.json"):
        raise ValueError("Sealed test changed")
    g=rl.load(test)
    with np.load(out/"decisions.npz") as f:roles={n:rl.replay(g,f[n]) for n in f.files}
    day=[];summary=[]
    for name,frame in roles.items():
        for reference in ["hard","immediate","raw","shaped"]:
            base=roles[reference]
            d=rl.days(frame,base).assign(role=name,reference=reference)
            day.append(d);rng=np.random.default_rng(359)
            z=d.delta.to_numpy()
            ci=np.quantile(z[rng.integers(0,len(z),(10000,len(z)))].sum(1),[.025,.975])
            sums=d.select_dtypes("number").sum().to_dict()
            summary.append(dict(role=name,reference=reference,**sums,scheduled=101*len(d),lo=ci[0],hi=ci[1],
                    q10_day=np.quantile(d.net,.10),sum_excluding_best_two=np.sort(z)[:-2].sum()))
    pd.concat(day,ignore_index=True).to_csv(out/"evaluation_days.csv",index=False)
    pd.DataFrame(summary).to_csv(out/"summary.csv",index=False)
    pd.concat([f.assign(role=n) for n,f in roles.items()],ignore_index=True).to_parquet(out/"ledger.parquet",index=False)
    write_json(out/"receipt.json",dict(seal=sha256(out/"seal.json"),summary=sha256(out/"summary.csv"),
             sample="One nearest-edge confirm/reclaim portfolio; unopened ineligible slots are cash and counted in scheduled."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=["freeze","fit","seal","score"])
    for name in ["data","search","out"]:p.add_argument(name,type=Path)
    a=p.parse_args()
    if a.stage=="freeze":freeze(a.data,a.search,a.out)
    else:{"fit":fit,"seal":seal,"score":score}[a.stage](a.data,a.out)
