"""Replay programmable monotone exit policies and select on chronological development dates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.amplitude_oracle_v1.run import sha256
from . import dynamic_engine as engine
from .build import snap, write_json

HERE = Path(__file__).parent
TARGETS = [.5, .85, 1.25, 8.]
MARCH = "2026-03-01"
COLS = ["entry_id", "entry_mode", "origin_id", "side", "entry_status", "risk_unit"]


def contract(paths, out):
    source = paths / "complete.json"
    out.mkdir(parents=True, exist_ok=True)
    expected = {"data": sha256(source), "source": sha256(Path(__file__)),
                "kernel": sha256(Path(engine.__file__)), "targets": TARGETS,
                "settings": sha256(HERE / "dynamic_protocol.json"),
                "selection": "same-target excess per known pair per day, equal day weights, minus 1 SE; forced candidate and optional hard fallback",
                "roles": ["best paired", "hard matched", "fixed hard at half width", "WAIT"]}
    dest = out / "protocol.json"
    if dest.exists() and json.loads(dest.read_text()) != expected:
        raise ValueError("Dynamic experiment inputs differ")
    if not dest.exists():
        write_json(dest, expected)


def replay(paths, date, menu, fractions, latency, fee):
    data = pd.read_parquet(paths / (date + ".parquet"))
    with np.load(paths / (date + ".npz")) as packed:
        t, mark, refs, support = (packed[k] for k in ("t", "mark", "refs", "support"))
    rules = menu[engine.FIELDS].to_numpy(dtype="float64")
    filled = data[data.entry_status.eq(1)]
    values = np.full((len(filled), len(fractions), len(rules), len(engine.RESULT)), np.nan, dtype=np.float32)
    for k, row in enumerate(filled.itertuples()):
        i = row.Index
        sl = slice(refs[i], refs[i+1])
        edge = row.lower if row.side == 1 else row.upper
        stop = round((row.stop_level - row.entry_price) * row.side * 10)
        for j, width in enumerate(fractions):
            level = snap(edge + row.side * width * row.width, .1)
            target = round((level - row.entry_price) * row.side * 10)
            values[k,j] = engine.run_rules(t[sl], mark[sl], support[i], row.risk_unit * 10,
                                           stop, target, rules, latency * 1_000_000, fee * 10)
    return data, filled, values


def pack_one(task):
    paths, out, date = task
    path = out / (date + ".npz")
    if path.exists():
        return
    _, filled, values = replay(paths, date, engine.rule_menu(), TARGETS, 100, .30)
    with path.with_suffix(".partial").open("wb") as stream:
        np.savez_compressed(stream, ids=filled.entry_id.to_numpy(), values=values)
    path.with_suffix(".partial").replace(path)


def develop(paths, out, jobs):
    contract(paths, out)
    dates = [d for d in sorted(json.loads((paths / "complete.json").read_text())) if d < MARCH]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, _ in enumerate(pool.map(pack_one, [(paths, out, d) for d in dates])):
            if (i+1)%10 == 0:
                print("replayed", i+1, "/", len(dates), flush=True)
    write_json(out / "development_complete.json", {d:sha256(out/(d+".npz")) for d in dates})


def stats(frame, values):
    r = frame.risk_unit.to_numpy()[:,None,None]
    hard = values[:,:,:1]
    strict = (values[...,1] >= .5*r-1e-6) & (values[...,2] <= .75*r+1e-6) & (values[...,3] <= r+1e-6)
    favor = (values[...,1] > 1e-6) & (values[...,2] <= 1.5*r+1e-6) & (values[...,3] <= 2*r+1e-6)
    common = (values[...,0] == 1) & (hard[...,0] == 1)
    diff = values[...,1] - hard[...,1]
    return dict(pairs=common.sum(0), unknown=(~common).sum(0), net=np.where(common,values[...,1],0).sum(0),
        delta=np.where(common,diff,0).sum(0), gain=np.where(common,np.maximum(0,diff),0).sum(0),
        lost=np.where(common,np.minimum(0,diff),0).sum(0), protected=(common & (values[...,5]>0)).sum(0),
        strict=(common & strict).sum(0), favorable=(common & favor).sum(0),
        mae_saved=np.where(common,hard[...,2]-values[...,2],0).sum(0),
        giveback_saved=np.where(common,hard[...,3]-values[...,3],0).sum(0))


def aggregate(paths, out):
    menu = engine.rule_menu()
    blocks = []
    dates = sorted(json.loads((out / "development_complete.json").read_text()))
    for date in dates:
        all_rows = pd.read_parquet(paths/(date+".parquet"),columns=COLS)
        filled = all_rows[all_rows.entry_status.eq(1)]
        with np.load(out/(date+".npz")) as pack:
            if not np.array_equal(filled.entry_id,pack["ids"]):
                raise ValueError("Packed fill keys changed")
            raw = pack["values"]
        for mode in ("touch","return"):
            keep = filled.entry_mode.eq(mode).to_numpy()
            acc = stats(filled[keep],raw[keep])
            rows = pd.DataFrame({k:v.ravel() for k,v in acc.items()})
            rows["target"] = np.repeat(TARGETS,len(menu))
            rows["rule"] = np.tile(menu.rule_id,len(TARGETS))
            rows["mode"], rows["date"] = mode, date
            rows["entry_unknown"] = (all_rows.entry_mode.eq(mode)&all_rows.entry_status.eq(2)).sum()
            blocks.append(rows)
    day = pd.concat(blocks,ignore_index=True)
    day.to_parquet(out/"development_by_day.parquet",index=False)
    menu.to_csv(out/"rules.csv",index=False)
    return day


def rank(day):
    work = day.copy()
    work["per_fill"] = work.delta/work.pairs.clip(lower=1)
    group = work.groupby(["mode","target","rule"]).per_fill
    agg = group.agg(["mean","sem"]).reset_index()
    agg["score"] = agg["mean"]-agg["sem"].fillna(0)
    return agg.sort_values(["score","rule","target","mode"],ascending=[False,True,True,True])


def choose(day):
    ranked = rank(day)
    best = ranked[ranked.rule.ne(0)].iloc[0]
    return dict(mode=str(best["mode"]),target=float(best.target),rule=int(best.rule),
                score=float(best.score),deploy_rule=int(best.rule) if best.score>0 else 0)


def freeze(paths, out):
    artifact=out/"frozen.json"
    if artifact.exists():
        raise ValueError("A frozen configuration already exists")
    day=aggregate(paths,out)
    checks=[]
    for start,end in [("2025-12-01","2026-01-01"),("2026-01-01","2026-02-01"),("2026-02-01",MARCH)]:
        cfg=choose(day[day.date<start])
        check=day[(day.date>=start)&(day.date<end)&day["mode"].eq(cfg["mode"])&
                  day.rule.eq(cfg["deploy_rule"])&day.target.eq(cfg["target"])]
        checks.append(dict(**cfg,month=start,pairs=int(check.pairs.sum()),delta=float(check.delta.sum()),
                           net=float(check.net.sum())))
    ranked=rank(day)
    ranked.to_csv(out/"development_ranking.csv",index=False)
    result=dict(primary=choose(day),walk_forward=checks,training_dates=sorted(day.date.unique()),
                rank_sha256=sha256(out/"development_ranking.csv"),menu_sha256=sha256(out/"rules.csv"))
    write_json(artifact,result)
    print(json.dumps({k:v for k,v in result.items() if k in ("primary","walk_forward")}),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["develop","freeze"]); p.add_argument("paths",type=Path)
    p.add_argument("out",type=Path); p.add_argument("--jobs",type=int,default=2)
    a=p.parse_args()
    if a.stage=="develop":
        develop(a.paths,a.out,a.jobs)
    else:
        freeze(a.paths,a.out)
