"""Sequence optional replications after their inputs arrive and release training RAM between jobs."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import time


BASE=Path(__file__).resolve().parents[2]/"research_results/sixhour_lab/legacy"


def available(name):
    return (BASE/name/"metrics.csv").is_file()


def execute(label,due):
    if label in ("paper_prepare","ratio_prepare"):
        from .legacy_gc import upstream
        from .legacy_hypotheses import build_cache,create_inputs
        data=upstream("correctday_seed31_oneway0.225")
        if label=="ratio_prepare":
            import numpy as np
            atr=np.asarray(data.atr)
            field=np.divide(data.close,atr,out=np.full(len(atr),np.nan),where=atr>0)
            build_cache("paperratio",{"price_over_prior_atr":field},{})
        else:
            fields,tokens=create_inputs(data)
            for mode in ("paperhistory","paperstate"):
                build_cache(mode,fields,tokens)
    elif label.startswith("fit_"):
        from .legacy import SCRATCH
        from .legacy_gc import upstream
        from .legacy_corrected import fit_one
        _,family,seed=label.split("_")
        upstream(family+"_")
        fit_one(SCRATCH/family/"cache",int(seed),.225,prefix=family)
    elif label.startswith("actions_"):
        from .legacy_gc import score
        from .legacy_native_margin import run as native
        from .legacy_turnover import run as turnover
        _,family,seed=label.split("_")
        seed=int(seed)
        name=f"{family}_seed{seed}_oneway0.225"
        turnover(seed,.225,[.225,.25],due,source_key=name)
        score(name,.225,due)
        native(seed,.225,due,tag="flat_first",flat_first=True,source_key=name)
    elif label.startswith("ensemble_"):
        from .legacy_ensemble import COMBOS,one
        key=label.removeprefix("ensemble_")
        one(key,COMBOS[key])
    elif label=="daily73":
        from .legacy_daily import daily
        daily(.225,73,"matched",due,export=True)


def drive(due):
    import psutil
    import tempfile
    original=Path(tempfile.gettempdir())/"gc_sixhour_20261129_0048"
    def ready_jobs():
        early=(BASE/"early2022_seed31_oneway0.1/scores.csv").is_file()
        if (BASE/"corrected_day_feature.json").is_file() and not (original/"paperhistory/cache/manifest.json").is_file():
            yield "paper_prepare",True,False
        if (BASE/"corrected_day_feature.json").is_file() and not (original/"paperratio/cache/manifest.json").is_file():
            yield "ratio_prepare",True,False
        for family,seed in (("paperhistory",31),("paperstate",31),("paperratio",31),("paperhistory",73),("paperstate",73)):
            target=f"{family}_seed{seed}_oneway0.225"
            ready=(original/family/"cache/manifest.json").is_file() and early
            if seed!=31:
                ready=ready and available("paperstate_seed31_oneway0.225")
            if not available(target):
                yield f"fit_{family}_{seed}",ready,True
            elif not (BASE/"gc_transfer"/target/"flat_first_scores.csv").is_file():
                yield f"actions_{family}_{seed}",True,False
        for n,keys in (("two_seed_cost045",[31,73]),("two_seed_cost020",[31,73]),
                       ("three_seed_cost045",[31,73,151]),("three_seed_cost020",[31,73,151])):
            c=.225 if n.endswith("045") else .1
            if not (BASE/"ensembles"/(n+"_scores.csv")).is_file():
                yield "ensemble_"+n,all(available(f"seed{s}_oneway{c:g}") for s in keys),False
        if not (BASE/"seed73_oneway0.225_daily_matched_export/status.json").is_file():
            yield "daily73",available("seed73_oneway0.225"),True
    failures={}
    log=BASE/"followup_status.jsonl"
    while datetime.now(timezone.utc)<due:
        waiting=list(ready_jobs())
        if not waiting:
            break
        left=(due-datetime.now(timezone.utc)).total_seconds()
        spare=psutil.virtual_memory().available/2**30
        tasks=[l for l,r,heavy in waiting if r and failures.get(l,0)<2 and
               spare>=(5.0 if heavy else 3.4) and (not heavy or left>1500)]
        if not tasks:
            time.sleep(40)
            continue
        name=tasks[0]
        start=datetime.now(timezone.utc).isoformat()
        cmd=[sys.executable,"-m",__package__+".legacy_followups","--until",due.isoformat(),"--run",name]
        result=subprocess.run(cmd,check=False)
        with log.open("a",encoding="utf8") as f:
            f.write(json.dumps(dict(name=name,start=start,end=datetime.now(timezone.utc).isoformat(),
                                    return_code=result.returncode,free_gb_at_start=spare))+"\n")
        if result.returncode:
            failures[name]=failures.get(name,0)+1
            time.sleep(20)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--until",required=True)
    p.add_argument("--run")
    a=p.parse_args()
    due=datetime.fromisoformat(a.until)
    execute(a.run,due) if a.run else drive(due)
