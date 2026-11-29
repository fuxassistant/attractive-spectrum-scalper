"""Rebuild the neighbouring M1 POI strategy unchanged, with explicit OHLC costs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from datetime import datetime,timezone

HERE=Path(__file__).resolve().parents[2]
REPO=HERE.parent/"mbo-event-scalper"
RESULT=HERE/"research_results/sixhour_lab/legacy"
SCRATCH=Path(tempfile.gettempdir())/"gc_sixhour_20261129_0048"


def main(seeds,costs,until):
    SCRATCH.mkdir(exist_ok=True)
    RESULT.mkdir(parents=True,exist_ok=True)
    os.environ["NUMBA_CACHE_DIR"]=str(SCRATCH/"numba_cache")
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(REPO/"src"))
    from market_repr.build import Builder
    from market_repr.verify import verify
    from poi_strategy import config as upstream_config
    original_atomic=upstream_config.atomic_json
    def retry_json(path,value):
        # On Windows a file reader can briefly deny replacement. Retrying the
        # same receipt must not restart numerical training or consume model RNG.
        for attempt in range(24):
            try:return original_atomic(path,value)
            except PermissionError:
                if attempt==23:raise
                time.sleep(.12+attempt*.035)
    upstream_config.atomic_json=retry_json
    from poi_strategy.config import Config,Progress
    from poi_strategy.cache import build_cache
    from poi_strategy import pipeline
    import pandas as pd
    rep=SCRATCH/"market_repr_v1"
    if not rep.is_dir():
        Builder(HERE/"data/raw/ctrader/OHLC/xauusd_m1_full.csv",rep).run()
    if not (rep/"verification.json").exists(): verify(rep)
    shutil.copy2(rep/"verification.json",RESULT/"representation_checks.json")
    conf=Config(representation=str(rep),output=str(SCRATCH/"shared"))
    cache=build_cache(conf,Progress(SCRATCH/"shared"))
    shutil.copy2(cache/"manifest.json",RESULT/"cache_manifest.json")
    meta={"scratch":str(SCRATCH),"upstream":str(REPO),"representation":str(rep),
        "source_hash":json.loads((rep/"manifest.json").read_text())["source_sha256"] if "source_sha256" in json.loads((rep/"manifest.json").read_text()) else None}
    (RESULT/"source.json").write_text(json.dumps(meta,indent=2))
    class AppendProgress:
        def __init__(self,root):
            self.root=Path(root)
            self.root.mkdir(parents=True,exist_ok=True)
            self.path=RESULT/(self.root.name+"_progress.jsonl")
        def __call__(self,phase,**info):
            record=dict(at=datetime.now(timezone.utc).isoformat(),phase=phase,**info)
            with self.path.open("a",encoding="utf8") as handle:
                handle.write(json.dumps(record,default=str)+"\n")
            if phase in ("wfv","complete","failed"):print(phase,info,flush=True)
    pipeline.Progress=AppendProgress
    for seed in seeds:
        for cost in costs:
            if until and datetime.now(timezone.utc)>=until:return
            key=f"seed{seed}_oneway{cost:g}"
            folder=SCRATCH/key
            target=RESULT/key
            target.mkdir(exist_ok=True)
            if (target/"metrics.csv").exists():continue
            cfg=Config(representation=str(rep),output=str(folder),seed=seed,cost_per_fill_oz=cost,
                stress_cost_per_fill_oz=.25)
            pipeline.run(cfg,cache_root=cache)
            for filename in ("summary.csv","weekly_results.csv","run_contract.json","completion.json"):
                shutil.copy2(folder/filename,target/filename)
            if (folder/"report"/"report.json").exists():
                shutil.copy2(folder/"report"/"report.json",target/"account_audit.json")
            w=pd.read_csv(target/"weekly_results.csv")
            m=w[w.full_calendar_week].groupby("policy").net_pnl.agg(["size","median","mean","sum","min","max"])
            m["positive"]=w[w.full_calendar_week].groupby("policy").net_pnl.apply(lambda x:(x>0).sum())
            m.to_csv(target/"metrics.csv")
            print(key,m.to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",type=int,nargs="+",default=[31,73,151])
    p.add_argument("--costs",type=float,nargs="+",default=[.10,.225,.25,.20])
    p.add_argument("--until")
    a=p.parse_args()
    main(a.seeds,a.costs,datetime.fromisoformat(a.until) if a.until else None)
