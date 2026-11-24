"""Freeze complete development trials at the fixed cutoff, then perform the sealed evaluation pipeline."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import time

PLANS={
    "address":("address_search_v1",184,"2026-11-18T10:19:00+00:00"),
    "corridor":("corridor_search_v1",120,"2026-11-18T10:20:00+00:00"),
    "place":("place_search_v1",156,"2026-11-18T10:20:00+00:00"),
    "inposition":("inposition_search_v1",48,"2026-11-18T10:10:00+00:00"),
}


def snapshot(study,out):
    # Copy completed small trial summaries for an immutable candidate-set cutoff while a final fit may still be running.
    import shutil
    from .build import write_json
    from experiments.amplitude_oracle_v1.run import sha256
    out.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(study/"protocol.json",out/"protocol.json")
    files=sorted(study.glob("trial_*.parquet"))
    for f in files:shutil.copyfile(f,out/f.name)
    write_json(out/"snapshot.json",dict(utc=datetime.now(timezone.utc).isoformat(),trial_count=len(files),
        source=str(study.resolve()),hashes={f.name:sha256(out/f.name) for f in files}))


def run(root,branch):
    name,count,when=PLANS[branch]
    study=root/name; frozen=study/"final_candidates_v1";out=study/"final_v1"
    while not frozen.exists() and len(list(study.glob("trial_*.parquet")))<count:
        if datetime.now(timezone.utc)>=datetime.fromisoformat(when):break
        time.sleep(45)
    if not frozen.exists():snapshot(study,frozen)
    from .build import write_json
    from experiments.amplitude_oracle_v1.run import sha256
    if branch=="address":
        from . import address_evaluate as ae
        st=root/"profit_state_v1";p=root/"address_state_v1"
        if not (out/"frozen.json").exists():ae.freeze(frozen,out)
        if not (out/"sealed.json").exists():ae.seal(st,p,out)
        if not (out/"receipt.json").exists():ae.score(st,p,out)
    elif branch=="inposition":
        from . import inposition_evaluate as iq
        train=root/"inposition_train_v1";test=root/"inposition_eval_v1"
        if not (out/"frozen.json").exists():iq.freeze(train,frozen,out)
        if not (out/"fitted.json").exists():iq.fit(train,out)
        if not (out/"seal.json").exists():iq.seal(test,out)
        if not (out/"receipt.json").exists():iq.score(test,out)
    else:
        from . import corridor_evaluate as ce
        train=root/"corridor_train_v1";test=root/"corridor_evaluation_v1"
        ptrain=root/"corridor_place_train_v1" if branch=="place" else None
        ptest=root/"corridor_place_evaluation_v1" if branch=="place" else None
        if not (out/"freeze.json").exists():ce.freeze(train,frozen,out,branch)
        if not (out/"fitted.json").exists():ce.fit_models(train,out,ptrain)
        if not (out/"seal.json").exists():ce.seal(test,out,ptest)
        for label,src in [("native",test),("stress_250",root/"corridor_stress_250_v1"),("stress_500",root/"corridor_stress_500_v1")]:
            if not (out/label/"receipt.json").exists():ce.score(src,out,label)
    write_json(study/"completion_v1.json",dict(utc=datetime.now(timezone.utc).isoformat(),branch=branch,
          snapshot=sha256(frozen/"snapshot.json"),location=str(out.resolve())))
    print("sealed and scored",branch,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("branch",choices=PLANS)
    a=p.parse_args();run(a.root,a.branch)
