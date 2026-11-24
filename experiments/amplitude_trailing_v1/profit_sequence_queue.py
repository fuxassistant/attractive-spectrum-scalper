"""Single GPU phase runner, with per-fit resumption and an explicit UTC training budget."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import time

from .profit_sequence_data import DEST,save_json


def completed(root,sub):
    n=0
    for p in (root/sub).glob("*/*/scored.json"):
        info=json.loads(p.read_text())
        n+=info["cfg"]["epochs"]>=15
    return n


def stamp():
    return datetime.now(timezone.utc).isoformat()


def run(root,deadline):
    rec=root/"development_queue.json"
    q={"started":stamp(),"stages":{},"deadline":deadline.isoformat()}
    if rec.exists():
        q=json.loads(rec.read_text())
    base="experiments.amplitude_trailing_v1.profit_sequence_"
    def wait_until(test):
        while not test():
            if datetime.now(timezone.utc)>=deadline:
                raise SystemExit("No time remaining")
            time.sleep(25)
    wait_until(lambda:completed(root,"cv")>=138)
    specs=[
        ("binary_primary","binary",["--profile","core"]),
        ("hurdle_wall","hurdle",["--clocks","wall"]),
        ("donor","donor",[]),
        ("binary_controls","binary",["--profile","control"]),
        ("hurdle_uniform90","hurdle",["--clocks","uniform90"]),
        ("hurdle_activity90","hurdle",["--clocks","activity90"]),
        ("hurdle_wall_third_seed","hurdle",["--clocks","wall","--seed","1381"]),
    ]
    for name,mod,args in specs:
        stage=q["stages"].get(name,{})
        if stage.get("status")=="complete":
            continue
        if datetime.now(timezone.utc)>=deadline:
            break
        cmd=[sys.executable,"-m",base+mod,"--root",str(root),*args]
        q["stages"][name]=dict(status="running",started=stamp(),command=cmd)
        save_json(rec,q)
        proc=subprocess.Popen(cmd)
        try:
            while proc.poll() is None:
                if datetime.now(timezone.utc)>=deadline:
                    proc.terminate()
                    proc.wait(timeout=20)
                    q["stages"][name].update(status="budget_paused",finished=stamp())
                    save_json(rec,q)
                    return
                time.sleep(15)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=20)
        q["stages"][name].update(status="complete" if proc.returncode==0 else "error",finished=stamp(),exit_code=proc.returncode)
        save_json(rec,q)
        if proc.returncode:
            raise RuntimeError("Phase failed: "+name)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEST)
    p.add_argument("--deadline",default="2026-11-18T10:17:00+00:00")
    opt=p.parse_args()
    run(opt.root,datetime.fromisoformat(opt.deadline))
