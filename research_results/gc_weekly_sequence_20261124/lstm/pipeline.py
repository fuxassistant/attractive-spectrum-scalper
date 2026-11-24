"""Run the two bounded CPU lanes as upstream data and warm-up checkpoints arrive."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time


HERE=Path(__file__).resolve().parent
# Client supplied six hours from 02:38 UTC for the full team.
DEADLINE=datetime(2026,11,24,8,38,tzinfo=timezone.utc).timestamp()


def wait_for(path,metadata=None):
    while not path.is_file():
        if time.time()>=DEADLINE:
            raise TimeoutError(f"Budget ended waiting for {path}")
        time.sleep(8)


def run(*args):
    if time.time()>=DEADLINE:
        return False
    # Each neural fit is persisted atomically. Stop spawning work past the
    # job budget; subprocess timeout prevents an incomplete final fit from running on.
    child=subprocess.run([sys.executable,"-u",str(HERE/args[0]),*args[1:]],cwd=HERE,
                         timeout=max(1.,DEADLINE-time.time()))
    if child.returncode:
        raise RuntimeError(f"{args[0]} failed with exit {child.returncode}")
    return True


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--lane",required=True,choices=["a","b"])
    args=parser.parse_args()
    wait_for(HERE.parent/"data"/"arrays.npz")
    if args.lane=="a":
        wait_for(HERE/"runs"/"side_cash_without_break"/"2026-03-02"/"receipt.json")
        for key in ["base","no_break_feature","step_lr","rolling4"]:
            run("train.py","--configs",key,"--threads","2")
        # Publish full-series early scientific output and checkpoint validity.
        run("collect.py")
        run("task_clocks.py")
        run("own_teacher.py")
        run("negative_control.py")
        for key in ["side_geometry","side_cash","side_cash_weighted","side_cash_without_break","own_break"]:
            run("train.py","--configs",key,"--threads","2")
        run("long_curves.py")
    else:
        wait_for(HERE/"runs"/"wide"/"2026-04-20"/"receipt.json")
        # The subsequently available supplemental lane owns two_layers, low_lr,
        # own_break and the two seeds. Keep this lane productive on disjoint recipes.
        for key in ["dropout0","dropout35","small_batch","money_gradient","orderless","wide"]:
            run("train.py","--configs",key,"--threads","2")
    (HERE/("lane_"+args.lane+".json")).write_text(json.dumps({"time_completed":datetime.now(timezone.utc).isoformat()}))


if __name__=="__main__": main()
