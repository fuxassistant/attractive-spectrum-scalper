"""Checkpointed, preordered panel of profile models. Stop between complete fits."""
import argparse
from datetime import datetime,timezone
import json
from time import monotonic
from threadpoolctl import threadpool_limits
from .weekly import OUT
from .profile_fit import run


def panel():
    configs=[("frozen",0),("weekly",84),("daily",84),("weekly",0)]
    for method in ("ridge","tree"):
        for clock,memory in configs:
            for bank in ("volume","dwell","prior_close"):
                for feature in ("geometry","mosaic","price"):
                    yield bank,method,clock,memory,feature


def drive(stop):
    log=OUT/"panel_log.jsonl"
    with threadpool_limits(limits=1):
        for bank,method,clock,memory,feature in panel():
            now=datetime.now(timezone.utc)
            if now>=stop: break
            key=f"{bank}_{method}_{clock}{memory}_{feature}"
            if (OUT/"models"/(key+"_scores.csv")).exists(): continue
            begin=monotonic()
            run(bank,method,clock,memory,feature)
            rec=dict(key=key,started=now.isoformat(),seconds=round(monotonic()-begin,2))
            with log.open("a",encoding="utf8") as f:
                f.write(json.dumps(rec)+"\n")
            print(key,rec["seconds"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--until",required=True)
    drive(datetime.fromisoformat(parser.parse_args().until))
