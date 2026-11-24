"""Keep the subsequent input-length experiment on the one transferred GPU slot."""
from datetime import datetime,timezone
import json
from pathlib import Path
import time
from pipeline import HERE,DEADLINE,run,wait_for


def main():
    f=HERE/"execution_cohort_receipt.json"
    wait_for(f)
    while int(json.loads(f.read_text())["folds"])<44:
        if time.time()>=DEADLINE: return
        time.sleep(8)
    run("history.py","--minutes","5","15")
    given=HERE/"history_5_15_verification.json"
    if not given.exists():return
    short_weeks=json.loads(given.read_text())["weeks"]
    t=sum(json.loads(p.read_text())["wall_seconds"] for p in (HERE/"runs/cohort_cuda_physical_balanced").glob("*/receipt.json"))
    left=DEADLINE-time.time()
    attempt=short_weeks==44 and left>max(300,1.9*t)
    status=dict(short_weeks=short_weeks,observed_gpu_60s=t,remaining_s=left,long_attempt=attempt)
    (HERE/"history_queue_status.json").write_text(json.dumps(status,indent=2))
    if attempt:
        run("history.py","--minutes","120")
        v=HERE/"history_120_verification.json"
        if v.exists():status["long_weeks"]=json.loads(v.read_text())["weeks"]
    status["finished_at"]=datetime.now(timezone.utc).isoformat()
    (HERE/"history_queue_status.json").write_text(json.dumps(status,indent=2))


if __name__=="__main__":main()
