"""Extend the frozen GCZ6 post-September-1 transfer organizer across available daily members."""
import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from experiments.poi_persistence.transfer import Day, campaigns, rebuild


OUT = Path("research_results/poi_atlas/calendar")
ORIGINAL = Path("research_results/poi_persistence/transfer")
RULES = ["oneshot", "blind_retry", "blind_reverse", "blind_2x", "semantic", "inverted"]
MEMBER = re.compile(r"glbx-mdp3-(\d{8})\.mbo\.dbn\.zst$")


def inventory():
    rows = []
    for path in sorted(Path("data/raw").glob("GLBX*.zip")):
        with ZipFile(path) as z:
            query = json.loads(z.read("metadata.json"))["query"]
            if query["dataset"] != "GLBX.MDP3" or query["schema"] != "mbo" or "GC.FUT" not in query["symbols"]:
                continue
            for member in z.namelist():
                match = MEMBER.fullmatch(member)
                if match:
                    day = pd.Timestamp(match[1]).strftime("%Y-%m-%d")
                    if "2026-09-01" < day < "2026-10-28":
                        rows.append((day, path))
    assert len({day for day, _ in rows}) == len(rows), "overlapping raw orders require SHA comparison"
    return sorted(rows)


def run_day(job):
    day, archive = job
    q, receipt = rebuild(archive, day)
    native = Day(q)
    result = pd.DataFrame(campaigns(native, day))
    assert result.ts.is_monotonic_increasing and result.ts.is_unique
    delta = np.diff(q[:, 0])
    receipt.update(archive=str(archive), repeated_publication_times=int((delta == 0).sum()),
                   utc_first=pd.Timestamp(q[0, 0], tz="UTC").isoformat(),
                   utc_last=pd.Timestamp(q[-1, 0], tz="UTC").isoformat())
    result.to_parquet(OUT/"later_days"/(day+".parquet"),index=False)
    (OUT/"later_days"/(day+".json")).write_text(json.dumps(receipt,indent=2),encoding="utf8")
    print(day, len(q), len(result), flush=True)


def aggregate(bank):
    result=[]
    for freq, grouped in (("day",bank.groupby("day")), ("week",bank.groupby("week")), ("all",[("all",bank)])):
        for group,g in grouped:
            for arm in RULES+["WAIT"]:
                values = np.zeros(len(g)) if arm=="WAIT" else g[arm].to_numpy()
                single = g.oneshot.to_numpy()
                exact=np.isfinite(values) & np.isfinite(single)
                result.append(dict(period=freq,key=group,rule=arm,dates=g.day.nunique(),anchors=len(g),
                    touches=int(g.side.ne(0).sum()),initial_stop=int(g.initial.eq("stop").sum()),
                    unknown=int((~np.isfinite(values)).sum()),cash_known=np.nansum(values),
                    common_anchors=int(exact.sum()),control_cash=single[exact].sum(),
                    paired_delta=(values[exact]-single[exact]).sum()))
    pd.DataFrame(result).to_csv(OUT/"later_results.csv",index=False)


def main(workers):
    (OUT/"later_days").mkdir(parents=True,exist_ok=True)
    jobs=inventory()
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(run_day,jobs))
    bank=pd.concat([pd.read_parquet(OUT/"later_days"/(d+".parquet")) for d,_ in jobs],ignore_index=True)
    bank["week"]=pd.to_datetime(bank.day).dt.to_period("W-SUN").dt.start_time.dt.strftime("%Y-%m-%d")
    prior=pd.read_parquet(ORIGINAL/"campaigns.parquet")
    prior_days=set(prior.day)
    first=bank[bank.day.isin(prior_days)].reset_index(drop=True)
    pd.testing.assert_frame_equal(first[prior.columns],prior.reset_index(drop=True),check_dtype=False)
    aggregate(bank)
    bank.to_parquet(OUT/"later_campaigns.parquet",index=False)
    receipts=[json.loads((OUT/"later_days"/(d+".json")).read_text()) for d,_ in jobs]
    (OUT/"later_integrity.json").write_text(json.dumps(dict(
        frozen_prior_anchors_reproduced=len(prior), members=receipts),indent=2),encoding="utf8")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=2)
    main(cli.parse_args().workers)
