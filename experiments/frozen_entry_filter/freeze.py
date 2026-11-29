"""Export and verify the unique active cell from the pre-existing September decision table."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "research_results/poi_contact_decision/entry_plan"
DEST = ROOT / "research_results/frozen_entry_filter"
PROTOCOL = Path(__file__).with_name("PROTOCOL_RU.md")


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def frozen_rule(frame):
    if "x_spread_nano" in frame:
        spread=frame.x_spread_nano
        return (frame.scale.eq(5) & spread.gt(300_000_000) & spread.le(1_000_000_000) &
                frame.prior_seconds.gt(900) & frame.prior_seconds.lt(float("inf")))
    return (frame.scale.eq(5) & frame.x_spread.gt(.30) & frame.x_spread.le(1.00) &
            frame.prior_seconds.gt(900) & frame.prior_seconds.lt(float("inf")))


def encoded_rule(frame):
    spread=frame.x_spread.to_numpy(dtype=np.float32)
    old_band=np.searchsorted(np.array([.3,1.],dtype=np.float64),spread,side="left")
    return frame.scale.eq(5) & (old_band==1) & frame.prior_seconds.gt(900) & np.isfinite(frame.prior_seconds)


def main():
    table = OLD / "forward_cells.csv"
    bank = pd.read_csv(table)
    active = bank.loc[bank.plan.ne(0)]
    assert active[["scale","spread_band","duration_band","plan"]].values.tolist() == [[5,1,1,1]]
    cut = pd.to_datetime(bank.cutoff_ns.unique(), unit="ns", utc=True)
    assert len(cut)==1 and bank.last_mature.max() < bank.cutoff_ns.min()
    result = dict(table_sha256=fingerprint(table), old_requests_sha256=fingerprint(OLD/"forward_requests.parquet"),
                  parent_plan_code_sha256=fingerprint(ROOT/"experiments/poi_contact_decision/entry_plan.py"),
                  protocol_sha256=fingerprint(PROTOCOL), original_fit_cutoff_utc=cut[0].isoformat(),
                  active_cell=dict(scale_usd_oz=5,spread_min_exclusive=.30,spread_max_inclusive=1.,
                                   prior_completed_move_seconds_min_exclusive=900,side="mechanic",plan="hold"),
                  history_n=int(active.n.iat[0]),history_days=int(active.dates.iat[0]),
                  source_last_mature_utc=pd.to_datetime(int(active.last_mature.iat[0]),unit="ns",utc=True).isoformat(),
                  horizon_s=900,entry_latency_ms=100,exit_latency_ms=100,tp=8,sl=-4,extra_commission=0,
                  evaluated_new_after="2026-09-10",hour_in_gate=False,refit=False)
    DEST.mkdir(parents=True,exist_ok=True)
    dest=DEST/"freeze.json"
    if dest.exists():
        assert json.loads(dest.read_text(encoding="utf-8"))==result
    else:
        dest.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print("freeze",fingerprint(dest),result["original_fit_cutoff_utc"])


if __name__=="__main__":
    main()
