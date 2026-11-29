"""Compare the observed recovery to elapsed-time policies on the same release."""
import json
import numpy as np
import pandas as pd
import pyarrow as pa

from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import NS
from .dataset import OUT
from .macro_compute import risk_window
from .macro_reopen import seconds
from .macro_schedule import DISCOVERY


def historical_delay(past, family):
    usable = [value for source, value in past if source == family]
    if len(usable) < 2:
        usable = [value for source, value in past]
    if len(usable) < 2:
        return None
    return int(np.ceil(np.median(usable)))


def run():
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    anchors = pd.read_parquet(OUT / "macro_reopen_windows.parquet")
    actual = anchors[anchors.schedule.eq("actual") & anchors.rule.eq("spread_range5")]
    rows = []
    past = []
    for r in actual.sort_values("time_ns").itertuples():
        prior = historical_delay(past, r.family)
        day = tape(r.day)
        controls = dict(minute1=60, minute2=120, minute5=300, minute10=600, minute15=900,
                        past_ready_median=prior, spread_range5=int(r.seconds) if r.ready else None)
        valid_state = bool(r.ready) and not r.gap_before_decision
        for name, delay in controls.items():
            eligible = delay is not None and r.time_ns + (delay + 30) * NS <= r.normal_deadline
            contiguous = eligible and np.isfinite(seconds(day, r.time_ns, delay)).all()
            after = risk_window(day, r.time_ns + delay * NS, 30, True) if contiguous else {}
            rows.append(dict(day=r.day, family=r.family, chronology=len(past), method=name, delay=delay,
                             contiguous=contiguous, future_known=bool(after), **after))
        if valid_state:
            past.append((r.family, int(r.seconds)))
    series = pd.DataFrame(rows)
    series.to_csv(OUT / "macro_delay_detail.csv", index=False)
    output = []
    for group, data in [("all", series), ("exclude_discovery", series[~series.day.isin(DISCOVERY)])]:
        original = data[data.method.eq("spread_range5") & data.future_known].set_index("day")
        for method, candidate in data[data.method.ne("spread_range5")].groupby("method"):
            reference = candidate[candidate.future_known].set_index("day")
            shared = original.index.intersection(reference.index)
            state, clock = original.loc[shared], reference.loc[shared]
            for metric in ["midrange", "max_spread", "max_100ms_roundtrip_loss"]:
                better = (state[metric] - clock[metric])
                output.append(dict(scope=group, method=method, metric=metric, paired_days=len(shared),
                    state_median=state[metric].median(), clock_median=clock[metric].median(),
                    state_delay=state.delay.median(), clock_delay=clock.delay.median(),
                    median_paired_difference=better.median(), state_lower=(better < -1e-8).sum(),
                    state_higher=(better > 1e-8).sum()))
    summary = pd.DataFrame(output)
    summary.to_csv(OUT / "macro_delay_summary.csv", index=False)
    paired = summary[summary.scope.eq("all") & summary.method.eq("minute1") &
                     summary.metric.eq("max_100ms_roundtrip_loss")].iloc[0]
    archived = pd.read_csv(OUT / "macro_reopen_summary.csv")
    baseline = archived[archived.set_name.eq("all") & archived.source.eq("actual") &
                        archived.rule.eq("spread_range5")].iloc[0]
    assert paired.paired_days == baseline.pair_next30
    assert paired.state_lower == baseline.max_100ms_roundtrip_loss_state_lower
    np.testing.assert_allclose([paired.state_median, paired.clock_median],
        [baseline.max_100ms_roundtrip_loss_after_state, baseline.max_100ms_roundtrip_loss_after_minute])
    (OUT / "macro_delay_receipt.json").write_text(json.dumps(dict(
        dates=len(actual), inspected_delays=list(controls), prior_requires_two_completed_dates=True,
        one_minute_exact_parity=True)), encoding="utf8")


if __name__ == "__main__":
    run()
