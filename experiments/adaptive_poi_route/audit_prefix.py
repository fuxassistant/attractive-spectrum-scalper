"""Reconstruct whole candidate rows from truncated native quotes and POI publications."""
import numpy as np
import pandas as pd

from experiments.brick_risk_player.build import tape
from .build import NS, OUT, catalog, eligible_births, one_day, read_births


def run():
    x = pd.read_parquet(OUT / 'candidates.parquet')
    sources = catalog()
    births = read_births(sources)
    day = pd.to_datetime(x.day)
    week = day - pd.to_timedelta(day.dt.dayofweek, unit='D')
    rng = np.random.default_rng(71825)
    checks = []
    for w in rng.choice(week.unique(), 4, replace=False):
        signals = x[week.eq(w)].sort_values('signal_ns')
        anchor = signals.iloc[rng.integers(len(signals))]
        day = anchor.day
        cutoff = anchor.signal_ns + 60 * NS
        original = tape(day)
        raw, clock = original[:2]
        cap = clock.searchsorted(cutoff, side='right')
        prefix = (raw[:raw.searchsorted(cutoff, side='right')], *(arr[:cap] for arr in original[1:]))
        published = eligible_births(day, sources[day]['symbol'], births)
        published = published[published.published <= cutoff]
        observed = pd.DataFrame(one_day(day, sources[day], published, prefix)[0])
        expected = x[(x.day == day) & (x.signal_ns < prefix[1][-1])]
        expected = expected.sort_values('candidate_id').reset_index(drop=True)
        observed = observed.sort_values('candidate_id').reset_index(drop=True)
        pd.testing.assert_frame_equal(expected, observed[expected.columns], check_dtype=False, check_exact=True)
        checks.append(dict(day=day, through_utc=str(pd.Timestamp(cutoff, tz='UTC')), rows=len(observed),
                           columns=len(observed.columns), strict_match=True))
    pd.DataFrame(checks).to_csv(OUT / 'candidate_prefix_audit.csv', index=False)


if __name__ == '__main__':
    run()
