# Source compatibility audit: first repeated POI contact

Date: 2026-11-06. This audit reads existing artifacts and implements an optional
BID geometry in the reused episode ledger. It does not rerun old trading studies
or train a model. All archived market dates below have been researched before.

## What is reusable

`experiments/zone_episode_lab/episodes.py::build_episodes` already emits native
`ARRIVAL`, `PRESENT_ON_RESTART`, `EDGE_EXIT`, `EDGE_RETURN`, `GATE_START`,
`GATE_ABORT`, `DEPARTURE_CONFIRMED`, `JUMP_OVER`, and `CENSORED` events. The fixed
absolute grid gives addresses, not proven support/resistance. A contact is
membership of the selected observation price in `[low, high)`; it is not every
bid/ask touch or an interpolated crossing.

The original geometry is MID, width 10 ticks (1 USD/oz), departure 10 ticks past
the boundary and 3 seconds continuously outside that departure gate. Confirmation
is available at the timer deadline, not retrospectively at the edge crossing.
Each subsequent `ARRIVAL` linked by `previous_departure_ns` is the first contact
after that confirmed departure. A short return before confirmation is an
`EDGE_RETURN` within the same visit, not a new retest. Skipped bands receive
`JUMP_OVER`; they do not acquire an invented contact. Restart contacts cannot
link a retest through unknown time.

The saved `verified_v3` run contains 22 dates, 2026-08-03 through 2026-09-01:

| Saved object | Rows read now | Compatibility |
|---|---:|---|
| All episodes | 46,711 | Native event and visit lineage; future completion fields must be excluded from X |
| Episodes with a previous departure | 43,794 | Repeated contacts with known approach direction; initial candidate universe |
| Inside candidates | 21,669 | Every `t_ns` equals its episode `arrival_ns`, and every row has a previous departure |
| Outside candidates | 10,865 | M1 decisions after departure; not contact origins |

The inside cohort is more reusable than the outside policy's name suggests.
`candidates.py::make_candidates` has a separate common parent-contact loop. It
qualifies a place using strictly completed previous visits: at least three,
at least 600 seconds of history, at least 90 seconds cumulative in-band dwell,
and last visit age at most six hours. It also requires a ready recent closed-M1
context, matching epoch, decision-time spread at most 1 USD/oz, and a nonzero
direction toward the band center. Therefore it is a restricted sticky-place
contact cohort; it does not represent every approach or every grid retest.

The inside candidate's old target is a center-directed executed trade with a
900-second parent deadline. Its outcome is not acceptance, rejection, or a
new symmetric move after contact. The old `PASS_*`/`REJECT_*` episode outcome
describes the eventual confirmed exit; it has no fixed new horizon and no
acceptance-inside class. These targets cannot be relabeled as the proposed
semantic target.

The opening-potential `input_v2/observations.parquet` contains 63,812 action rows.
There are zero exact clock matches to saved zone arrivals on common dates.
Its DRIVE/COUNTER origins and E-centered address are a different cohort.
`trader_replay_v1` supplies a useful prefix/reveal interface, not ready retest
snapshots. `scalper_adapter_v1` supplies multiscale live states and previous-session
memory, but its archived fixture covers only August 24–25 and contains no new
semantic future target.

## Concrete source paths

All paths below are relative to the repository root. Each source directory
contains `quotes.parquet`, `bars.parquet`, and `manifest.json`.

| Date | Native directory | Native quote rows | MID repeated contacts | Old inside candidates |
|---|---|---:|---:|---:|
| 2026-08-24 | `data/derived/full_mbo_v1/market/member_029/capture_039000` | 7,174,998 | 3,137 | 1,713 |
| 2026-08-25 | `data/derived/full_mbo_v1/market/member_030/capture_040000` | 6,239,087 | 2,432 | 1,220 |

Lineage receipts are
`research_results/zone_episode_lab/verified_v3/days/<date>/receipt.json`.
The same directories contain `events.parquet`, `episodes.parquet`,
`candidates.parquet`, `parents.parquet`, `history_tokens.parquet`,
`parent_outcomes.parquet`, and `return_trials.parquet`. The old inside snapshots
are the `inside == True` rows of `candidates.parquet`. Parent-contact row counts
are 1,747 and 1,227, including explicit exclusions.

August 25 manifest, quote, and bar SHA256 were recomputed in this audit and
matched that receipt. Rebuilding its default MID ledger produced exact DataFrame
equality with all 136,849 saved events and 2,557 saved episodes (excluding only
the run-added `date`/`split` columns). August 24 native paths and row references
were inspected; this audit did not independently rehash that day's payloads.

## Clock and side traps

Native publication order matters even when nanosecond clocks are equal. In the
August 24 MID retest cohort, 152 of 3,137 arrivals share a clock with a later
publication; August 25 has 98 of 2,432. `arrival_index` and `arrival_ordinal`
exactly matched the native source row and price in both days. Old candidate
construction uses the final quote at the same clock. No resulting MID price
disagreement was observed in any of the 21,669 archived inside candidates, but
that does not authorize reading later same-clock MBO or other features.

A new event origin is `(available_ns, source_ordinal)` with the exact
`arrival_index`. Its past quote prefix ends at that index. A clock-only
`quotes.available_ns <= t0` filter can include later publications. Structural
future scans begin after the origin publication, including later publications
with that same clock. Timer deadlines and their ordering must be explicit.

`entry_side` is movement direction into the band: +1 enters from below, -1 from
above. It is not the physical side on which the approaching price stood.
`REJECT_UP` is an exit upward after entry from above. Explicit approach-side and
relative-outcome names prevent accidental sign reversal.

Saved grid histories reset their active visits at quality breaks and date
boundaries. The original episode engine's age convention is kept unchanged for
compatibility. A new consumer with strict age expiry at 30 seconds must perform
its own support-segment admission and must not link a visit across its stricter
boundary. Neither the old episodes nor the grid establish continuous history
through the approximately 45-minute session gap.

## Optional clean-BID API added in this step

```python
events, episodes = build_episodes(
    quotes, price_basis="bid", symmetric_departure=True, ...)
price = quote_price_nano(quotes, price_basis="bid")
```

`price_basis="mid"` remains the default and retains the old schema and values.
`symmetric_departure=False` retains the original strict lower gate (`price <
low - pad`) and inclusive upper gate. Explicit `True` includes equality at both
far gates, matching the new structural target. Price basis and gate equality
are independent choices; neither default changes old MID results.
For BID, the event column is `price_nano`; episode columns are
`arrival_price_nano`, `end_price_nano`, and `previous_departure_price_nano`.
No `*_mid_nano` columns are emitted for BID. All geometry, path, dwell and
approach calculations use the same selected price. Bid/ask validity still
determines support. The helper preserves source row order and does not choose
an origin prefix for the caller.

This price-basis change creates a new contact cohort. MID episode IDs, inside
candidate IDs and their existing targets must not be joined to BID contacts as
though they were identical. They are compatibility evidence and control data.
Actual later economics can use ask/bid fill separately.

## Smallest honest extraction

1. Read/hash a source receipt, then build the chosen-basis ledger on native rows.
   August 24–25 is enough to inspect examples with an actual prior date; these
   are exposed diagnostic days, not a fresh validation sample.
2. Store every repeated-contact candidate and an explicit admission/exclusion
   reason. Restrict history to completed visits before the contact and to the
   declared support/contract identity. State whether a POI means any previously
   visited grid address or the old stricter sticky-place qualification.
3. Freeze one X record at the source publication: absolute interval, identity,
   source index/ordinal, approach side/path, prior departure, completed prior
   visit descriptors, known scale and support. Never copy the current episode's
   final dwell, path, end time, outcome or future return into that X.
4. Scan a separate Y record from native future for the newly specified
   structural outcome and symmetric residual movement. Define horizon,
   acceptance clock, competing barriers, censoring and shared maturity before
   inspecting outcomes. Keep a no-transition outcome distinct from unsupported.
5. In the visual checker show the prior visit, confirmed departure, exact new
   contact, POI boundaries, and the path hidden beyond the source index. Reveal
   the future with exact event timestamps. Include pass, rejection, sustained
   in-band dwell, no transition, gap, a boundary touch and a fast same-clock move.

Tests run for this API change: `tests/test_poi_ledger_basis.py`,
`tests/test_zone_episodes.py`, and `tests/test_zone_candidates.py`: 24 passed.
They cover explicit BID-vs-MID contact differences, unchanged legacy MID schema
and known outcomes, BID invariance to ask distance while support is valid,
same-clock ordinal prefix invariance, refusal to link across invalid support,
and explicit symmetric lower-gate equality without changing the default.
This is source/semantic readiness evidence; it is not predictive or economic
admission.
