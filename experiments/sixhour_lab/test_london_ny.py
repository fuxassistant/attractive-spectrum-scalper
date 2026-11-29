import pandas as pd

from .london_to_ny import design


def test_an_unsettled_london_bet_cannot_reverse_the_ny_side():
    rows = pd.DataFrame([
        {"day":"2026-05-04","phase":"London","signal_ms":100,"mature_ms":300,"pass":-3.,"reflect":2.},
        {"day":"2026-05-04","phase":"NY","signal_ms":300,"mature_ms":400,"pass":-5.,"reflect":4.},
        {"day":"2026-05-05","phase":"London","signal_ms":450,"mature_ms":490,"pass":-4.,"reflect":3.},
        {"day":"2026-05-05","phase":"NY","signal_ms":500,"mature_ms":600,"pass":-8.,"reflect":7.},
    ]).assign(previous_range=12.)
    result = design(rows).set_index(["day","model"])
    first = result.loc[("2026-05-04","london_copy")]
    assert first.action == 1 and first.london_mature == -1 and first.pnl == -5.
    second = result.loc[("2026-05-05","london_previous_agree")]
    assert second.action == -1 and second.london_mature == 490 and second.pnl == 7.


def test_history_activates_only_after_twenty_settled_examples():
    rows = []
    for i, day in enumerate(pd.date_range("2024-01-01",periods=22)):
        base = 10*i
        date = str(day.date())
        rows.extend([
            dict(day=date,phase="London",signal_ms=base,mature_ms=base+1,reflect=1.,previous_range=10.),
            dict(day=date,phase="NY",signal_ms=base+3,mature_ms=base+5,reflect=-2.,previous_range=10.),
        ])
    data = pd.DataFrame(rows)
    data["pass"] = 1.
    results = design(data).query("model=='prior60_by_london'").reset_index(drop=True)
    assert (results.iloc[:20].action == 0).all()
    assert results.iloc[20].current_state_examples == 20 and results.iloc[20].action == 1
