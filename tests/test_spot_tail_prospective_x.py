from zipfile import ZipFile

import numpy as np
import pandas as pd

from experiments.amplitude_trailing_v1 import spot_tail_prospective_x as subject


def test_directional_ranking_ignores_oco_and_resolves_arm_ties():
    sides=np.zeros((4,108),dtype=np.int8)
    sides[0,[36,39,40,0,2]]=1
    sides[1,[40,1,2]]=-1
    sides[2,38]=1
    assert subject.choose(sides).tolist()==[39,40,-1,-1]


def test_annual_raw_reader_stops_before_decoding_later_prices(tmp_path,monkeypatch):
    source=tmp_path/"m1.zip"
    lines=["iso,timestamp_ms,open,high,low,close,tick_volume"]
    for year in [2021,2022,2023,2024,2025]:
        lines.append(f"{year}-01-04,1,1,2,.5,1,7")
    lines.append("2026-unparseable,data,deliberately,invalid")
    with ZipFile(source,"w") as archive:
        archive.writestr("xauusd_m1_full.csv","\n".join(lines)+"\n")
    monkeypatch.setattr(subject.spot_bars,"SOURCE",source)
    years=list(subject.raw_years())
    assert [year for year,_,_ in years]==[2022,2023,2024,2025]
    assert all(list(frame)==subject.INPUTS and len(frame)==1 for _,frame,_ in years)


def test_signal_and_life_features_ignore_every_bar_after_known_signal():
    rng=np.random.default_rng(8421)
    bars_n=1100
    close=1800+np.sin(np.arange(bars_n)*.42)+rng.normal(0,.24,bars_n)
    opening=np.r_[close[0],close[:-1]]
    bars=np.column_stack([opening,np.maximum(opening,close)+.19,
                          np.minimum(opening,close)-.21,close,rng.integers(100,900,size=bars_n)])
    anchors=np.arange(54,1060,6,dtype=np.int64);minutes=anchors+27_000_000
    states,slots=subject.project(bars,anchors,minutes,2022)
    assert {1,2}.issubset(slots.gate)
    for step in (1,2):
        index=slots.index[slots.gate.eq(step)][0]
        end=anchors[index]+step
        seen=states[states.minute.eq(minutes[index])].reset_index(drop=True)
        for future in (bars[:end],np.vstack([bars[:end],np.full_like(bars[end:],np.nan)])):
            one,clock=subject.project(future,anchors[index:index+1],minutes[index:index+1],2022)
            pd.testing.assert_frame_equal(one,seen)
            pd.testing.assert_frame_equal(clock,slots.iloc[index:index+1].reset_index(drop=True))
    assert set(subject.RISK_COLUMNS).issubset(states)


def test_unknown_signal_and_missing_geometry_are_distinct():
    rng=np.random.default_rng(97)
    m=1500+rng.normal(0,1,100)
    bars=np.column_stack([m,m+1,m-1,m,np.ones(100)*13])
    bars[80:]=np.nan
    z,s=subject.project(bars,np.array([80]),np.array([27_000_000]),2022)
    assert list(s.gate)==[-1] and z.empty
    z,s=subject.project(np.full_like(bars,np.nan),np.array([80]),np.array([27_000_000]),2022)
    assert list(s.gate)==[-2] and list(s.action)==[-1] and list(s.event)==[-1] and z.empty
