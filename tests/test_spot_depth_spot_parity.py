import json

import numpy as np
import pandas as pd

from experiments.amplitude_trailing_v1 import spot_depth_spot_parity as parity


def test_positive_bbo_excludes_zero_and_tracks_current_provider_age():
    book={1:(True,1100,0,60),2:(True,1000,5,20),3:(True,1000,10,40),
          4:(False,1050,11,35),5:(False,1020,0,50)}
    assert parity.visible(book)==(1000,1050,40,35,1100,1020)
    t,adds,deleted=parity.parse_ops(b"65 +1:b:1015:0 -3 +4:a:1050:11")
    assert (t,adds,deleted)==(65,[(1,True,1015,0),(4,False,1050,11)],[3])


def test_spot_age_separate_for_each_side_and_reset(tmp_path,monkeypatch):
    day="2026-10-26";part=tmp_path/day;part.mkdir()
    (part/"quotes.csv").write_text("# t,s,b,a\n1000,800,100,120\n1100,900,105,0\n"
        "1200,1000,0,119\n7200,7000,0,125\n7300,7100,110,0\n")
    monkeypatch.setattr(parity,"DATA",tmp_path);monkeypatch.setattr(parity,"DATES",(day,))
    resets=pd.DataFrame({"time":[1000,7000],"type":["STREAMING","STREAMING"]})
    d,_,_,_=parity.direct(resets)
    g=np.array([1150,1199,7200,7350])
    selected=parity.asof(d,g)
    assert selected.qb.tolist()==[1100,1100,-1,7300]
    assert selected.qa.tolist()==[1000,1000,7200,7200]
    assert selected.valid.tolist()==[True,True,False,True]
    assert parity.direct_epoch(selected,g,resets).tolist()==[True,True,False,True]


def test_depth_hole_requires_turnover_and_equal_timestamp_uses_last_book(tmp_path,monkeypatch):
    day="2026-10-26";part=tmp_path/day;part.mkdir()
    seed=" ".join([f"+{n}:b:{1000-n}:4" for n in range(1,6)]+[f"+{n}:a:{1000+n}:4" for n in range(6,11)])
    lines=["1000 "+seed,"1000 +77:b:1001:0","1100 +8:a:1008:5","7200 +90:b:998:5",
           "7300 "+" ".join(f"-{n}" for n in [*range(1,11),77])+" +99:a:1010:2"]
    (part/"depth.csv").write_text("\n".join(lines)+"\n")
    monkeypatch.setattr(parity,"DATA",tmp_path);monkeypatch.setattr(parity,"DATES",(day,))
    ev=pd.DataFrame(dict(time=[1001],type=["STREAMING"]))
    tab,_,stats,seeds=parity.depth(ev)
    assert len(seeds)==1 and stats["gaps_gt5s"]==1
    assert tab.bid.tolist()==[999,999,999,998] and tab.all_bid.iloc[0]==1001
    assert tab.valid.tolist()==[1,1,0,1]
