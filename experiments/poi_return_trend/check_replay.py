import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .events import OUT
from .path_replay import NS


def run():
    e=pd.read_parquet(OUT/"events.parquet")
    d=pd.read_parquet(OUT/"distances.parquet")
    two=d[d.radius==2].merge(e[["event_id","depart_ns","return_ns","return_status"]],validate="one_to_one")
    assert len(two)==(e.depart_ns>=0).sum()
    assert np.array_equal(two.stamp,two.depart_ns)
    assert (two.clock_result == two.return_status.replace({"GAP":"UNKNOWN","JUMP":"UNKNOWN"})).all()
    ret=two[two.clock_result=="RETURN"]
    assert np.array_equal(ret.observed_until,ret.return_ns)
    f=pd.read_parquet(OUT/"fills.parquet")
    known=f[f.known]
    np.testing.assert_allclose(known.pnl,known.side*(known.exit_px-known.entry_px))
    assert not f.duplicated(["event_id","side"]).any()
    assert (known.entry_ns==known.signal_ns+NS//10).all()
    led=pd.read_parquet(OUT/"retest_ledger.parquet")
    pay=led.merge(f[["event_id","side","signal_ns","exit_ns","known"]],on=["event_id","side"],validate="many_to_one")
    for key,g in pay.groupby(["day","policy"]):
        p=g.sort_values(["signal_ns","event_id"])
        assert (p.signal_ns.to_numpy()[1:]>=p.exit_ns.to_numpy()[:-1]).all(),key
    m=pd.read_parquet(OUT/"mirror_paths.parquet").query("horizon=='clock'")
    m=m.merge(d[["event_id","radius","clock_result"]],on=["event_id","radius"],validate="one_to_one")
    assert len(m)==len(d)
    assert ((m.original>=0)==(m.clock_result=="RETURN")).all()
    assert ((m.original==-1)==(m.clock_result=="NO_RETURN")).all()
    report=Path(__file__).with_name("REPORT_RU.md")
    links=re.findall(r"\]\(([^)]+)\)",report.read_text(encoding="utf8"))
    for name in links:
        assert (report.parent/name).is_file(),name
    record=dict(routes=len(e),two_dollar_departures=len(two),native_return_stamps=len(ret),
                known_counterfactual_settlements=len(known),ledger_checks=len(pay),
                mirror_paths_checked=len(m),report_links=len(links))
    (OUT/"replay_verification.json").write_text(json.dumps(record,indent=2),encoding="utf8")


if __name__=="__main__":
    run()
