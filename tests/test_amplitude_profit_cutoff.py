from datetime import datetime,timezone
import os

import pandas as pd

from experiments.amplitude_trailing_v1.profit_finalize import complete_at,digest,independent_ranking


def test_cutoff_uses_only_closed_source_receipts_not_partial_or_newer_publications(tmp_path):
    due=datetime(2026,11,18,10,26,tzinfo=timezone.utc)
    for name,delta in [('trial_000.csv',-1),('trial_001.csv',1),('trial_002.partial',-1)]:
        f=tmp_path/name;f.write_text('content');t=int(due.timestamp())+delta;os.utime(f,(t,t))
    _,reason=complete_at(tmp_path,due,datetime(2026,11,18,9,tzinfo=timezone.utc));assert reason is None
    got,reason=complete_at(tmp_path,due,due)
    assert [p.name for p in got]==['trial_000.csv'] and reason=='10:26_UTC_cutoff'


def test_ranking_is_days_and_multiple_margins_not_sibling_gates(tmp_path):
    rows=[]
    for d,n in [('2025-12-02',1),('2026-01-09',100),('2026-02-02',2)]:
        for m in [0.,.04,.12]:
            for org,delta in [(True,1.),(False,-100000.)]:
                rows.append(dict(date=d,organizer=org,phase=0,margin=m,known=n,delta=(1-m)*delta*n))
    q=tmp_path/'trial_000.csv';pd.DataFrame(rows).to_csv(q,index=False)
    r=independent_ranking(tmp_path,dict(trials={q.name:digest(q)}))
    assert list(r.margin)==[0.,.04,.12] and abs(r.score.iloc[1]-.96)<1e-9
