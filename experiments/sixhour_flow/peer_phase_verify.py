"""Cross-check reproduced reports and admissions against the current reviewed artifacts."""
import hashlib
import json
import re

import numpy as np
import pandas as pd

from experiments.sixhour_lab.phase_range_minutes import SAVE
from .peer_phase_native import DEST


def run():
    report=(DEST/'REPORT_RU.md').read_text(encoding='utf8');links=re.findall(r'\]\(([^)]+)\)',report)
    assert all((DEST/link).is_file() for link in links)
    minute=json.loads((DEST/'minute_and_hybrid_receipt.json').read_text());assert minute['tail_gap_count']==0
    new=[v for v in minute['admissions'] if v['name']=='hybrid_phase_offers_v2.parquet'][0]
    assert new['common']==161 and new['cash_mismatch']==0 and new['missing']==new['extra']==[]
    spot=json.loads((DEST/'spot_native_receipt.json').read_text());assert spot['offers']==150 and spot['status_discrepancy']==0 and not any(spot['field_discrepancies'].values())
    q=pd.read_parquet(DEST/'hybrid_native_receipts.parquet');current=pd.read_parquet(SAVE/'hybrid_selected.parquet');current=current[current['mode']=='normal']
    order=['parent','policy','date','signal_ns'];fields=order+['mode','net','ticket','close_ns','side']
    assert current[fields].sort_values(order).reset_index(drop=True).equals(q[fields].sort_values(order).reset_index(drop=True))
    assert len(q)==4366 and np.isclose(q.net,q.native,rtol=0,atol=1e-8,equal_nan=True).all()
    cal=pd.read_csv(DEST/'hybrid_calendar.csv').rename(columns={'actor':'parent','sum':'net','median':'median_week'});cal['calendar']=cal.calendar.map({'parent':'actor_source','weekdays':'session_weekdays'})
    source=pd.read_csv(SAVE/'hybrid_scores.csv');source=source[source.period=='summer'];panel=source.merge(cal,on=['parent','calendar','policy'],validate='one_to_one',suffixes=('_source','_peer'))
    assert len(panel)==len(cal)==24
    for k in ('net','median_week','known_weeks','low','high'):
        assert np.isclose(panel[k+'_source'],panel[k+'_peer'],rtol=0,atol=1e-7,equal_nan=True).all(),k
    caps=sorted({link for link in links if not link.endswith('.md')});hashes={name:hashlib.sha256((DEST/name).read_bytes()).hexdigest() for name in caps}
    (DEST/'verification.json').write_text(json.dumps(dict(report_links=len(links),calendar_comparisons=len(panel),same_native_rows=len(q),sha256=hashes),indent=2),encoding='utf8')


if __name__=='__main__':run()
