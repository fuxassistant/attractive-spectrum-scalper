"""Reconcile the recovered July 3 signed native prints, retaining the initial pass."""
import json
import numpy as np
import pandas as pd
from .gru_stop_state import BASE,PRIMARY,ROOT,CANONICAL,one


def run():
    assert CANONICAL and ROOT!=PRIMARY; ROOT.mkdir(exist_ok=True)
    day='2026-07-03';old=pd.read_parquet(PRIMARY/'states.parquet');f=pd.read_parquet(BASE/'paths.parquet');origin=f[f.entry.isin(old.loc[old.day.eq(day),'entry'])]
    raw=pd.DataFrame(one((day,origin),[day])).sort_values('entry').reset_index(drop=True);prior=old[old.day.eq(day)].sort_values('entry').reset_index(drop=True)
    added=[f'{k}{w}' for k in ('vol','signed','prints','near') for w in (5,30,120)]
    for c in old.columns.difference(added):pd.testing.assert_series_equal(raw[c],prior[c],check_dtype=False)
    assert prior[added].isna().all().all();assert raw[[c for c in added if not c.startswith('near')]].notna().all().all()
    new=pd.concat([old[old.day.ne(day)],raw[old.columns]],ignore_index=True).sort_values('entry').reset_index(drop=True)
    new.to_parquet(ROOT/'states.parquet',index=False);receipt=json.loads((PRIMARY/'prefix_audit.json').read_text());receipt['supplemental_cutoff_check_date']=day
    (ROOT/'prefix_audit.json').write_text(json.dumps(receipt,indent=2));source=BASE.parent.parent/'sixhour_flow/july03/coverage.json';meta=json.loads(source.read_text())
    (ROOT/'source.json').write_text(json.dumps(dict(archive_day=day,symbol=meta['symbol'],capture=meta['capture'],prints=meta['trades'],contracts=meta['contracts'],
         stop_states=len(raw),additional_observed_values=int(raw[added].notna().sum().sum()),original_cash_targets_identical=True,changed_features=added),indent=2))


if __name__=='__main__':run()
