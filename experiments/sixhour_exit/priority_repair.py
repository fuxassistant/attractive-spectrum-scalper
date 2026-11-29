"""Refresh sparse surviving replacement probes and native original statuses after the cutoff audit."""
import json
import numpy as np
import pandas as pd
from spectrum.market import queue
from .priority import ROOT,one
from .passive import DEST,sources


def run():
    meta=json.loads((DEST/'protocol.json').read_text());src=sources();changed=json.loads((DEST/'sparse_audit/verification.json').read_text())['full']['changed']
    days=set(changed)
    for day in meta['all_dates']:
        x=pd.read_parquet(ROOT/'days'/(day+'.parquet'))
        if (x.posted&x.status.eq('unresolved')).any():days.add(day)
    groups={}
    for day in sorted(days):
        r=src[day];groups.setdefault((r['archive'],r['member']),[]).append(r)
    changed_rows=0
    for (archive,member),items in groups.items():
        keys={r['key']:r['day'] for r in items};req=[{k:r[k] for k in ['key','route','first_ordinal','last_ordinal','records']} for r in items]
        for key,raw in queue.capture_tapes(archive,member,req,block_records=262144):
            day=keys[key];path=ROOT/'days'/(day+'.parquet');old=pd.read_parquet(path);one(day,raw);new=pd.read_parquet(path)
            old=old.set_index(['id','depth','mode']).sort_index();new=new.set_index(['id','depth','mode']).sort_index()
            changed_rows+=int((~(old.eq(new)|(old.isna()&new.isna())).all(axis=1)).sum())
    (ROOT/'sparse_verification.json').write_text(json.dumps(dict(replayed=sorted(days),changed_rows=changed_rows),indent=2))


if __name__=='__main__':run()
