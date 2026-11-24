"""Apply the identical frozen event builder to a short, explicitly price-verified external window."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.amplitude_trailing_v1.build import sha256, write_json
from . import events


def make_external_window(bars: pd.DataFrame, birth_minutes=None):
    """Use every regular birth whose 48m prehistory and 120m life are within the outer source bounds.

    Missing rows *inside* those bounds stay missing. The generator handles them at observation time. An explicit
    grid is checked against the eligible schedule so that an episode cannot be excluded because of an internal gap.
    """
    history=events.as_bars(bars)
    first,last=int(history.minute.iloc[0]),int(history.minute.iloc[-1])
    dates=pd.date_range(pd.to_datetime(first,unit='m',utc=True).normalize(),pd.to_datetime(last,unit='m',utc=True).normalize(),freq='D')
    regular=events.schedule(dates)
    eligible=regular[(regular-48>=first)&(regular+120<=last+1)]
    if birth_minutes is not None:
        supplied=np.asarray(birth_minutes,dtype=np.int64)
        if supplied.ndim!=1 or len(np.unique(supplied))!=len(supplied) or not np.isin(supplied,regular).all():
            raise ValueError('Explicit births must be unique regular UTC origins in this source window')
        valid=supplied[(supplied-48>=first)&(supplied+120<=last+1)]
        if not np.array_equal(np.sort(valid),eligible):raise ValueError('Explicit births omit a scheduled window-eligible origin')
    if not len(eligible):raise ValueError('No full scheduled birth window fits inside the externally supplied time coverage')
    return events.make_year(history,eligible)


def build_external(source,freeze,qa,out,births=None):
    if json.loads(freeze.read_text(encoding='utf8')).get('status')!='FROZEN_BEFORE_TEST':
        raise ValueError('A frozen pre-test policy receipt is required')
    audit=json.loads(qa.read_text(encoding='utf8'))
    if not isinstance(audit,dict) or audit.get('status')!='PASS':raise ValueError('A passing external price/source QA receipt is required')
    if audit.get('bars_sha256')!=sha256(source):raise ValueError('External bars do not match the approved price/source QA receipt')
    # Keep this entry point independent of the cTrader archive. No test-source access occurs before the two receipts.
    raw=pd.read_parquet(source,columns=events.BAR_COLUMNS)
    grid=json.loads(births.read_text(encoding='utf8')) if births is not None else None
    tables=make_external_window(raw,grid);year_values=pd.to_datetime(tables[1].episode_id,unit='m',utc=True).dt.year.unique()
    if len(year_values)!=1 or int(year_values[0])<=events.DEV_YEARS[-1]:raise ValueError('Expected a distinct post-development external source year')
    year=int(year_values[0]);out.mkdir(parents=True,exist_ok=False);folder=out/str(year);folder.mkdir()
    hashes={};counts={}
    for key,frame in zip(('bars','episodes','events','observation'),tables):
        path=folder/(key+'.parquet');frame.to_parquet(path,index=False,compression='zstd');hashes[key]=sha256(path);counts[key]=len(frame)
    note=dict(year=year,hashes=hashes,counts=counts,first_source_minute=int(raw.minute.min()),last_source_minute=int(raw.minute.max()),
        eligible_births=int(tables[1].birth_status.eq(0).sum()),episodes_with_events=tables[2].episode_id.nunique(),
        rule='birth-48 >= first source minute, birth+120 <= last source minute+1; all qualifying UTC weekday origins, including interior gaps')
    write_json(folder/'complete.json',note)
    write_json(out/'complete.json',dict(status='EXTERNAL_WINDOW_POST_FREEZE_X_ONLY',years=[note],source=sha256(source),freeze=sha256(freeze),
        source_qa=sha256(qa),core_code=sha256(Path(events.__file__)),window_code=sha256(Path(__file__)),
        explicit_births=sha256(births) if births is not None else None))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--freeze',type=Path,required=True);p.add_argument('--qa',type=Path,required=True);p.add_argument('--births-file',type=Path)
    args=p.parse_args();build_external(args.source,args.freeze,args.qa,args.out,args.births_file)
