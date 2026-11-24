"""Causal XAUUSD M1 wall decisions and explicitly separate observation/censoring records."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import date, timedelta
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

from numba import njit
import numpy as np
import pandas as pd

from experiments.amplitude_trailing_v1.build import sha256, write_json
from experiments.amplitude_trailing_v1.spot_bars import SOURCE
from experiments.amplitude_trailing_v1.spot_learn import SLOT_FEATURES, UTC_FEATURES, timing
from experiments.amplitude_trailing_v1.spot_longlife_pilot import advance, step_visit


DEV_YEARS = tuple(range(2012, 2026))
RAW_COLUMNS = ['timestamp_ms', 'open', 'high', 'low', 'close', 'tick_volume']
BAR_COLUMNS = ['minute', 'open', 'high', 'low', 'close', 'tick_volume']
EPISODE_COLUMNS = ['birth_status', 'lower', 'upper', 'width', 'atr_birth', 'birth_position_w', 'birth_drift_w', 'birth_compression_w']
OBS_COLUMNS = ['end_minute', 'end_reason', 'first_unobserved_minute', 'available_minute']
EVENT_COLUMNS = ['episode_id', 'decision_minute', 'side', 'kind_code', 'signal_close', 'age_min', 'remaining_min',
    'position_w', 'prev_position_w', 'own_visits', 'opposite_visits', 'own_roundtrips', 'opposite_roundtrips',
    'own_literal_roundtrips', 'opposite_literal_roundtrips', 'center_crossings', 'minutes_since_own_visit',
    'minutes_since_opposite_visit', 'prior_own_visit_age', 'current_band_run', 'first_wall_same_side',
    'prior_outside_closes', 'basis_drift_6_w', 'signed_drift_12_w', 'near_inward_shift_w', 'far_inward_shift_w',
    'compression_w', 'atr10', 'atr_ratio', 'range_1_w', 'signed_body_w', 'tick_activity_ratio', 'travel_eff_8',
    'fraction_near_8', 'fraction_outside_8', 'room_center', 'room_after_cost', 'risk_to_stop', 'room_to_risk']
CLOCK_FEATURES = UTC_FEATURES + SLOT_FEATURES
N_EVENT_COLUMNS = len(EVENT_COLUMNS)
BIRTH_FEATURES = ['width', 'atr_birth', 'birth_position_w', 'birth_drift_w', 'birth_compression_w']
FEATURES = BIRTH_FEATURES + [x for x in EVENT_COLUMNS if x not in ('episode_id', 'decision_minute', 'signal_close')] + ['risk_unit', 'width_atr'] + CLOCK_FEATURES
ORIGIN_FEATURES = FEATURES
KIND = {0:'armed_band_visit', 1:'continued_band_contact', 2:'confirmed_inward_return'}
SPEC = dict(instrument='cTrader XAUUSD spot, timestamped minute OHLC and tick volume; source bar timestamps mark opening. The close is first observable at minute+1.',
    origins='UTC weekdays from 00:15 through 18:15 inclusive at 120m spacing. L/H = Q10/Q90 of preceding 48 complete closes; W>=0.20 and final prebirth close inside [L,H]. No future support filter on birth.',
    life='No redraw. End after 120m, first unobserved bar, two consecutive closes beyond the same wall by max(.20W,.50*birthATR,.15), or one beyond max(.60W,1.50*birthATR,.50).',
    entries='For each side, first armed visit to the band [-.20,.18]W, ongoing closed marks in that band, and first inward confirmation in [.22,.50]W after a visit. Rearm own visits after >=.35W inward. A jump beyond the centre cancels that contact. A close below -.20W abandons a pending recovery. Each candidate can be skipped; a player can take any first accepted candidate. Require decision+9 <= known clock deadline. No next-open availability test.',
    counters='Current close included. Visits are hysteretic. Roundtrip for a side requires own->opposite->own; both side counters maintained. Literal counters require closing on or beyond the actual wall within the 20% exterior band. Missing visit ages are -1 (never observed).',
    cash_reference='Reference cost .50 USD/oz round trip; distance is computed from the visible decision close, actual fill price remains unknown. Target centre, stop .10W exterior, risk_unit=max(.20,.25W), max holding 9m.',
    separation='episodes: birth-time rows including invalid clocks. events: decisions from observed closes. observation: later end/gap ledger; forbidden in current X. bars: observed raw minute bars only, missing minutes are absent. No simulator, net, position outcome or external label reader.',
    terminal='end_reason -1 invalid birth, 0 time limit, 1 confirmed lower break, 2 upper break, 3 missing observation. end_minute absolute first minute without assured active path; for gaps it is the missing bar open, available_minute=first_unobserved_minute+1. Earliest known normal closure is a close or deadline.',
    calendar='Local nominal slots only, DST-aware Tokyo/Shanghai/London/New York; regular clocks are not promises of a release or open holiday. Absolute minute IDs in UTC.')


@njit(cache=True)
def trailing_atr(bars, stop):
    result = 0.
    for k in range(stop-10, stop):
        h, l, prev = bars[k,1], bars[k,2], bars[k-1,3]
        result += .1 * max(h-l, abs(h-prev), abs(l-prev))
    return result


@njit(cache=True)
def micro(bars, t, side, edge, width):
    c = bars[t-11:t+1,3]
    p = side * (c-edge) / width
    near = np.quantile(p[6:],.10) - np.quantile(p[:6],.10)
    far = np.quantile(p[:6],.90) - np.quantile(p[6:],.90)
    travel = np.abs(np.diff(p[-8:])).sum()
    eff = abs(p[-1]-p[-8]) / max(.001,travel)
    ticks = bars[t,4] / max(1.,np.mean(bars[t-10:t,4]))
    return (p[-1]-p[-7], p[-1]-p[0], near, far, near+far, eff, ticks,
            np.mean((p[-8:]>=-.20)&(p[-8:]<=.18)), np.mean(p[-8:]<0))


@njit(cache=True)
def scan_events(bars, start_minute, grid):
    episodes = np.full((len(grid),8),np.nan)
    observation = np.full((len(grid),4),-1,np.int64)
    events = np.empty((len(grid)*222,N_EVENT_COLUMNS),np.float64)
    n = 0
    for i, birth in enumerate(grid):
        t = birth-start_minute
        hist = bars[t-48:t]
        episodes[i,0] = 1
        observation[i,0] = observation[i,3] = birth
        if len(hist)!=48 or not np.isfinite(hist).all():
            continue
        lo, hi = np.quantile(hist[:,3],.10), np.quantile(hist[:,3],.90)
        width = hi-lo
        atr0 = trailing_atr(bars,t)
        episodes[i,1:5] = np.array([lo,hi,width,atr0])
        if width < .20:
            episodes[i,0]=2
            continue
        old_close = hist[-1,3]
        initial = (old_close-lo)/width
        episodes[i,5] = initial
        episodes[i,6] = (hist[-1,3]-hist[0,3])/width
        episodes[i,7] = (np.ptp(hist[:24,3])-np.ptp(hist[24:,3]))/width
        if old_close < lo or old_close > hi:
            episodes[i,0]=3
            continue
        episodes[i,0] = 0
        expiry = birth+120
        observation[i,0],observation[i,1],observation[i,3] = expiry,0,expiry
        a,b = initial>=.35,initial<=.65
        la,lb = a,b
        state = np.zeros(2,np.int64); circuits = np.zeros(2,np.int64)
        ls = np.zeros(2,np.int64); literal = np.zeros(2,np.int64)
        active = np.zeros(2,np.bool_); visits = np.zeros(2,np.int64); run = np.zeros(2,np.int64)
        last_visit = np.full(2,-1,np.int64); prior_visit = np.full(2,-1,np.int64)
        mid = -1 if initial<=.4 else 1 if initial>=.6 else 0
        crossings=first_side=last_exterior=outside_closes=0
        arm_margin = max(.20*width,.5*atr0,.15)
        escape_margin = max(.60*width,1.5*atr0,.50)
        for j in range(120):
            idx=t+j; minute=birth+j; decision=minute+1; bar=bars[idx]
            if not np.isfinite(bar).all():
                observation[i] = np.array([minute,3,minute,decision]);break
            close=bar[3];escaped=max(lo-close,close-hi)
            exterior=1 if lo-close>=arm_margin else -1 if close-hi>=arm_margin else 0
            if escaped>=escape_margin or (exterior!=0 and last_exterior==exterior):
                observation[i]=np.array([decision,1 if close<lo else 2,-1,decision]);break
            last_exterior=exterior
            u=(close-lo)/width
            side_mid=-1 if u<=.4 else 1 if u>=.6 else 0
            if side_mid:
                crossings+=int(mid!=0 and mid!=side_mid);mid=side_mid
            visit,a,b=step_visit(u,a,b);line,la,lb=step_visit(u,la,lb,True)
            if visit and first_side==0:first_side=visit
            for h in range(2):
                sign=1 if h==0 else -1
                if visit:state[h],circuits[h]=advance(sign,visit,state[h],circuits[h])
                if line:ls[h],literal[h]=advance(sign,line,ls[h],literal[h])
            if visit:
                h=0 if visit==1 else 1
                prior_visit[h]=last_visit[h];last_visit[h]=decision;visits[h]+=1
            outside_closes+=int(u<0 or u>1)
            for h in range(2):
                sign=1 if h==0 else -1;other=1-h;edge=lo if h==0 else hi
                pos=sign*(close-edge)/width;kind=-1
                if visit==sign:
                    active[h]=True;run[h]=1;kind=0
                elif active[h] and -.20<=pos<=.18:
                    run[h]+=1;kind=1
                elif active[h] and pos>=.22:
                    if pos<=.5:kind=2
                    active[h]=False;run[h]=0
                else:
                    run[h]=0
                    if pos<-.20:active[h]=False
                if kind<0 or decision+9>expiry:continue
                d6,d12,near,far,compression,eff,ticks,dwell,outside=micro(bars,idx,sign,edge,width)
                atr=trailing_atr(bars,idx+1);room=(.5-pos)*width;stop=(pos+.10)*width
                since=decision-last_visit[h] if last_visit[h]>=0 else -1
                other_since=decision-last_visit[other] if last_visit[other]>=0 else -1
                prior_age=decision-prior_visit[h] if prior_visit[h]>=0 else -1
                events[n]=np.array([birth,decision,sign,kind,close,j+1,expiry-decision,pos,sign*(old_close-edge)/width,
                    visits[h],visits[other],circuits[h],circuits[other],literal[h],literal[other],crossings,since,other_since,prior_age,
                    run[h],int(first_side==sign),outside_closes,d6,d12,near,far,compression,atr,atr/max(.01,atr0),
                    (bar[1]-bar[2])/width,sign*(close-bar[0])/width,ticks,eff,dwell,outside,room,room-.50,stop,
                    (room-.50)/max(.10,stop+.50)])
                n+=1
            old_close=close
    return episodes,events[:n].copy(),observation


def as_bars(raw: pd.DataFrame, allow_empty=False) -> pd.DataFrame:
    """Validate the source before treating an opening timestamp as a UTC minute."""
    if 'minute' in raw:
        bars=raw[BAR_COLUMNS].copy()
    else:
        stamp=raw.timestamp_ms.to_numpy(dtype=np.int64)
        if np.any(stamp%60000):raise ValueError('Off-grid source bar')
        bars=raw[RAW_COLUMNS[1:]].copy();bars.insert(0,'minute',stamp//60000)
    if bars.empty:
        if not allow_empty:raise ValueError('No observed bars')
        return pd.DataFrame({k:pd.Series(dtype='int64' if k=='minute' else 'float64') for k in BAR_COLUMNS})
    marks=bars[['open','high','low','close','tick_volume']].to_numpy(float)
    if np.any(np.diff(bars.minute)<=0) or not np.isfinite(marks).all():raise ValueError('Missing field or non-monotone data')
    if (bars.high<bars[['open','low','close']].max(axis=1)).any() or (bars.low>bars[['open','high','close']].min(axis=1)).any() or (bars.tick_volume<0).any():
        raise ValueError('Invalid OHLC or tick volume')
    return bars.reset_index(drop=True)


def schedule(days):
    values=pd.DatetimeIndex(pd.to_datetime(list(days),utc=True)).normalize().sort_values().unique()
    weekdays=values[values.weekday<5]
    unix_days=np.asarray(weekdays.as_unit('ns').asi8)//86_400_000_000_000
    return (unix_days[:,None]*1440+np.arange(15,1096,120)).ravel().astype(np.int64)


def make_year(raw, grid=None, history=None):
    """Return bars, birth-time episode table, candidate-time X, and privileged observation ledger.

    ``grid`` is in UTC Unix minutes. Optional history supplies only formation bars preceding the requested raw year.
    """
    bars=as_bars(raw,allow_empty=grid is not None)
    if grid is None:
        dates=pd.to_datetime(bars.minute.iloc[[0,-1]],unit='m',utc=True).dt.normalize()
        grid=schedule(pd.date_range(dates.iloc[0],dates.iloc[1],freq='D'))
    grid=np.asarray(grid,dtype=np.int64)
    if not len(grid) or (len(grid)>1 and np.any(np.diff(grid)<120)):
        raise ValueError('A year requires at least one scheduled nonoverlapping two-hour episode')
    source=bars
    if history is not None and len(history):
        prefix=as_bars(history)
        first_observable=bars.minute.min() if len(bars) else grid[0]
        if prefix.minute.max()>=first_observable:raise ValueError('History must strictly precede requested source bars')
        source=pd.concat([prefix,bars],ignore_index=True)
    start=int(grid[0])-48;last=int(grid[-1])+120
    dense=np.full((last-start+1,5),np.nan)
    slice_=source[source.minute.between(start,last)]
    dense[slice_.minute.to_numpy()-start]=slice_[BAR_COLUMNS[1:]].to_numpy(float)
    org,rows,terminal=scan_events(dense,start,grid)
    ep=pd.DataFrame(org,columns=EPISODE_COLUMNS);ep.insert(0,'episode_id',grid);ep['start_minute']=grid;ep['deadline_minute']=grid+120
    ep['birth_status']=ep.birth_status.astype('int8')
    obs=pd.DataFrame(terminal,columns=OBS_COLUMNS);obs.insert(0,'episode_id',grid)
    x=pd.DataFrame(rows,columns=EVENT_COLUMNS)
    for col in ('episode_id','decision_minute','side','kind_code','age_min','remaining_min'):
        x[col]=x[col].astype('int64')
    x=x.merge(ep,on='episode_id',how='left',validate='m:1')
    x.insert(0,'event_id',2*x.decision_minute+(x.side==-1).astype('int64'))
    x['signal_bar_minute']=x.decision_minute-1;x['fill_minute']=x.decision_minute
    x['risk_unit']=np.maximum(.20,.25*x.width);x['width_atr']=x.width/np.maximum(.01,x.atr10)
    x['stop_price']=np.where(x.side==1,x.lower-.10*x.width,x.upper+.10*x.width)
    x['target_price']=(x.lower+x.upper)/2;x['hold_min']=9
    if len(x):x=pd.concat([x,pd.DataFrame(timing(x.decision_minute.to_numpy()),columns=CLOCK_FEATURES,index=x.index)],axis=1)
    else:x=pd.concat([x,pd.DataFrame(columns=CLOCK_FEATURES,index=x.index,dtype='float32')],axis=1)
    if x.event_id.duplicated().any() or not x.decision_minute.is_monotonic_increasing or (len(x) and not np.isfinite(x[FEATURES].to_numpy(float)).all()):
        raise ValueError('Candidate chronology, completeness, or uniqueness failure')
    return bars,ep,x,obs


@contextmanager
def open_raw(source,member):
    if source.suffix.lower()=='.zip':
        with ZipFile(source) as z,z.open(member) as stream:yield stream
    else:
        with source.open('rb') as stream:yield stream


def load_buffer(buf):
    buf.seek(0)
    return pd.read_csv(buf,usecols=RAW_COLUMNS)


def source_years(source,member,first,last):
    """Only decode numeric bars inside the permitted date range; check ISO year first."""
    with open_raw(source,member) as stream:
        header=stream.readline();current=None;buf=None;digest=None
        for line in stream:
            y=int(line[:4])
            if y>last:break
            if y<first:continue
            if y!=current:
                if buf is not None:yield current,load_buffer(buf),digest.hexdigest()
                current=y;buf=io.BytesIO();buf.write(header);digest=hashlib.sha256(header)
            buf.write(line);digest.update(line)
        if buf is not None:yield current,load_buffer(buf),digest.hexdigest()


def save_year(out,year,raw,grid,history,source_hash):
    folder=out/str(year);folder.mkdir(exist_ok=True)
    counts={};hashes={}
    bars,ep,events,obs=make_year(raw,grid=grid,history=history)
    for label,table in [('bars',bars),('episodes',ep),('events',events),('observation',obs)]:
        path=folder/(label+'.parquet');tmp=folder/(label+'.tmp')
        table.to_parquet(tmp,index=False,compression='zstd');tmp.replace(path)
        hashes[label]=sha256(path);counts[label]=len(table)
    rec=dict(year=year,counts=counts,hashes=hashes,source_rows_sha256=source_hash,
        eligible_births=int((ep.birth_status==0).sum()),episodes_with_events=int(events.episode_id.nunique()),
        first_source_minute=int(bars.minute.min()),last_source_minute=int(bars.minute.max()))
    # A checkpoint becomes visible only after its four data files have closed and their hashes are known.
    tmp=folder/'complete.tmp';write_json(tmp,rec);tmp.replace(folder/'complete.json')
    print('Event inputs',year,len(events),'candidates,',len(ep),'origins',flush=True)
    return rec


def initialize(out,source,member,mode,freeze=None,dates=None):
    out.mkdir(parents=True,exist_ok=True)
    receipt=dict(spec=SPEC,kind=KIND,features=FEATURES,birth_features=BIRTH_FEATURES,clock_features=CLOCK_FEATURES,
        code_sha256=sha256(Path(__file__)),source=str(source.resolve()),member=member,mode=mode,
        freeze_sha256=sha256(freeze) if freeze is not None else None,dates=dates,dev_years=list(DEV_YEARS) if mode=='development' else None)
    path=out/'protocol.json'
    # Compare the canonical JSON representation, including integer KIND keys serialized as strings.
    if path.exists() and json.loads(path.read_text(encoding='utf8'))!=json.loads(json.dumps(receipt)):
        raise ValueError('Existing destination belongs to a different source, protocol or freeze')
    write_json(path,receipt)


def build_dev(source,member,out):
    initialize(out,source,member,'development');notes=[];tail=None
    for y,raw,digest in source_years(source,member,DEV_YEARS[0],DEV_YEARS[-1]):
        dest=out/str(y)/'complete.json'
        if dest.exists():
            rec=json.loads(dest.read_text(encoding='utf8'))
            if rec['source_rows_sha256']!=digest:raise ValueError('Development source rows changed since checkpoint')
        else:rec=save_year(out,y,raw,None,tail,digest)
        notes.append(rec);tail=raw.tail(48).copy()
    if [rec['year'] for rec in notes]!=list(DEV_YEARS):raise ValueError('Incomplete development years')
    write_json(out/'complete.json',dict(status='DEVELOPMENT_X_COMPLETE',protocol=sha256(out/'protocol.json'),years=notes))


def build_test(source,member,out,freeze,dates_file):
    artifact=json.loads(freeze.read_text(encoding='utf8'))
    if not isinstance(artifact,dict) or artifact.get('status')!='FROZEN_BEFORE_TEST':raise ValueError('A FROZEN_BEFORE_TEST model/policy receipt is required for test X')
    calendar=json.loads(dates_file.read_text(encoding='utf8'))
    raw_dates=calendar['extended'] if isinstance(calendar,dict) else calendar
    accepted=sorted({date.fromisoformat(s) for s in raw_dates})
    if not accepted or len(accepted)!=len(raw_dates) or min(accepted).year<=DEV_YEARS[-1] or any(d.weekday()>=5 for d in accepted):
        raise ValueError('Provide explicit unique UTC weekday test dates after the development years')
    # Read only each named day plus the preceding UTC 23:27..23:59, sufficient for the 00:15 birth.
    date_set={d.isoformat().encode() for d in accepted};last_date=max(date_set);prefix_dates={(d-timedelta(days=1)).isoformat().encode() for d in accepted}
    initialize(out,source,member,'post_freeze_X_only',freeze,[d.isoformat() for d in accepted]);buffers={};digests={}
    with open_raw(source,member) as stream:
        header=stream.readline()
        for line in stream:
            key=line[:10]
            if key>last_date:break
            if key not in date_set and (key not in prefix_dates or line[11:16]<b'23:27'):continue
            if key not in buffers:buffers[key]=io.BytesIO();buffers[key].write(header);digests[key]=hashlib.sha256(header)
            buffers[key].write(line);digests[key].update(line)
    notes=[]
    for year in sorted({d.year for d in accepted}):
        days=[d for d in accepted if d.year==year];keys=[d.isoformat().encode() for d in days]
        observed_days=[load_buffer(buffers[k]) for k in keys if k in buffers]
        raw=pd.concat(observed_days,ignore_index=True) if observed_days else pd.DataFrame(columns=RAW_COLUMNS)
        # A non-consecutive selected date may need its own preceding minute bars in the dense calculation,
        # but only actual named trading-day bars should be returned, so compute per day then merge the X tables.
        tables=[[] for _ in range(4)];source_lineage={}
        for day,key in zip(days,keys):
            prev=(day-timedelta(days=1)).isoformat().encode();history=load_buffer(buffers[prev]).tail(48) if prev in buffers else None
            day_raw=load_buffer(buffers[key]) if key in buffers else pd.DataFrame(columns=RAW_COLUMNS)
            for target,table in zip(tables,make_year(day_raw,schedule([day]),history)):
                target.append(table)
            source_lineage[day.isoformat()]=dict(rows=len(day_raw),sha256=digests[key].hexdigest() if key in digests else None,
                 prefix_date=prev.decode(),prefix_present=prev in buffers)
        folder=out/str(year);folder.mkdir(exist_ok=True);counts={};hashes={}
        for label,grp in zip(('bars','episodes','events','observation'),tables):
            frame=pd.concat(grp,ignore_index=True);path=folder/(label+'.parquet');frame.to_parquet(path,index=False,compression='zstd');hashes[label]=sha256(path);counts[label]=len(frame)
        rec=dict(year=year,counts=counts,hashes=hashes,actual_dates=[d.isoformat() for d in days],source_by_date=source_lineage,
             first_source_minute=int(raw.timestamp_ms.min()//60000) if len(raw) else None,last_source_minute=int(raw.timestamp_ms.max()//60000) if len(raw) else None)
        write_json(folder/'complete.json',rec);notes.append(rec)
    write_json(out/'complete.json',dict(status='POST_FREEZE_X_ONLY',protocol=sha256(out/'protocol.json'),freeze=sha256(freeze),dates_receipt=sha256(dates_file),years=notes))


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='mode',required=True)
    for name in ('development','post-freeze'):
        c=sub.add_parser(name);c.add_argument('out',type=Path);c.add_argument('--source',type=Path,default=SOURCE);c.add_argument('--member',default='xauusd_m1_full.csv')
        if name=='post-freeze':c.add_argument('--freeze',type=Path,required=True);c.add_argument('--dates-file',type=Path,required=True)
    a=p.parse_args()
    if a.mode=='development':build_dev(a.source,a.member,a.out)
    else:build_test(a.source,a.member,a.out,a.freeze,a.dates_file)


if __name__=='__main__':main()
