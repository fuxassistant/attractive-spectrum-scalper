from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "research_results"
OUT = RESULTS / "small_take_player"
SEP = RESULTS / "poi_stall_transfer/map"
HIST_MAP = RESULTS / "poi_route_risk/map"
ARCH = ROOT / "data/derived/full_mbo_v1"
PRINTS = ROOT / "data/derived/trades_v1"
NS = 10**9
MS100 = NS // 10
STEP = NS // 20  # quoted BBO in 0.10, midpoint and two-lot average in 0.05
HISTORY = {r["date"]: r for r in json.loads((ARCH/"training_catalog.json").read_text())["captures"]
           if r["eligible"]}


def offers():
    cols = ["utc_date","signal_ns","symbol","scale","family","side","entry_ns"]
    old = pd.read_parquet(RESULTS/"gc_session_trend_20261124/data/opportunities.parquet",columns=cols)
    old = old[old.utc_date.ge("2026-04-01")]
    new = [pd.read_parquet(RESULTS/"frozen_entry_filter"/(n+".parquet"),columns=cols)
           for n in ("control_gc_only","gc_only")]
    frame = pd.concat([old,*new],ignore_index=True).rename(columns={"utc_date":"day"})
    assert not frame.duplicated(["day","signal_ns","scale","family"]).any()
    assert (frame.entry_ns-frame.signal_ns==MS100).all()
    frame["priority"] = (2*frame.scale.eq(2).astype(int)+frame.family.eq("trend2").astype(int))
    frame=frame.sort_values(["signal_ns","priority"]).reset_index(drop=True)
    frame["id"]=np.arange(len(frame))
    return frame


def is_sep(day):
    return day > "2026-09-01"


def folder(day):
    return (SEP if is_sep(day) else HIST_MAP)/day


def book(day):
    cols=["available_ns","bid_nano","ask_nano","bid_size","ask_size","valid","epoch"]
    path=(SEP/day if is_sep(day) else ARCH/"market"/HISTORY[day]["key"])/"quotes.parquet"
    q=pd.read_parquet(path,columns=cols)
    t=q.available_ns.to_numpy()
    assert np.all(np.diff(t)>=0)
    if (np.diff(t)==0).any():
        start=np.r_[0,np.flatnonzero(np.diff(t))+1]
        last=np.r_[start[1:]-1,len(t)-1]
        epoch=q.epoch.to_numpy()
        valid=np.logical_and.reduceat(q.valid.to_numpy(),start)&(epoch[start]==epoch[last])
        q=q.iloc[last].copy()
        q["valid"]=valid
    return q.reset_index(drop=True)
