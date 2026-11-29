"""Independently verify raw first passage, transaction prices and truncated contact features."""
import copy
import json

import numpy as np
import pandas as pd
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT,index_at
from .dataset import OUT,RES,SNAP,DayView,NS
from .direct_week import source
from .july_sensitivity import apply_recovered
from .touch_account import matrix
from .touch_visual import sample


def first_barrier(offset,segment,initial,cap):
    border=np.flatnonzero((np.abs(offset)>=cap-1e-8)|(segment!=initial))
    if not len(border):return 0,-1
    n=border[0]
    if segment[n]!=initial:return -1,-1
    return 1 if offset[n]>0 else 2,int(n)


def truncate(view,stamp):
    v=copy.copy(view)
    v.s=v.s[v.s.t<=stamp]
    v.marks=tuple(a[v.marks[0]<=stamp] for a in v.marks)
    v.visits=tuple(a[v.visits[0]<=stamp] for a in v.visits)
    if hasattr(v.flow,"t"):
        flow=copy.copy(v.flow)
        n=flow.t.searchsorted(stamp,"right")
        flow.t=flow.t[:n];flow.volume=flow.volume[:n+1];flow.delta=flow.delta[:n+1]
        v.flow=flow
    return v


def run():
    f,cal=source()
    pre=pd.read_parquet(OUT/"touch_prefixes.parquet")
    p=pd.read_parquet(OUT/"touch_races.parquet")
    cases=sample()
    selected=set(np.random.default_rng(15983).choice(cal.day,12,replace=False))|set(cases.day)
    ep=pd.read_parquet(RES/"session_poi_profile/episodes.parquet")
    ext=pd.read_parquet(RES/"sixhour_forward/inputs/contact_stream.parquet").query("bank=='clock'")
    ep=pd.concat([ep,ext],ignore_index=True)
    checked_races=checked_contacts=truncated=0
    for day in sorted(selected):
        native=tape(day);raw,tt,b0,a0,s0=native
        ix=np.flatnonzero(np.r_[tt[1:]!=tt[:-1],True])
        t,bb,aa,seg=tt[ix],b0[ix],a0[ix],s0[ix]
        mid=(bb+aa)/20.
        if day in set(cases.day):
            view=DayView(day,ep[ep.day.eq(day)],native)
            if day=="2026-07-03":apply_recovered(view,day)
        for r in f[f.day.eq(day)].itertuples():
            k=index_at(raw,t,seg,r.signal)
            end=t.searchsorted(r.deadline,"left")
            prefix=pre[pre.id.eq(r.id)].iloc[0]
            first=np.flatnonzero((np.abs(mid[k:end]-r.center)<=.5+1e-8)|(seg[k:end]!=seg[k]))
            j=-1
            if len(first):
                h=k+first[0];j=int(h) if seg[h]==seg[k] else -2
            else:
                last=index_at(raw,t,seg,r.deadline-1)
                if last<k or seg[last]!=seg[k]:j=-2
            expected=1 if j>=0 else (0 if j==-1 else -1)
            assert expected==prefix.contact_state
            checked_contacts+=1
            for row in p[p.id.eq(r.id)].itertuples():
                start=k if row.anchor=="original" else j
                ref=mid[start] if row.anchor!="edge" else r.center-r.side*.5
                offset=r.side*(mid[start:end]-ref)
                code,l=first_barrier(offset,seg[start:end],seg[start],row.radius)
                if code==0:
                    last=index_at(raw,t,seg,r.deadline-1)
                    if last<start or seg[last]!=seg[start]:code=-1
                assert code==row.status
                if code>=0:
                    when=r.deadline if code==0 else max(row.signal,t[start+l])
                    assert when==row.cross
                    open_ix=index_at(raw,t,seg,row.signal+LAT)
                    close_when=max(when,row.signal+LAT)+LAT
                    close_ix=index_at(raw,t,seg,close_when)
                    known=(row.signal+LAT<r.deadline and open_ix>=start and close_ix>=open_ix and
                           seg[start]==seg[open_ix] and seg[start]==seg[close_ix])
                    assert np.isfinite(row.continuation)==known
                    if known:
                        ret=(bb[close_ix]-aa[open_ix])/10. if r.side>0 else (bb[open_ix]-aa[close_ix])/10.
                        assert row.end==close_when and abs(row.continuation-ret)<1e-8
                checked_races+=1
            if r.id not in set(cases.id):continue
            stamp=int(prefix.contact);partial=truncate(view,stamp)
            snap,lanes=partial.encode(stamp,r.center,r.side,float(mid[j]))
            np.testing.assert_allclose(snap,prefix[["touch_"+x for x in SNAP]].to_numpy(dtype=float),equal_nan=True)
            assert [parts[1] for parts in lanes]==[prefix.touch_renko_count,prefix.touch_clock_count]
            old=mid[:j+1];k0=t.searchsorted(stamp-10*NS,"right")-1
            if k0>=0 and seg[k0]==seg[j]:
                np.testing.assert_allclose(prefix.drift10,r.side*(old[-1]-old[k0]),atol=1e-8)
            truncated+=1
    folds=pd.read_csv(OUT/"touch_model_folds.csv")
    assert (folds.last_maturity<folds.first_signal).all()
    edge=p[p.anchor.eq("edge")&p.radius.eq(3)].merge(pre,on=["id","day"]).merge(
        f.drop(columns=["signal"]),on=["id","day"],validate="one_to_one")
    tr=np.flatnonzero(edge.split.eq("train"))
    for kind in ["geometry","path","market"]:
        x=matrix(edge,kind,tr)
        changed=edge.copy()
        for col in ["continuation","recoil","cross","end","status","pnl4","ret","pnl_inf"]:
            changed[col]=np.where(edge.split.eq("train"),edge[col],99999.)
        np.testing.assert_array_equal(x,matrix(changed,kind,tr))
    receipt=dict(independent_raw_dates=len(selected),physical_contacts_checked=checked_contacts,
                 races_and_bbo_cash_checked=checked_races,strict_contact_prefixes=truncated,
                 model_folds=len(folds),three_future_poison_matrices_reproduced=True)
    (OUT/"touch_verification.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")


if __name__=="__main__":run()
