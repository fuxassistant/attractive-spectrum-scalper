"""Independent one-account arithmetic and causal-prefix checks for range-game research."""
from pathlib import Path
import json
import numpy as np
import pandas as pd


def audit_slot(slot, start_index, result, mode="learned"):
    """Validate a completed replay against reference opens and the leg's entry-wall stop."""
    prev = None
    money = 0.
    switches = 0
    open_marks = slot["opens"]
    count = 0
    for tr in result["trades"]:
        a, b, side = int(tr["entry"]), int(tr["exit"]), int(tr["side"])
        assert 0 <= a < b <= 120 and b-a <= 9 and side in (-1, 1)
        assert slot["valid"][a] and slot["touch"][a] == side
        assert start_index is not None and a >= start_index
        if prev is None:
            assert a == start_index
        else:
            assert a >= prev["exit"]
            if a == prev["exit"]:
                assert side == -prev["side"]
                np.testing.assert_allclose(tr["entry_price"],prev["exit_price"],rtol=0,atol=1e-8)
                switches += 1
        lo, hi = slot["lower"][a], slot["upper"][a]
        stop = lo-.1*(hi-lo) if side==1 else hi+.1*(hi-lo)
        paid, sold = open_marks[[a,b]]
        gain = float(side*(sold-paid))
        assert np.isfinite([paid,sold,stop]).all()
        np.testing.assert_allclose([tr["entry_price"],tr["exit_price"],tr["stop"],tr["gross"],tr["net"]],
                                   [paid,sold,stop,gain,gain-.50],rtol=0,atol=1e-7)
        money += gain-.50
        count += 1
        prev = tr
    assert result["n"] == count
    if result["unknown"]:
        assert np.isnan(result["net"])
    else:
        np.testing.assert_allclose(result["net"],money,rtol=0,atol=1e-7)
    if mode=="hard":
        assert count <= 1
    return {"legs":count,"switches":switches,"unresolved":int(result["unknown"]),"known_closed_net":money}


def audit_prefix(slot, start_index, manager, mode="learned"):
    """Poison all state and fills after a decision and compare the past action/trade prefix."""
    from .manager import replay
    if start_index is None or start_index < 0:
        return 0
    ref = replay(slot,start_index,manager,mode=mode)
    cuts = sorted({start_index,min(119,start_index+5),min(119,start_index+24)})
    for cut in cuts:
        alt = {k:v.copy() if isinstance(v,np.ndarray) else v for k,v in slot.items()}
        for k in ("lower","upper","opens","signal_close"):
            if k in alt:
                alt[k][cut+1:] = np.nan
        alt["x"][cut+1:] = 0
        alt["valid"][cut+1:] = False
        alt["touch"][cut+1:] = 0
        test = replay(alt,start_index,manager,mode=mode)
        def past(book):
            return ([r for r in book.get("actions",[]) if r["t"] <= cut],
                    [r for r in book["trades"] if r["exit"] <= cut])
        assert past(ref)==past(test), (slot["episode_id"],cut)
    return len(cuts)


def audit_market_data():
    """Audit real clocks, UTC-day context, rolling walls, fast/slow VWAP and source availability."""
    from .state import assemble,FEATURES
    from experiments.amplitude_player_v1 import learner
    rows = []
    for year in (2019,2024,2025):
        bars = pd.read_parquet(learner.EVENT_ROOT/str(year)/"bars.parquet")
        for date in (f"{year}-05-15",f"{year}-09-05"):
            day = pd.Timestamp(date,tz="UTC").value//60_000_000_000
            # The history covers a prior week so weekday features can be checked at weekend boundaries.
            part = bars[bars.minute.between(day-7*1440,day+1440)].reset_index(drop=True)
            birth = day+12*60+15
            full = assemble(part,np.array([birth]))[0]
            for t in (0,17,38,97):
                if not full["valid"][t]:
                    continue
                now = birth+t
                history = part[part.minute < now].reset_index(drop=True)
                limited = assemble(history,np.array([birth]))[0]
                for k in ("x","lower","upper","touch","valid","signal_close"):
                    np.testing.assert_allclose(full[k][:t+1],limited[k][:t+1],equal_nan=True,rtol=1e-6,atol=1e-6)
                obs = history.iloc[-1]
                assert obs.minute==now-1 and np.isnan(limited["opens"][t])
                lo,hi = np.quantile(history.iloc[-49:-1].close,[.1,.9])
                np.testing.assert_allclose([lo,hi],[full["lower"][t],full["upper"][t]],atol=1e-8)
                w = hi-lo
                feature = dict(zip(FEATURES,full["x"][t]))
                for win in (3,15,60):
                    seq = history.tail(win)
                    if seq.minute.diff().max()>1 or not seq.tick_volume.sum():
                        continue
                    typical = seq[["high","low","close"]].mean(axis=1)
                    vw = np.average(typical,weights=seq.tick_volume)
                    np.testing.assert_allclose(feature[f"vwap_gap{win}"],(obs.close-vw)/w,atol=1e-5)
                rows.append(dict(year=year,cut=int(now),prefix_steps=t+1))
    if len(rows)<8:
        raise AssertionError("Insufficient traded market prefixes")
    return rows


def audit_policy_data():
    """Trained-policy audit on observed clocks with every later market state removed."""
    import joblib
    from . import state,manager,admission
    out=Path("research_results/range_game_v1")
    model=joblib.load(out/"manager_full.joblib")
    gate=joblib.load(out/"admission_all.joblib")
    slots=state.load_year(2024)
    onsets,starts=admission.decide(slots,gate,active=True)
    live=np.flatnonzero(starts>=0)
    if len(live)==0:
        return dict(active_slots=0)
    indices=live[np.unique(np.linspace(0,len(live)-1,min(len(live),32)).astype(int))]
    selected=[]
    rows=[]
    for i in indices:
        slot=slots[i]
        start=int(starts[i])
        assert 0<=onsets[i]<start<=111
        for cut in sorted({int(onsets[i]),start-1,start,min(119,start+5)}):
            prefix={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in slot.items()}
            prefix["valid"][cut+1:]=False
            prefix["touch"][cut+1:]=0
            prefix["x"][cut+1:]=0
            selected.append((prefix,start if start<=cut else -1))
        book=manager.replay(slot,start,model)
        ledger=audit_slot(slot,start,book)
        tested=audit_prefix(slot,start,model)
        rows.append(dict(episode_id=slot["episode_id"],start=start,activation=int(onsets[i]),
                         cuts=tested,actions=book["actions"],**ledger))
    _,truncated_starts=admission.decide([s for s,_ in selected],gate,active=True)
    np.testing.assert_array_equal(truncated_starts,[expected for _,expected in selected])
    return dict(active_slots=len(indices),start_prefixes=len(truncated_starts),
                management_prefixes=sum(r["cuts"] for r in rows),examples=rows)

def grade_legs(tr, slot):
    """Reference V1 strict/favorable grades from the observed open/close path."""
    a,b,side=int(tr.entry),int(tr.exit),int(tr.side)
    marks=np.column_stack([slot["opens"][a:b],slot["signal_close"][a+1:min(b+1,120)]]) if b<120 else None
    if marks is None:
        # At the last slot boundary the close at decision 120 is outside
        # signal_close's [0,119] storage; look it up by absolute clock below.
        signal=np.r_[slot["signal_close"][a+1:120],slot["expiry_signal_close"]]
        marks=np.column_stack([slot["opens"][a:b],signal])
    path=side*(np.r_[marks.ravel(),slot["opens"][b]]-slot["opens"][a])
    known=bool(np.isfinite(path).all())
    if not known:
        return np.nan,np.nan,np.nan,np.nan
    mae=max(0.,-path.min())
    giveback=(np.maximum.accumulate(path)-path).max()
    risk=max(.20,.25*(slot["upper"][a]-slot["lower"][a]))
    net=path[-1]-.50
    np.testing.assert_allclose(net,tr.net,atol=1e-7)
    return (net>=.5*risk-1e-8 and mae<=.75*risk+1e-8 and giveback<=risk+1e-8,
            net>1e-8 and mae<=1.5*risk+1e-8 and giveback<=2*risk+1e-8,mae,giveback)


def audit_grades():
    from . import state
    from .run import cohorts
    from experiments.amplitude_player_v1 import learner, events
    out=Path("research_results/range_game_v1")
    t=pd.read_parquet(out/"trades.parquet")
    t["date"]=pd.to_datetime(t.episode_id,unit="m",utc=True).dt.strftime("%Y-%m-%d")
    all_rows=[]
    for year,p in t.groupby(t.date.str[:4].astype(int)):
        slots={s["episode_id"]:s for s in state.load_year(year)}
        if year==2026:
            _,raw,_=next(events.source_years(events.SOURCE,"xauusd_m1_full.csv",year,year))
            bars=events.as_bars(raw)
        else:
            bars=pd.read_parquet(learner.EVENT_ROOT/str(year)/"bars.parquet",columns=["minute","close"])
        marks=bars.set_index("minute").close
        for tr in p.itertuples():
            slot=slots[tr.episode_id]
            if tr.exit==120:
                slot["expiry_signal_close"]=marks.get(tr.episode_id+119,np.nan)
            strict,favorable,mae,giveback=grade_legs(tr,slot)
            all_rows.append(dict(episode_id=tr.episode_id,role=tr.role,date=tr.date,entry=tr.entry,
                                 strict=strict,favorable=favorable,mae=mae,giveback=giveback))
    df=pd.DataFrame(all_rows)
    df.to_parquet(out/"trade_grades.parquet",index=False)
    rows=[]
    roles=pd.read_parquet(out/"slots.parquet",columns=["role"]).role.unique()
    for label,dates in cohorts(df.date).items():
        for role in roles:
            sub=df[df.date.isin(dates)&df.role.eq(role)]
            rows.append(dict(cohort=label,role=role,legs=len(sub),ungraded=sub.strict.isna().sum(),
                             strict=sub.strict.sum(),favorable=sub.favorable.sum(),
                             median_mae=sub.mae.median(),median_giveback=sub.giveback.median()))
    pd.DataFrame(rows).to_csv(out/"trade_grades.csv",index=False)
    return pd.DataFrame(rows)

if __name__=="__main__":
    out=Path("research_results/range_game_v1")
    out.mkdir(exist_ok=True,parents=True)
    rows=audit_market_data()
    (out/"market_prefix_audit.json").write_text(json.dumps(rows,indent=2))
    print("Verified historical point-in-time states:",len(rows))

    import sys
    if "--policies" in sys.argv:
        rec=audit_policy_data()
        (out/"policy_prefix_audit.json").write_text(json.dumps(rec,indent=2))
        print("Verified sampled frozen policy clocks:",{k:v for k,v in rec.items() if k!="examples"})

    if "--grades" in sys.argv:
        grades=audit_grades()
        print(grades.query("role=='all_active_learned_full'").to_string(index=False))
