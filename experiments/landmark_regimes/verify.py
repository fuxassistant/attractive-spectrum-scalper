import json
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.small_take_player.inputs import book,folder,ROOT
from experiments.brick_risk_player.paths import LAT,NS
from spectrum.core.vendor.glbx_dbn import GlbxZipMboSource
from .calendar import MIN,active_clocks
from .native import OUT
from .policy import design,joined,memory


def raw_checks(day):
    q=book(day)
    times=q.available_ns.to_numpy()
    bid=q.bid_nano.to_numpy()//LAT;ask=q.ask_nano.to_numpy()//LAT
    ok=q.valid.to_numpy()&(ask>bid)&(bid>0)&q.bid_size.gt(0).to_numpy()&q.ask_size.gt(0).to_numpy()
    epoch=q.epoch.to_numpy()
    source=pd.read_parquet(OUT/"days"/(day+".parquet")).set_index(["start","h"])
    ranges=windows=gaps=0
    for stamp,_ in active_clocks(day):
        for k in (-5,0,5):
            start=stamp+k*MIN
            for h in (5,15):
                if (start,h) not in source.index or start==pd.Timestamp(day,tz="UTC").value:continue
                r=source.loc[start,h]
                end=start+h*MIN
                i=times.searchsorted(start,"left")-1;j=times.searchsorted(end,"left")
                valid=(i>=0 and j>i and start-times[i]<=15*NS and end-times[j-1]<=15*NS
                       and ok[i:j].all() and np.all(epoch[i:j]==epoch[i]) and np.all(np.diff(times[i:j])<=15*NS))
                assert bool(r.supported)==valid
                if not valid:gaps+=1;continue
                mids=(bid[i:j]+ask[i:j])/20
                np.testing.assert_allclose([r["range"],r.dx,r.high,r.low],[np.ptp(mids),mids[-1]-mids[0],mids.max(),mids.min()],atol=1e-9)
                e=times.searchsorted(start+LAT,"right")-1
                lv=bid[e:j]-ask[e];sv=bid[e]-ask[e:j]
                assert r.big8==float(max(lv.max(),sv.max())>=80)
                for path,label in ((lv,r.long4),(sv,r.short4)):
                    take=np.flatnonzero(path>=40);stop=np.flatnonzero(path<=-20)
                    assert label==float(len(take)>0 and (len(stop)==0 or take[0]<stop[0]))
                ranges+=1
    trials=pd.read_parquet(OUT/"clock_trade_trials.parquet",filters=[("day","==",day)])
    subset=trials[(trials["shift"]==0)&trials.signal_ns.ge(0)].sample(frac=.55,random_state=524)
    for r in subset.itertuples():
        signal=r.signal_ns
        # Recreate only the observations published by the entry trigger.
        a=times.searchsorted(r.stamp-5*MIN,"left")-1;b=times.searchsorted(r.stamp,"left")
        if a>=0:
            history=bid[a:b]+ask[a:b]
            if r.rule=="pretrend":
                assert r.side==np.sign(history[-1]-history[0])
            elif r.rule=="first_break":
                e=max(times.searchsorted(r.stamp,"right")-1,0);j=times.searchsorted(signal,"right")
                now=bid[e:j]+ask[e:j]
                hit=np.flatnonzero((now>=history.max()+6)|(now<=history.min()-6))
                assert len(hit) and signal==max(r.stamp,times[e+hit[0]])
                assert r.side==(1 if now[hit[0]]>=history.max()+6 else -1)
            elif r.rule=="state5":
                now=bid[b-1:times.searchsorted(signal,"left")]+ask[b-1:times.searchsorted(signal,"left")]
                up=now>=history.max()+6;down=now<=history.min()-6
                if r.setup=="held_outside":
                    assert r.side==(1 if up[-1] else -1) and (up[-1] or down[-1])
                else:
                    assert bool(up.any())!=bool(down.any()) and r.side==(-1 if up.any() else 1)
        for side,cash,reported in ((r.side,r.follow,r.follow_end),(-r.side,r.mirror,r.mirror_end)):
            if not np.isfinite(cash):continue
            start=signal+LAT;end=start+15*MIN
            i=times.searchsorted(start,"right")-1
            j=times.searchsorted(end,"left")
            liq=bid if side>0 else ask;paid=ask[i] if side>0 else bid[i]
            vals=side*(liq[i:j]-paid)
            hit=np.flatnonzero((vals>=40)|(vals<=-20))
            trigger=max(start,times[i+hit[0]]) if len(hit) else end
            settle=trigger+LAT;k=times.searchsorted(settle,"right")-1
            assert settle==reported and abs(cash-side*(liq[k]-paid)/10)<1e-8
            assert ok[i:k+1].all() and np.all(epoch[i:k+1]==epoch[i])
            windows+=1
    return dict(day=day,phase_windows=ranges,observed_gaps=gaps,executions=windows,requests=len(subset))


def source_check():
    raw=json.loads((OUT/"source_gaps.json").read_text())
    rows=[]
    for day in sorted({r["day"] for r in raw}):
        gaps=[r for r in raw if r["day"]==day and "at_ns" in r]
        src=json.loads((folder(day)/"market_receipt.json").read_text())
        reader=GlbxZipMboSource(ROOT/src["archive"],src["member"])
        stamps=np.unique([v for r in gaps for v in (r["at_ns"],r["previous_ns"])])
        found=[]
        for block in reader:
            # Raw quote publications are group ends at the vendor receive time.
            matches=(np.isin(block["ts_recv"],stamps) & (block["publisher_id"]==src["route"][0]) &
                     (block["instrument_id"]==src["route"][1])&(block["channel_id"]==src["route"][2])&
                     ((block["flags"]&128)!=0))
            for rec in block[matches]:
                found.append(dict(t=int(rec["ts_recv"]),flags=int(rec["flags"]),action=rec["action"].decode(),seq=int(rec["sequence"])))
        assert set(stamps)=={v["t"] for v in found} and reader.compressed_sha256==src["sha256"]
        rows.append(dict(day=day,sha256=src["sha256"],member=src["member"],matched=found))
    return rows


def predictions():
    f=joined();frames,categories,history=design(f)
    saved=pd.read_parquet(OUT/"forecasts.parquet")
    pd.testing.assert_frame_equal(saved[["day","id","bank","relative","signal_ns"]],f[["day","id","bank","relative","signal_ns"]])
    cutoff="2026-09-11"
    altered=f.copy()
    altered.loc[altered.day.ge(cutoff),["success8","cash"]]=[1.,999.]
    partial=altered[altered.day.le(cutoff)].copy()
    shifted=memory(partial,categories[:len(partial)])
    pd.testing.assert_frame_equal(shifted,history.iloc[:len(partial)])
    models=json.loads((OUT/"models.json").read_text())
    checks=0
    for n,m in models.items():
        p=m["preparation"]
        x=frames[n].astype(float)
        assert not {"cash","success8","activity8","end_ns","hit8_ns","stamp"}.intersection(x.columns)
        z=x.fillna(pd.Series(p["median"])).clip(pd.Series(p["floor"]),pd.Series(p["ceiling"]),axis=1)
        z=pd.concat([z,x[p["missing"]].isna().astype(float).add_suffix("_missing")],axis=1)
        z=((z-pd.Series(p["center"]))/pd.Series(p["sd"])).reindex(columns=m["columns"])
        for head,prefix in (("cash","ev_"),("success8","p_"),("activity8","a_")):
            w=m["models"][head];score=w["bias"]+z.to_numpy()@w["weights"]
            expected=score if head=="cash" else expit(score)
            np.testing.assert_allclose(expected,saved[prefix+n],rtol=1e-9,atol=1e-9)
            checks+=len(saved)
        req=saved.relative.eq(saved["best_"+n])&saved.eligible&saved["ev_"+n].gt(m["july_cut"])
        assert req.equals(saved["request_"+n])
    return dict(forecasts_reconstructed=checks,history_rows_after_future_perturbation=len(partial),test_days=saved[
        ~saved.part.isin(["fit","july"])].day.nunique())


def delay_checks():
    samples = pd.read_parquet(OUT / "delayed_entries.parquet")
    evidence = pd.read_parquet(OUT / "event_windows.parquet", filters=[("offset", "==", 0)])
    at_open = samples.loc[samples.delay_s.eq(0)].merge(
        evidence[["day", "clock", "big8"]], on=["day", "clock"], how="outer", validate="one_to_one"
    )
    np.testing.assert_allclose(at_open.big8_to_end, at_open.big8, equal_nan=True)
    np.testing.assert_allclose(at_open.big8_next5, at_open.big8, equal_nan=True)
    supported = samples.loc[samples.delay_s.ge(0)].dropna(subset=["big8_next5", "big8_to_end"])
    assert (supported.big8_to_end <= supported.big8_next5).all()
    return dict(anchor_rows=len(at_open), complete_delayed_horizon_pairs=len(supported))


if __name__=="__main__":
    with threadpool_limits(limits=2):
        out=dict(raw=[raw_checks(d) for d in ("2026-04-01","2026-07-02","2026-08-12","2026-09-04","2026-09-11","2026-09-25")],
                 source_receipts=source_check(),delayed_horizons=delay_checks(),**predictions())
    (OUT/"verification.json").write_text(json.dumps(out,indent=2),encoding="utf8")
    print(json.dumps({k:v for k,v in out.items() if k!="source_receipts"}))
