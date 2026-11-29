"""Audit both first passages against the archived first-race replay and raw quote prefixes."""
import json
import numpy as np
import pandas as pd
import pyarrow as pa
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at, NS
from .dataset import OUT


def run():
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    p=pd.read_parquet(OUT/"poi_passage_targets.parquet")
    a=pd.read_parquet(OUT/"touch_races.parquet")
    a=a[a.anchor.isin(["original","actual_mid"])].copy()
    a["stage"]=a.anchor.map({"original":"initial","actual_mid":"touch"})
    merged=p[p.horizon.eq("landmark")].merge(a[["id","stage","radius","status","cross"]],
                    on=["id","stage","radius"],validate="one_to_one")
    g=merged[merged.state.ge(0)&merged.status.ge(0)]
    status=np.select([g.state.eq(0),g.state.isin([1,3]),g.state.isin([2,4])],[0,1,2],default=-1)
    np.testing.assert_array_equal(status,g.status)
    hit=g[g.status.gt(0)]
    stamp=np.where(hit.status.eq(1),hit.first_plus,hit.first_minus)
    np.testing.assert_array_equal(stamp,hit.cross)
    missing=p[p.state.eq(-2)]
    assert missing.horizon.str.startswith("sec").all()
    assert (missing.deadline-missing.signal < missing.horizon.str.slice(3).astype(int)*NS).all()
    implied=0
    for keys in [("sec30","sec120"),("sec120","sec600"),("brick6","brick12"),("brick12","landmark")]:
        ix=["stage","id","radius"]
        tiny=p[(p.horizon==keys[0]) & p.state.ge(0)].set_index(ix)
        wide=p[(p.horizon==keys[1]) & p.state.ge(0)].set_index(ix)
        pair=tiny.join(wide,how="inner",lsuffix="_1",rsuffix="_2")
        assert (pair.end_1<=pair.end_2).all()
        for col in ["first_plus","first_minus"]:
            already=pair[col+"_1"].ge(0)
            np.testing.assert_array_equal(pair.loc[already,col+"_1"],pair.loc[already,col+"_2"])
            implied+=already.sum()
    sample=p[p.state.ge(0)]
    legs=pd.read_parquet(OUT/"poi_quote_legs.parquet")
    original=pd.read_parquet(OUT/"mirror_paths.parquet",columns=["id","signal","elapsed"])
    seen=legs[legs.stage.eq("initial")].merge(original,on="id",validate="one_to_one",suffixes=("", "_expected"))
    expected=seen.signal_expected.to_numpy(dtype=np.int64)-np.rint(seen.elapsed.to_numpy()*NS).astype(np.int64)
    np.testing.assert_array_equal(seen.from_ns,expected)
    np.testing.assert_array_equal(seen.signal,seen.signal_expected)
    usable=legs[legs.aligned]
    np.testing.assert_allclose((usable.bid_move+usable.ask_move)/2,usable.mid_move,atol=1e-8)
    dates=np.random.default_rng(21581).choice(sorted(sample.day.unique()),size=8,replace=False)
    checks=0;leg_checks=0
    for day in sorted(dates):
        raw,t,b,a,seg=tape(day)
        # First and last publications at an equal receive time are distinguished before comparing the resulting state.
        keep=np.r_[t[:-1]!=t[1:],True]
        t,b,a,seg=(v[keep] for v in (t,b,a,seg))
        mid=(b+a)/20.
        for r in sample[sample.day.eq(day)].sample(frac=1.,random_state=7852).head(30).itertuples():
            i=index_at(raw,t,seg,r.signal);j=index_at(raw,t,seg,r.end)
            assert i>=0 and j>=i and np.all(seg[i:j+1]==seg[i])
            relative=r.side*(mid[i:j+1]-mid[i])
            above=np.flatnonzero(relative>=r.radius-1e-8)
            below=np.flatnonzero(relative<=-r.radius+1e-8)
            assert (t[i+above[0]] if len(above) else -1)==r.first_plus
            assert (t[i+below[0]] if len(below) else -1)==r.first_minus
            checks+=1
        for r in usable[usable.day.eq(day)].itertuples():
            m=t.searchsorted(r.from_ns,"right")-1;n=t.searchsorted(r.signal,"right")-1
            side=int(p.loc[p.id.eq(r.id),"side"].iat[0])
            np.testing.assert_allclose([r.bid_move,r.ask_move],[side*(b[n]-b[m])/10.,side*(a[n]-a[m])/10.])
            leg_checks+=1
    preds=pd.read_parquet(OUT/"poi_passage_predictions.parquet")
    key=["id","stage","horizon","radius","model"]
    one=preds[preds.task.eq("both_given_hit")].set_index(key).sort_index()
    two=preds[preds.task.eq("plus_first_given_hit")].set_index(key).sort_index()
    assert one.index.equals(two.index)
    np.testing.assert_array_equal(one.actual.notna(),two.actual.notna())
    assert (preds.day>="2026-04-01").all()
    result=dict(source_first_race_common=len(g),prior_first_sign_matches=int(len(g)),
        prior_first_hit_stamp_matches=len(hit),monotone_first_passages=int(implied),
        native_dates=sorted(str(v) for v in dates),independent_two_boundary_examples=checks,
        conditional_forecast_rows_with_identical_admission=len(one),too_short_known_at_decision=len(missing),
        exact_initial_peak_timestamps=len(seen),decomposed_quotes_checked=leg_checks)
    (OUT/"poi_passage_verification.json").write_text(json.dumps(result,indent=2),encoding="utf8")


if __name__=="__main__":run()
