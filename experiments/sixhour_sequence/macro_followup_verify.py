"""Audit stored pre-release scores and the prefix-only five-second market recovery rule."""
import json
import numpy as np
import pandas as pd
import pyarrow as pa
from threadpoolctl import threadpool_limits

from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import NS
from .dataset import OUT
from .macro_compute import risk_window
from .macro_forecast import score_cohort


def run():
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    f=pd.read_parquet(OUT/"macro_prediction_inputs.parquet")
    scores=pd.read_parquet(OUT/"macro_forecasts.parquet")
    receipt={}
    for cohort in ["matched","two_clocks"]:
        poisoned=f.copy()
        for col in ["post_midrange","post_max_100ms_roundtrip_loss"]:
            poisoned.loc[poisoned.day.ge("2026-04-01"),col]=1.e5
        _,rerun,meta=score_cohort(poisoned,cohort)
        key=["time_ns","model","target"]
        expected=scores[scores.cohort.eq(cohort)].set_index(key).sort_index()
        alternative=rerun.set_index(key).sort_index()
        assert alternative.index.equals(expected.index)
        np.testing.assert_allclose(alternative.p,expected.p,rtol=1e-10)
        assert meta["last_train_outcome"]<meta["first_test_decision"]
        receipt[cohort]=dict(predictions_reproduced=len(expected),future_stress_poison_equal=True)
    anchors=pd.read_parquet(OUT/"macro_reopen_windows.parquet").query("schedule=='actual'")
    real=f[f.event&f.known_prefix]
    days=["2025-11-20","2026-01-28","2026-06-05","2026-07-29","2026-09-04"]
    examined=0;prefixes=0
    for day in days:
        d=tape(day)
        g=anchors[anchors.day.eq(day)]
        if g.empty:continue
        first=g.iloc[0];t=int(first.time_ns);stop=int(first.normal_deadline)
        prior=[]
        for sec in range(-600,-120):
            obs=risk_window(d,t+sec*NS,1,True)
            if obs:prior.append([obs["max_spread"],obs["midrange"]])
        if len(prior)>=432:
            threshold=np.quantile(prior,.9,axis=0)
            np.testing.assert_allclose(threshold,[first.spread90,first.range90],atol=1e-8)
        else:threshold=[np.nan,np.nan]
        confirmed={};runlen={"spread5":0,"spread_range5":0}
        for sec in range((stop-t)//NS):
            obs=risk_window(d,t+sec*NS,1,True)
            if not obs:runlen={k:0 for k in runlen};continue
            wide=obs["max_spread"]<=threshold[0]+1.e-8
            small=obs["midrange"]<=threshold[1]+1.e-8
            for rule,ok in [("spread5",wide),("spread_range5",wide and small)]:
                runlen[rule]=runlen[rule]+1 if ok else 0
                if runlen[rule]==5 and rule not in confirmed:confirmed[rule]=t+(sec+1)*NS
            if len(confirmed)==2:break
        for row in g[g.rule.ne("fixed60")].itertuples():
            assert row.ready==(row.rule in confirmed)
            assert confirmed.get(row.rule,stop)==row.resume_ns
            examined+=1
        for r in real[real.day.eq(day)].itertuples():
            guard=t-NS
            raw,tt,bb,aa,sg=d
            raw_end=raw.searchsorted(guard,"right")
            j=tt.searchsorted(guard,"right")
            # Explicit watermark at the current decision. No quotation after guard is retained.
            cut=(np.r_[raw[:raw_end],guard],np.r_[tt[:j],guard],np.r_[bb[:j],bb[j-1]],
                 np.r_[aa[:j],aa[j-1]],np.r_[sg[:j],sg[j-1]])
            assert raw_end and j and guard-raw[raw_end-1]<=15*NS
            obs=risk_window(cut,guard,10,False)
            assert obs
            for k,value in obs.items():
                assert abs(getattr(r,"pre_"+k)-value)<1.e-7
            prefixes+=1
    receipt.update(independent_causal_reopening_decisions=examined,strict_forecast_prefixes=prefixes,
                   manual_selector_speed_test="first_five_consecutive_completed_seconds")
    (OUT/"macro_followup_verification.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")


if __name__=="__main__":
    with threadpool_limits(limits=1):run()
