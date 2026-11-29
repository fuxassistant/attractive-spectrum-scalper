"""Validate the complete passive evidence chain and economic invariants of its reports."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.amplitude_oracle_v1.run import sha256
from .quote_null_data import write_json


def validate(root,train,ev):
    cfg=json.loads((root/"projection_protocol.json").read_text())
    x=json.loads((root/"x_seal.json").read_text())
    frozen=json.loads((root/"frozen.json").read_text())
    seal=json.loads((root/"actions_seal.json").read_text())
    report=root/"report"
    rec=json.loads((report/"receipt.json").read_text())
    assert x["protocol"]==sha256(root/"projection_protocol.json")
    assert frozen["source"]==sha256(train/"complete.json") and frozen["x_seal"]==sha256(root/"x_seal.json")
    assert seal["x"]==frozen["x_seal"] and seal["frozen"]==sha256(root/"frozen.json")
    assert seal["selected"]==sha256(root/"eval_actions.parquet") and seal["forecasts"]==sha256(root/"eval_forecasts.parquet")
    assert rec["seal"]==sha256(root/"actions_seal.json") and rec["evaluation"]==sha256(ev/"complete.json")
    for f,h in frozen["models"].items(): assert sha256(root/f)==h
    for d,h in x["files"].items(): assert sha256(root/"x"/(d+".parquet"))==h
    for base in (train,ev):
        for d,h in json.loads((base/"complete.json").read_text()).items(): assert sha256(base/"days"/(d+".parquet"))==h
    for f,h in rec["tables"].items(): assert sha256(report/(f+".csv"))==h
    a=pd.read_csv(report/"accounts.csv")
    v=a[a.extra_fee==0].set_index(["mode","role"]).sort_index()
    s=a[a.extra_fee>0].set_index(["mode","role"]).sort_index()
    assert all(v.scheduled==len(cfg["evaluation"])*101) and all(v.unknown+v.known==v.scheduled)
    assert np.allclose(s.net_known,v.net_known-.2*v.closed,rtol=0,atol=1e-6)
    assert (v.strict<=v.favorable).all() and (v.favorable<=v.positive_closed).all()
    decomp=pd.read_csv(report/"execution_decomposition.csv")
    assert np.allclose(decomp.entry_price_saving,decomp.own_halfspread_saving+decomp.timing_component,atol=1e-7)
    assert np.allclose(decomp.paired_delta,decomp.entry_price_saving+decomp.exit_remainder+
                       decomp.avoided_negative_market-decomp.missed_positive_market,atol=1e-7)
    assert (decomp.paired_fills+decomp.no_fill==decomp.paired_known).all()
    hours=pd.read_csv(report/"fully_observed_hours.csv")
    assert all(hours.starts==hours.utc_hours*5)
    assert max(cfg["train"])<min(cfg["evaluation"]) and max(cfg["evaluation"])<"2026-05-01"
    projected=pd.read_parquet(root/"eval_actions.parquet")
    assert not projected.duplicated(["origin_id","entry_mode"]).any()
    gate=projected[projected.gate=="OBSERVED"]
    assert ((gate.gate_ns>=gate.origin_id*10**9)&(gate.gate_ns+100_000_000<=(gate.origin_id+120)*10**9)).all()
    files=("passive_study.py","passive_protocol.json","passive_learning.py","passive_learning_protocol.json",
           "passive_learning_test.py","passive_release.py","profit_data.py","dynamic_engine.py")
    release=dict(status="PASS",source_days=len(x["files"]),evaluation_dates=len(cfg["evaluation"]),
                 scheduled_decisions=len(projected),observed_decisions=len(gate),account_rows=len(a),report_identity=sha256(report/"receipt.json"),
                 source_snapshot={f:sha256(Path(__file__).parent/f) for f in files})
    write_json(root/"release_checks.json",release)
    return release


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("root",type=Path);a.add_argument("train",type=Path);a.add_argument("eval",type=Path)
    args=a.parse_args();print(validate(args.root,args.train,args.eval)["status"])
