"""Regression tests for the independent audit and sealed feature projection."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.amplitude_trailing_v1 import profit_evaluate as ev
from experiments.amplitude_trailing_v1.profit_verify import first_observed_gate
from experiments.amplitude_trailing_v1.verify import NS, Order, Stop, replay


def test_gate_reached_before_forced_exit_and_future_poison_is_irrelevant():
    t=np.arange(8,dtype=np.int64)*NS
    b=np.array([100.2,99.8,100.1,100.8,101.,102.,90.,100.])
    a=b+.2
    p=Order(1,100.,0.,102.,99.,1.)
    gate=first_observed_gate((t,b,a),0,p)
    assert gate["gate_ns"]==3*NS
    changed=b.copy()
    changed[4:]=150.
    assert first_observed_gate((t,changed,changed+.2),0,p)==gate
    # Jump across both target and gate: hard order is already submitted.
    b[3]=103.
    assert first_observed_gate((t,b,b+.2),0,p) is None


def test_stale_amendment_cannot_tighten_above_executable_quote():
    t=np.array([0,1000,1500,1550,1600,1700,1800,3000],dtype=np.int64)*1_000_000
    bid=np.array([100.2,99.8,101.5,100.2,100.2,99.5,99.5,99.5])
    r=replay((t,bid,bid+.2),0,Order(1,100.,0.,104.,99.,1.,1),
             Stop(0.,0.,.50,.30,np.nan,0))
    assert r["status"]=="COMPLETE" and r["reason"]=="TIMEOUT"
    assert not r["activated"] and r["stop_at_exit"]==99.


def _synthetic_study(study):
    rng=np.random.default_rng(255)
    dates=["2025-12-01","2025-12-02","2026-02-02","2026-03-02","2026-03-03"]
    (study/"days").mkdir(parents=True)
    (study/"protocol.json").write_text(json.dumps({"dates":dates}),encoding="utf8")
    receipts={}
    for date in dates:
        offset=pd.Timestamp(date+" 08:15",tz="UTC").value
        frames=[]
        for idx in range(30):
            clock=offset+idx*120*NS
            row={c:float(rng.uniform()) for c in ev.search.GEOM+ev.search.LIVE}
            row.update(date=date,origin_ns=clock,gate_ns=clock+10*NS if idx%3 else -1,
                       scale_s=360,side=1,relative_position=.3,target_frac=.85,risk=.55,status=1,fill_offset=NS)
            for j,name in enumerate(ev.search.ARMS):
                row.update({"net_"+name:idx*.1+j*.01,"dd_"+name:.8,"mae_"+name:.4})
            frames.append(row)
        path=study/"days"/(date+".parquet")
        pd.DataFrame(frames).to_parquet(path,index=False)
        receipts[date]=ev._sha(path)
    (study/"complete.json").write_text(json.dumps(receipts),encoding="utf8")


def test_decisions_sealed_before_label_projection_and_complete_idle_accounts(tmp_path,monkeypatch):
    study,search_dir,out=[tmp_path/i for i in ("synthetic","search","out")]
    _synthetic_study(study)
    search_dir.mkdir()
    (search_dir/"development_ranking.csv").write_text("score\n0\n")
    proto={"code":ev._sha(Path(ev.search.__file__)),"data":ev._sha(study/"complete.json")}
    (search_dir/"protocol.json").write_text(json.dumps(proto))
    spec={"family":"extra","depth":3,"iterations":4,"leaf":1,"features":"geometry","objective":"net"}
    policy={"spec":spec,"margin":0.,"deploy_adaptive":True,"rank_sha256":ev._sha(search_dir/"development_ranking.csv")}
    (search_dir/"freeze.json").write_text(json.dumps(policy))
    ev.prepare(study,search_dir,out)
    with pytest.raises(FileNotFoundError):
        ev.score(study,out)
    with monkeypatch.context() as patch:
        original=ev._block
        def only_causal(*args):
            assert set(args[2]).isdisjoint({"status","net_hard","mae_hard","dd_hard"})
            assert args[3] is True
            return original(*args)
        patch.setattr(ev,"_block",only_causal)
        ev.seal(study,out)
    stamp=ev.score(study,out)
    assert stamp["phase"]=="SCORED"
    slots=pd.read_csv(out/"account_days_by_phase.csv")
    assert (slots.groupby(["date","role"]).slots.sum()==361).all()
    assert slots[slots.role.eq("hard")].paired_delta.eq(0).all()
    with pytest.raises(FileExistsError):
        ev.seal(study,out)


def test_profit_search_dates_have_equal_training_mass_and_no_partial_sibling_target(tmp_path,monkeypatch):
    study=tmp_path/"synthetic"
    _synthetic_study(study)
    work=ev.search.load(study,eval_days=False)
    only=work.date.eq("2025-12-01")
    work=work[~only|work.index.isin(work.index[only][:4])].copy()
    # One unknown alternative prevents treating the remaining siblings as a
    # fully compared arm set; keep it outside the fit, regardless of returns.
    work.loc[work.index[0],"net_wide"]=np.nan
    seen={}
    class Recorder:
        def __init__(self,**kwargs):
            pass
        def fit(self,x,y,sample_weight):
            seen.update(y=y,weights=sample_weight)
    monkeypatch.setattr(ev.search,"ExtraTreesRegressor",Recorder)
    spec=dict(family="extra",depth=2,iterations=3,leaf=1,features="geometry",objective="net")
    ev.search.fit(work,spec)
    known=work[work.net_wide.notna()]
    assert len(seen["weights"])==len(known)
    mass=pd.Series(seen["weights"]).groupby(known.date.to_numpy()).sum().to_numpy()
    np.testing.assert_allclose(mass,mass[0])
    np.testing.assert_allclose(seen["y"][:,0],known.net_breakeven-known.net_hard)
    for start,end in ev.search.FOLDS:
        train=work[work.date<start]
        check=work[(work.date>=start)&(work.date<end)]
        assert set(train.date).isdisjoint(check.date)
