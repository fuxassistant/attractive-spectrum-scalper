"""Audit published chronology, forecast coverage, accounting identities and report references."""
import hashlib
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def sources():
    data=HERE/"data"
    checks=json.loads((data/"verification.json").read_text())
    for name,digest in checks["hashes"].items():
        assert hash_file(data/name)==digest,name
    d=pd.read_parquet(data/"meta.parquet")
    assert d.origin_id.is_unique and d.signal_ns.is_monotonic_increasing
    f=json.loads((data/"folds.json").read_text())
    assert len(f)==44 and f[0]["train_stop"]==4003
    eligible=[]
    for j,fold in enumerate(f):
        lo,hi=fold["test_start_idx"],fold["test_stop"]
        before=fold["train_stop"]
        assert d.signal_ns.iloc[before-1]+30*60*10**9<d.signal_ns.iloc[lo]
        assert d.label_available_ns.iloc[:before].max()<d.signal_ns.iloc[lo]
        assert d.fold_id.iloc[lo:hi].eq(j).all()
        eligible.extend(d.origin_id.iloc[lo:hi])
    return np.asarray(eligible,dtype="int64")


def check_bank(path,expected):
    df=pd.read_parquet(path,columns=["variant","origin_id","fold_id","p_follow"])
    finished={};other={}
    for name,group in df.groupby("variant"):
        assert group.origin_id.is_unique
        assert group.p_follow.notna().all() and group.p_follow.between(0,1).all(),name
        if len(group)==len(expected):
            np.testing.assert_array_equal(np.sort(group.origin_id),np.sort(expected))
            assert group.fold_id.nunique()==44
            finished[name]=len(group)
        else:other[name]=len(group)
    return dict(complete=finished,partial=other)


def small_bank():
    source=HERE/'small_bricks'
    meta=pd.read_parquet(source/'meta.parquet',columns=['origin_id','fold_id','signal_ns','label_available_ns'])
    assert len(meta)==758856 and meta.origin_id.is_unique
    folds=json.loads((source/'folds.json').read_text())
    assert len(folds)==44 and folds[0]['train_stop']==67184
    for f in folds:
        lo,hi,stop=f['test_start_idx'],f['test_stop'],f['train_stop']
        assert meta.label_available_ns.iloc[:stop].max()<meta.signal_ns.iloc[lo]
        assert meta.fold_id.iloc[lo:hi].nunique()==1
    ref=meta.iloc[folds[0]['test_start_idx']:].set_index('origin_id').fold_id.sort_index()
    assert len(ref)==691672
    result={}
    for model in (HERE/'small_models/trained').iterdir():
        file=model/'predictions.parquet'
        if not file.exists():continue
        scores=pd.read_parquet(file,columns=['origin_id','fold_id','p_break','p_reach','p_follow']).set_index('origin_id',verify_integrity=True).sort_index()
        np.testing.assert_array_equal(ref.index,scores.index)
        np.testing.assert_array_equal(ref,scores.fold_id)
        vals=scores[['p_break','p_reach','p_follow']].to_numpy()
        assert np.isfinite(vals).all() and vals.min()>=0 and vals.max()<=1
        assert all((model/f'fold{i}.pt').is_file() for i in (0,21,43))
        result[model.name]=len(scores)
    return result


def main():
    expected=sources()
    assert len(expected)==44200
    families={k:check_bank(HERE/k/"predictions.parquet",expected) for k in ["mamba","lstm"]}
    d=pd.read_parquet(HERE/"evaluation/ledger.parquet")
    assert d.common.sum()==21391
    book=d[d.common & d.follow.notna()]
    assert len(book)==20974 and np.isclose(book.follow.sum(),-16302.2)
    assert np.isclose(book.opp.sum(),-14442.4)
    ref=-(book.follow+book.opp).sum()/2
    assert np.isclose(ref,15372.3)
    fill=pd.read_parquet(HERE/"anchor/released_fill_receipt.parquet")
    assert len(fill)==1979 and fill.net.count()==1924 and np.isclose(fill.net.sum(),82.5)
    guard=pd.read_csv(HERE/"allocation/session_outcomes.csv").set_index("rule")
    assert np.isclose(guard.loc["context_threshold","net"],293.3)
    equity=pd.read_csv(HERE/'protection/equity_risk.csv').set_index('rule').loc['context_threshold']
    assert equity['known']==1705 and np.isclose(equity['dd_within_quotes'],432.5)
    assert equity['winners']==942 and equity['winners_under_4']==394
    frozen=json.loads((HERE/'allocation/frozen_candidate.json').read_text())
    for name,digest in frozen['reproduction_sha256'].items():
        assert hash_file(HERE/name)==digest,name
    m=pd.read_csv(HERE/"multiscale/comparison.csv")
    assert m.model.nunique()==10 and m[m.subset=="all"].known.eq(20292).all()
    gradient=pd.read_csv(HERE/"gradient/comparison.csv")
    assert len(gradient)==5 and gradient.updates.dropna().eq(1560).all()
    vis=json.loads((HERE/"inspector/case_check.json").read_text())
    assert vis["cases"]==8 and vis["scales"]==5 and not vis["browser_errors"]
    local_links=[];seen=set()
    pending=[HERE/"REPORT_RU.md",HERE/"METHOD_RU.md"]
    while pending:
        file=pending.pop().resolve()
        if file in seen:continue
        seen.add(file)
        for dest in re.findall(r"\]\(([^)]+)\)",file.read_text(encoding="utf-8")):
            if not dest.startswith(("http://","https://","#")):
                target=(file.parent/dest.split('#')[0]).resolve()
                assert target.exists(),(file.name,dest)
                local_links.append(dest)
                if target.suffix.lower()=='.md' and target.is_relative_to(HERE):pending.append(target)
    payload=dict(known_replay=len(book),money_spread=ref,outer=len(expected),families=families,
                 eight_case_browser_checks=vis,local_links_checked=len(local_links),markdown_files_checked=len(seen),known_candidate_closings=fill.net.count())
    little=HERE/"small_models/performance.csv"
    if little.exists():
        edge=pd.read_csv(little)
        bas=edge[(edge.model=="mechanical")&(edge.cohort=="common")&(edge.rule=="follow")].set_index("clock")
        assert bas.loc["released","admitted"]==bas.loc["reserved","admitted"]
        assert np.isclose(bas.loc["released","net"],bas.loc["reserved","net"])
        payload["small_common_count"]=int(bas.loc["reserved","admitted"])
        assert bas.loc['reserved','admitted']==222611 and bas.loc['reserved','known']==221341
        assert np.isclose(bas.loc['reserved','net'],-147045.5,atol=.1)
        payload['small_issued_families']=small_bank()
        replayed=pd.read_csv(HERE/'small_models/reproduced.csv')
        assert len(replayed)==24 and replayed.max_error.max()<2e-5
        assert (replayed.groupby('model').fold.nunique()==3).all()
    export=json.loads((HERE/'handoff/verification.json').read_text())
    assert export['rows']==247 and export['standalone'] and hash_file(HERE/'GC_weekly_models.zip')==export['sha256']
    payload['standalone_models_replayed']=247
    cross=pd.read_csv(HERE/'cross_clock/geometry.csv').set_index('exit_re')
    assert (cross.loc[2,['slots','known']].to_numpy()==[35974,34248]).all()
    assert (cross.loc[5,['slots','known']].to_numpy()==[14801,13015]).all()
    ablation=pd.read_csv(HERE/'cross_clock/teacher_matrix.csv')
    double=ablation[ablation.cohort.eq('opportunity_both')]
    assert len(double)==12 and double.eligible.eq(10375).all()
    payload['same_inputs_both_exit_opportunities']=10375
    mteacher=json.loads((HERE/'mamba_teacher/final_receipt.json').read_text())
    assert mteacher['exact_output_rows']==265200 and mteacher['folds']==44
    payload['mamba_as_direction_feature_replayed_rows']=mteacher['exact_output_rows']
    primary=pd.read_csv(HERE/'training_matrix.csv').groupby('family').size().to_dict()
    assert primary=={'LSTM':19,'Mamba':35}
    payload['complete_primary_recipes']=primary
    lstm=json.loads((HERE/'lstm/verification.json').read_text())
    assert lstm['fits']==836 and lstm['predictions']==839800 and lstm['max_delta']==0
    payload['lstm_replayed']=lstm
    own=json.loads((HERE/'cross_clock/side_exit/verification.json').read_text())
    assert own['native_cash_differences']==724977 and own['absolute_max_error']<5e-6
    payload['side_anchored_exit_replayed']=own['readouts_reproduced']
    mirror=pd.read_csv(HERE/'cross_clock/mirror/fair_outcomes.csv').query("model in ['ssd','lstm']")
    coarse=mirror[mirror.cohort.eq('fair_coarse')]
    assert len(coarse)==2 and coarse.known_outcomes.eq(204608).all()
    assert coarse.auc.between(.557,.561).all() and coarse.net.lt(0).all()
    timed=mirror[mirror.cohort.eq('fair_timer')]
    assert len(timed)==2 and np.allclose(timed.auc,.5) and np.allclose(timed.gross,0.)
    payload['fair_random_sign_paths']=204608
    residual=json.loads((HERE/'cross_clock/residual/verification.json').read_text())
    assert residual['both_outer_known']==12928 and residual['real_outer_known']==13015
    candidate=HERE/'race/portable'
    portable=json.loads((candidate/'standalone_verification.json').read_text())
    assert hash_file(candidate/portable['source_zip'])==portable['sha256']
    assert portable['columns_per_slot']==205 and portable['independent_score_without_reference_or_settlements_rows']==247
    payload['race_candidate_native_inputs_per_slot']=205
    censorship=json.loads((HERE/'allocation/censor/verification.json').read_text())
    assert censorship['primary_unknown_count']==47 and np.isclose(censorship['primary_cash'],293.3)
    payload['candidate_unresolved_paths_audited']=47
    choice=json.loads((HERE/'cross_clock/side_exit/portfolio/receipt.json').read_text())
    assert choice['accounts']==36 and choice['profitable_accounts']==0
    assert choice['replayed_head_values']==530048 and choice['native_nonflat_action_prices_checked']==24
    payload['mechanical_policy_accounts_replayed']=choice['accounts']
    queue=json.loads((HERE/'cross_clock/order_flow/verification.json').read_text())
    assert queue['test_weeks']==8 and queue['test_slots']==2095 and queue['features_asof']
    assert queue['native_decoder_groups']==49079
    payload['raw_order_flow_decoder_groups_checked']=queue['native_decoder_groups']
    browser=json.loads((HERE/'inspector/verification.json').read_text())
    assert browser['observed']==108 and not browser['errors']
    payload['weekly_inspector_interactions']=browser['observed']
    output=json.dumps(payload,indent=2,default=lambda v:v.item())
    (HERE/"final_verification.json").write_text(output,encoding="utf-8")
    print("verified native prices, chronology, eligible IDs, model probabilities, links, case controls",flush=True)


if __name__=="__main__":main()
