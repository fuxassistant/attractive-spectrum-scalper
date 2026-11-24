"""Verify final sample supports, parity, Monte Carlo stream IDs, source hashes and report links."""
import hashlib
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
CROSS=ROOT.parent


def digest(path):
    with path.open('rb') as obj:return hashlib.file_digest(obj,'sha256').hexdigest()


def main():
    paths=pd.read_parquet(ROOT/'paths.parquet')
    assert len(paths)==14801 and paths.origin_id.nunique()==14801 and paths.fold_id.nunique()==44
    known=paths.real_follow.notna()&paths.mirror_follow.notna();fully=paths.real_timer_f.notna()
    assert known.sum()==12928 and fully.sum()==12788
    assert paths.real_follow.notna().sum()==13015 and paths.mirror_follow.notna().sum()==13050
    fair=pd.read_parquet(ROOT/'fair_paths.parquet',columns=['origin_id','draw','orientation','timerf','timeri'])
    own=pd.read_parquet(ROOT/'fair_own_paths.parquet',columns=['origin_id','draw','orientation','timerf','own_inverse_timeri'])
    assert len(fair)==len(own)==204608 and not fair.duplicated(['origin_id','draw','orientation']).any()
    np.testing.assert_array_equal(fair[['origin_id','draw','orientation']],own[['origin_id','draw','orientation']])
    np.testing.assert_array_equal(own.timerf,own.own_inverse_timeri)
    ids=paths.loc[fully,'origin_id'].to_numpy(np.int64)
    streams=((ids[:,None]+11)*104729+(np.arange(8)[None,:]+1)*1301081+6262)%4294967295
    assert np.unique(streams).size==streams.size
    verify=pd.read_csv(ROOT/'independent_replay.csv');indfair=pd.read_csv(ROOT/'fair_independent_replay.csv');indown=pd.read_csv(ROOT/'fair_independent_own.csv')
    assert len(verify)==126 and verify.fold_id.nunique()==44 and len(indfair)==len(indown)==48
    actual=pd.read_csv(ROOT/'outcomes.csv');null=pd.read_csv(ROOT/'fair_outcomes.csv');own_cash=pd.read_csv(ROOT/'fair_own_clock.csv')
    np.testing.assert_allclose(null.query("cohort=='fair_timer'").auc,.5,atol=1e-12)
    np.testing.assert_allclose(null.query("cohort=='fair_timer'").gross,0.,atol=1e-8)
    agg=null.query("cohort=='fair_coarse'").set_index('model')
    own_ref=own_cash[own_cash.clock.eq('shared')].set_index('model').loc[agg.index]
    for key in ['auc','gross','net','spread']:np.testing.assert_allclose(agg[key],own_ref[key],rtol=0,atol=1e-8)
    for doc in ['REPORT_RU.md','PROTOCOL_RU.md']:
        for target in re.findall(r'\]\(([^)]+)\)',(ROOT/doc).read_text(encoding='utf8')):
            if '://' not in target:assert (ROOT/target).is_file(),target
    outputs={p.name:digest(p) for p in sorted(ROOT.iterdir()) if p.is_file() and p.name!='receipt.json'}
    inputs={str(p.relative_to(CROSS.parent)):digest(p) for p in [CROSS.parent/'small_bricks/meta.parquet',
        CROSS/'labels.parquet',CROSS/'timer_marks.parquet',CROSS/'models/lstm_5/predictions.parquet',
        CROSS/'models/ssd_5/predictions.parquet',CROSS/'visual/blind_review.json']}
    receipt=dict(origins=len(paths),complete_coarse_pairs=int(known.sum()),complete_timer_pairs=int(fully.sum()),
       fair_scenarios=len(fair),unique_rng_streams=int(streams.size),full_bbo_branch_reconstructions=len(verify),
       independent_fair_shared_reconstructions=len(indfair),independent_fair_own_reconstructions=len(indown),
       observed_aggregate_cells=len(actual),fair_aggregate_cells=len(null),own_cells=len(own_cash),
       weekly_blocks_for_intervals=4,calendar_resamples=3000,fees=0.,inputs=inputs,outputs=outputs)
    (ROOT/'receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')
    print({k:v for k,v in receipt.items() if k not in ['inputs','outputs']})


if __name__=='__main__':main()
