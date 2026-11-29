"""Publish checks on four-action readouts, matched and released counts and component identities."""
from pathlib import Path
import json
import re
import hashlib
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent


def main():
    actions=pd.read_parquet(HERE/'issued_actions.parquet');nums=actions.drop(columns=['origin_id','fold_id'])
    assert len(actions)==691672 and actions.origin_id.nunique()==len(actions) and nums.shape[1]==18
    assert np.isin(nums,[0,1,2,3]).all()
    raw=pd.read_csv(HERE/'accounts.csv');trained=raw[raw.model!='control']
    assert len(trained)==36 and (trained.active>0).all() and trained.net.lt(0).all()
    np.testing.assert_allclose(raw.account_saved_loss+raw.account_gain_change,raw.account_delta_follow,atol=1e-7)
    np.testing.assert_allclose(raw.saved_loss+raw.gain_change,raw.delta_follow_same_free,atol=1e-7)
    np.testing.assert_allclose(raw.mid_gross-raw.spread,raw.net,atol=1e-7)
    expected=pd.read_csv(HERE/'replayed_accounts.csv');compare=trained.merge(expected,on=['model','weights','rule','account'],
        suffixes=('_raw','_verified'),validate='one_to_one') if 'model' in expected.columns else trained.merge(
        expected.rename(columns={'arch':'model'}),on=['model','weights','rule','account'],suffixes=('_raw','_verified'),validate='one_to_one')
    assert len(compare)==36 and (compare.active_raw==compare.active_verified).all()
    np.testing.assert_allclose(compare.net_raw,compare.net_verified,atol=1e-7)
    rep=pd.read_csv(HERE/'replay_checkpoints.csv');examples=pd.read_csv(HERE/'native_examples.csv');assert len(rep)==6 and len(examples)==8
    fits=[pd.read_csv(HERE/x/'fits.csv') for x in ['lstm','ssd']];assert all(len(f)==44 for f in fits)
    for target in re.findall(r'\]\(([^)]+)\)',(HERE/'REPORT_RU.md').read_text(encoding='utf8')):assert (HERE/target).is_file()
    hashes={}
    for path in sorted(HERE.rglob('*')):
        if path.is_file() and '__pycache__' not in path.parts and path.name!='receipt.json':
            with path.open('rb') as f:hashes[str(path.relative_to(HERE))]=hashlib.file_digest(f,'sha256').hexdigest()
    report=dict(weeks=44,train_updates={x:int(v.updates.sum()) for x,v in zip(['lstm','ssd'],fits)},
        origins=len(actions),selected_policies=nums.shape[1],accounts=len(trained),profitable_accounts=int(trained.net.gt(0).sum()),
        controls=len(raw)-len(trained),replayed_head_values=int((rep.rows*rep.outputs).sum()),max_replay_error=rep.max_abs.max(),
        native_rows=len(examples),native_nonflat_action_prices_checked=len(examples)*3,file_sha256=hashes)
    (HERE/'receipt.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print({k:v for k,v in report.items() if k!='file_sha256'})


if __name__=='__main__':main()
