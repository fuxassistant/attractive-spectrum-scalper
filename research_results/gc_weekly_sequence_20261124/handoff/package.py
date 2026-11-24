"""Export decision-time features and confirm the archive replays outside the parent checkout."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib
import json
import subprocess
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def main():
    fold=json.loads((ROOT/'data/folds.json').read_text())[-1]
    s=slice(fold['test_start_idx'],fold['test_stop'])
    meta=pd.read_parquet(ROOT/'data/meta.parquet',columns=['origin_id','signal_ns','scale']).iloc[s]
    with np.load(ROOT/'data/arrays.npz') as bank:
        inputs={n:bank[n][s] for n in ['seq','static','p_break','origin_id']}
    np.testing.assert_array_equal(meta.origin_id,inputs['origin_id'])
    np.savez_compressed(HERE/'inputs.npz',**inputs,scale=meta.scale.to_numpy(),signal_ns=meta.signal_ns.to_numpy())
    columns=['p_break','p_reach5','p_reach','p_reach30','p_follow5','p_follow','p_follow30','ev_follow','ev_invert']
    expected={}
    for family,name in [('mamba','mamba_core'),('lstm','base')]:
        lookup={'p_reach5':'reach5','p_reach30':'reach30','p_follow5':'dir5','p_follow30':'dir30'} if family=='lstm' else {}
        fields=[lookup.get(n,n) for n in columns]
        preds=pd.read_parquet(ROOT/family/'predictions.parquet',columns=['origin_id','variant',*fields],filters=[('variant','=',name)])
        expected[family]=preds.set_index('origin_id').loc[meta.origin_id,fields].to_numpy()
    np.savez_compressed(HERE/'expected.npz',**expected)
    names=['handoff/replay.py','handoff/README_RU.md','handoff/inputs.npz','handoff/expected.npz','data/schema.json',
           'data/folds.json','mamba/mamba2_reference.py','mamba/mixer.py','mamba/normalization.npz',
           'mamba/runs/core/gen_43.pt','mamba/runs/core/config.json','lstm/network.py',
           'lstm/normalization/2026-08-31.npz','lstm/runs/base/2026-08-31/weights.pt',
           'lstm/runs/base/2026-08-31/receipt.json','GC_training_cases.html','allocation/frozen_candidate.json']
    destination=ROOT/'GC_weekly_models.zip'
    with ZipFile(destination,'w',compression=ZIP_DEFLATED,compresslevel=6) as z:
        for name in names:z.write(ROOT/name,arcname=name)
    with TemporaryDirectory() as tmp:
        with ZipFile(destination) as z:
            bad=z.testzip()
            assert bad is None,bad
            z.extractall(tmp)
        replay=subprocess.run([sys.executable,str(Path(tmp)/'handoff/replay.py'),'--row','120'],
                              capture_output=True,text=True,cwd=tmp)
        if replay.returncode:
            raise RuntimeError(replay.stderr)
    report=dict(files=len(names),size=destination.stat().st_size,sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                rows=len(meta),replay=replay.stdout.strip(),standalone=True)
    (HERE/'verification.json').write_text(json.dumps(report,indent=2))
    print(replay.stdout,flush=True)


if __name__=='__main__':main()
