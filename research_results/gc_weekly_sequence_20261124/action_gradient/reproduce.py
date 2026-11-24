"""Rerun the central controller from zero and compare every weekly monetary action."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import torch
from train import HERE, Market, run


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    name = "direct50"
    columns = ["score","direction","free_action","soft_active","threshold50","action50"]
    before = pd.read_parquet(HERE/"models"/name/"predictions.parquet").set_index("origin_id")[columns]
    with TemporaryDirectory(dir=HERE) as temporary:
        root = Path(temporary)
        run(name,Market(),folder=root)
        after = pd.read_parquet(root/name/"predictions.parquet").set_index("origin_id").loc[before.index,columns]
    difference = (before-after).abs().max()
    np.testing.assert_allclose(before,after,rtol=1e-6,atol=1e-7)
    result = dict(origin_count=len(after),full_fit=True,
                  max_abs_difference={name:float(v) for name,v in difference.items()})
    (HERE/"reproduction.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":main()
