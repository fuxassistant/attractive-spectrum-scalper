"""Inserting the recovered July 3 date may change subsequent learning, never prior predictions."""
import numpy as np
import pandas as pd
from .features import OUT,BASE_OUT
from .event_models import read


def run():
    mapping=read().set_index("uid").date
    records=[]
    for name in ["event_ridge",*[f"legseq_{style}_{seed}" for style in ("last","pooled","ordered","scramble") for seed in (2911,4931)]]:
        p=name+".parquet";before=pd.read_parquet(BASE_OUT/p).set_index("uid");after=pd.read_parquet(OUT/p).set_index("uid")
        assert before.index.is_unique and after.index.is_unique and set(before.index).issubset(after.index)
        old=before.index;new_only=after.index.difference(old)
        assert len(new_only)==151 and set(mapping.loc[new_only])=={"2026-07-03"}
        for fit in ("frozen","day","week"):
            cols=[c for c in before if c.endswith("_"+fit)]
            if not cols:continue
            for group,mask in (("before_inserted_day",mapping.loc[old]<"2026-07-03"),
                               ("after_inserted_day",mapping.loc[old]>"2026-07-03")):
                ids=old[mask];a=before.loc[ids,cols].to_numpy();b=after.loc[ids,cols].to_numpy()
                valid=np.isfinite(a)&np.isfinite(b);difference=np.abs(a-b)[valid]
                close=np.isclose(a,b,atol=2e-6,rtol=2e-6,equal_nan=True)
                records.append(dict(model=name,fit=fit,part=group,rows=len(ids),columns=len(cols),values=a.size,
                                   matching_values=close.sum(),different_rows=(~close).any(axis=1).sum(),
                                   support_changed=np.sum(np.isfinite(a)!=np.isfinite(b)),max_absolute=np.max(difference)))
    result=pd.DataFrame(records);result.to_csv(OUT/"inserting_a_future_date.csv",index=False)
    protected=result[(result.part=="before_inserted_day")|(result.fit=="frozen")]
    assert protected.different_rows.sum()==0,protected[protected.different_rows>0].to_string(index=False)


if __name__=="__main__":run()
