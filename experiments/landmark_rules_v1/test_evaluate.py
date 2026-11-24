"""Future labels and monetary outcomes must not alter historical selector instructions."""
import numpy as np
import pandas as pd

from .evaluate import run


def test_no_outer_feedback(tmp_path):
    n=140
    idx=np.arange(n)
    days=np.array(["2026-08-24"]*80+["2026-08-26"]*20+["2026-08-27"]*20+["2026-08-28"]*20)
    x=np.sin(idx/5)
    anchors=pd.DataFrame(dict(anchor_ns=idx,date=days,eligible=True,activity=(x>.7).astype(float),pair=np.where(x<0,"A","B")))
    groups={name:[name] for name in ("geometry","vwap","flow","fft","sequence")}
    for i,name in enumerate(groups):
        anchors[name]=np.cos(idx/(i+3))
    def rows(name,cash):
        return pd.DataFrame(dict(anchor_ns=idx,rule=name,net=cash,gross=cash,n=int(name!="WAIT"),unknown=0))
    outcomes=pd.concat([rows("WAIT",0.),rows("a",x),rows("b",-x)])
    run(anchors,outcomes,groups,tmp_path)
    first=pd.read_parquet(tmp_path/"policy_book.parquet")
    targets=(outcomes.anchor_ns>=100)&outcomes.rule.ne("WAIT")
    outcomes.loc[targets,["net","gross"]]*=-19
    anchors.loc[100:,"activity"]=1-anchors.loc[100:,"activity"]
    run(anchors,outcomes,groups,tmp_path)
    last=pd.read_parquet(tmp_path/"policy_book.parquet")
    pd.testing.assert_frame_equal(first[["anchor_ns","policy","rule","activity_score"]],
                                  last[["anchor_ns","policy","rule","activity_score"]])
    assert not first.net.equals(last.net)
