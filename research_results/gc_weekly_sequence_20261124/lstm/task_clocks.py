"""Choose each task's epoch ex ante; test a conditional direction horizon by break risk."""
import json

import numpy as np
import pandas as pd

from collect import auc
from train import Data, EPOCHS, HERE, binary_loss, cut


def main():
    data=Data()
    base=HERE/"runs"/"base"
    prev=None
    decisions=[]; reports=[]
    def scores(raw,ie,io,idr,freq):
        p_break,p_reach=raw[ie,:,0],raw[io,:,2]
        p5,p15=raw[idr,:,4],raw[idr,:,5]
        return {"direction15":p15,"direction5":p5,"break_mix":p_break*p5+(1-p_break)*p15,
                "usual_frequency_mix":freq*p5+(1-freq)*p15,
                "reach_weighted15":.5+p_reach*(p15-.5)}
    for fold in [data.inner,*data.folds]:
        path=base/fold["tag"]
        if not (path/"receipt.json").exists(): break
        rec=json.loads((path/"receipt.json").read_text())
        with np.load(path/"outputs.npz") as table:
            raw=table["probs"]
        lo,hi=fold["test_start_idx"],fold["test_stop"]
        active=data.meta.iloc[lo:hi]
        y=data.exp_labels[lo:hi]
        priorrisk=data.meta.iloc[:fold["train_stop"]][["scale","family"]].copy()
        priorrisk["y"]=data.targets[0].numpy()[:fold["train_stop"]]
        index=pd.MultiIndex.from_frame(active[["scale","family"]])
        freq=priorrisk.groupby(["scale","family"]).y.mean().reindex(index).fillna(priorrisk.y.mean()).to_numpy()
        def choose(metric):
            return 0 if prev is None else min(range(3),key=lambda k:prev["by_epoch"][str(EPOCHS[k])][metric])
        ie,io,idr=choose("break_ll"),choose("reach15_ll"),choose("side15_ll")
        p_break,p_reach=raw[ie,:,0],raw[io,:,2]
        variants=scores(raw,ie,io,idr,freq)
        if prev is not None:
            prior_scores=scores(previous_raw,ie,io,idr,previous_freq)
        for name,score in variants.items():
            if prev is not None:
                dummy=previous_raw[idr].copy();dummy[:,5]=prior_scores[name]
                gap=cut(dummy,previous_y)
                if name=="direction15":
                    assert np.isclose(gap,rec["gap"])
                actions=np.where(np.abs(score-.5)<gap,0,np.where(score>=.5,1,-1))
                decisions.append(pd.DataFrame(dict(origin_id=data.ids[lo:hi],fold=fold["tag"],method=name,score=score,
                    action=actions,gap=gap,p_break=p_break,p_reach=p_reach,break_epoch=EPOCHS[ie],
                    reach_epoch=EPOCHS[io],direction_epoch=EPOCHS[idr],validation_fold=prev["test_start"])))
        if prev is not None:
            for task,packed,chosen,yidx in [("break",0,ie,0),("reach15",2,io,2),("direction15",5,idr,5)]:
                direct=raw[chosen,:,packed];single=raw[idr,:,packed]
                reports.append(dict(fold=fold["tag"],task=task,epoch=EPOCHS[chosen],geom_epoch=EPOCHS[idr],
                    n=np.isfinite(y[:,yidx]).sum(),own_ll=binary_loss(y[:,yidx],direct),single_ll=binary_loss(y[:,yidx],single),
                    own_auc=auc(y[:,yidx],direct),single_auc=auc(y[:,yidx],single)))
        prev=rec;previous_raw=raw;previous_freq=freq;previous_y=y
    if not decisions: return
    actions=pd.concat(decisions)
    actions.to_parquet(HERE/"task_clocks.parquet",index=False)
    pd.DataFrame(reports).to_csv(HERE/"task_epoch_metrics.csv",index=False)
    ledger=pd.read_parquet(HERE.parent/"evaluation"/"ledger.parquet",columns=["origin_id","common","follow","opp","date","family","scale","session_bucket","side"])
    matched=actions.merge(ledger,on="origin_id",validate="many_to_one")
    matched=matched[matched.common&matched.follow.notna()&matched.opp.notna()].copy()
    matched["dollars"]=np.where(matched.action.eq(0),0,np.where(matched.action.gt(0),matched.follow,matched.opp))
    matched["sign_only"]=np.where(matched.score.ge(.5),matched.follow,matched.opp)
    groups=["method","date","family","scale","session_bucket","side"]
    rate=matched.assign(follow_rate=matched.action.eq(1),invert_rate=matched.action.eq(-1)).groupby(groups)[["follow_rate","invert_rate"]].transform("mean")
    matched["matched_random"]=rate.follow_rate*matched.follow+rate.invert_rate*matched.opp
    matched["admitted"]=matched.action.ne(0)
    out=matched.groupby(["fold","method"]).agg(n=("origin_id","size"),admitted=("admitted","sum"),
        cash=("dollars","sum"),sign_only=("sign_only","sum"),matched_random=("matched_random","sum"))
    out.to_csv(HERE/"task_clock_economics.csv")


if __name__=="__main__": main()
