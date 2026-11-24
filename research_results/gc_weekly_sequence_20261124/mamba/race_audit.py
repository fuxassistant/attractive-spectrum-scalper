"""Evaluate the joint first-event probabilities on prospective origins and paired clocks."""
import sys
import numpy as np
import pandas as pd
from analysis import metrics
from train import HERE,DATA


def main():
    predictions=pd.read_parquet(HERE/"runs/race/predictions.parquet")
    race=pd.read_parquet(DATA/"race_labels.parquet").set_index("origin_id")
    meta=pd.read_parquet(DATA/"meta.parquet").set_index("origin_id")
    with np.load(DATA/"arrays.npz") as a:
        meta["reach15"]=a["y_reach"][:,1];meta["direction15"]=a["y_dir"][:,1]
    meta["truth"]=race.race_class.reindex(meta.index)
    meta["mature"]=race.race_maturity_ns.reindex(meta.index)
    data=predictions.merge(meta.drop(columns="fold_id"),left_on="origin_id",right_index=True,validate="one_to_one")
    columns=["race_follow_first","race_opp_first","race_flip_first","race_tie_follow","race_tie_opp","race_none"]
    records=[];control_probs=[]
    for fold,g in data.groupby("fold_id"):
        earliest=g.signal_ns.min()
        historical=meta[(meta.signal_ns<earliest-31*60*10**9)&meta.truth.ge(0)&meta.mature.lt(earliest)]
        for (scale,family),frame in g.groupby(["scale","family"]):
            h=historical[(historical.scale==scale)&(historical.family==family)]
            counts=np.bincount(h.truth.to_numpy(int),minlength=6)
            prior=(counts+.5)/(counts.sum()+3)
            for row in frame[["origin_id","truth"]].itertuples():
                control_probs.append((row.origin_id,prior[int(row.truth)] if row.truth>=0 else np.nan))
    data=data.merge(pd.DataFrame(control_probs,columns=["origin_id","prior_true"]),on="origin_id",validate="one_to_one")
    for lens,groups in [("all",[("all",data)]),("mechanic",data.groupby(["scale","family"])),
                        ("week",data.groupby("fold"))]:
        for label,g in groups:
            good=g[g.truth.ge(0)]
            if good.empty:continue
            probs=good[columns].to_numpy()
            truth=good.truth.to_numpy(int)
            np.testing.assert_allclose(probs.sum(1),1,atol=3e-6)
            gt=probs[np.arange(len(probs)),truth]
            r=dict(lens=lens,group=str(label),n=len(good),race_ll=-np.log(gt.clip(1e-8,1)).mean(),
                    prior_ll=-np.log(good.prior_true.clip(1e-8,1)).mean(),
                    accuracy=np.mean(probs.argmax(1)==truth))
            for k,y,p in [("strictflip",(truth==2).astype(float),probs[:,2]),
              ("postflipdir",good[good.truth.eq(2)].direction15.to_numpy(),
               good[good.truth.eq(2)].follow_after_flip_first_touch.to_numpy()),
              ("structural_dir",good.direction15.to_numpy(),good.race_follow.to_numpy()),
              ("ordinary_dir",good.direction15.to_numpy(),good.p_follow.to_numpy())]:
                m=metrics(y,p)
                for key in ["n","auc","ll","brier"]:r[k+"_"+key]=m[key]
            records.append(r)
    pd.DataFrame(records).to_csv(HERE/"race_diagnostics.csv",index=False)
    # Same share queue, same fills, same costs; no re-entry into an occupied slot.
    sys.path.insert(0,str(HERE.parent/"evaluation"))
    from evaluate import summarize
    ledger=pd.read_parquet(HERE.parent/"evaluation/ledger.parquet")
    g=ledger[ledger.common].merge(predictions,on="origin_id",validate="one_to_one").sort_values("signal_ns")
    fav=g.race_follow_first+g.race_tie_follow
    opp=g.race_opp_first+g.race_tie_opp
    wait=g.race_flip_first+g.race_none
    policies={"race_conservative":np.where(wait>=np.maximum(fav,opp),0,np.where(fav>=opp,1,-1)),
              "structural_side":np.where(g.race_follow>=.5,1,-1),
              "ordinary_side":np.where(g.p_follow>=.5,1,-1)}
    out=[]
    for name,action in policies.items():summarize(g,action,"mamba_race","common",name,out)
    econ=pd.DataFrame(out)
    econ.to_csv(HERE/"race_economics.csv",index=False)
    print(pd.DataFrame(records).iloc[0].to_string())
    print(econ[econ.week.eq("overall")][["rule","known_traded","net","delta_random","gross_win","gross_loss"]].to_string(index=False))


if __name__=="__main__":main()
