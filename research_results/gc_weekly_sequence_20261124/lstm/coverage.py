"""Record every actually completed candidate/week, including partial grids at budget cutoff."""
import json
import numpy as np
import pandas as pd
from network import RECIPES
from train import DATA,EPOCHS,HERE,binary_loss
from collect import auc

def main():
    with np.load(DATA/"arrays.npz") as arrays:
        d=pd.DataFrame({"origin_id":arrays["origin_id"],"target":arrays["y_dir"][:,1],"break_y":arrays["y_break"]}).set_index("origin_id")
    ledger=pd.read_parquet(HERE.parent/"evaluation"/"ledger.parquet",columns=["origin_id","common","follow","opp"]).set_index("origin_id")
    result=[]
    for name,recipe in RECIPES.items():
        files=sorted((HERE/"runs"/name).glob("*/receipt.json"))
        cache=[]; weeks=[]; seconds=0.
        for f in files:
            meta=json.loads(f.read_text())
            if meta["fold_id"]<0: continue
            root=HERE/"runs"/"base"/f.parent.name
            if not (root/"receipt.json").exists(): continue
            base=json.loads((root/"receipt.json").read_text())
            with np.load(f.parent/"outputs.npz") as a, np.load(root/"outputs.npz") as b:
                ids=a["origin_id"]
                assert np.array_equal(ids,b["origin_id"])
                p=a["probs"][EPOCHS.index(meta["epoch"])]
                q=b["probs"][EPOCHS.index(base["epoch"])]
                pside=p[:,-1] if recipe.trade_target else p[:,5]
                action=np.where(np.abs(pside-.5)<meta["gap"],0,np.where(pside>=.5,1,-1))
                baction=np.where(np.abs(q[:,5]-.5)<base["gap"],0,np.where(q[:,5]>=.5,1,-1))
                z=d.loc[ids].join(ledger)
                money=z.common&z.follow.notna()&z.opp.notna()
                z["cash"] = np.where(money,np.where(action==1,z.follow,np.where(action==-1,z.opp,0.)),np.nan)
                z["base"] = np.where(money,np.where(baction==1,z.follow,np.where(baction==-1,z.opp,0.)),np.nan)
                z["prediction"]=p[:,5];z["base_p"]=q[:,5];z["break_p"]=p[:,0]
                cache.append(z)
            weeks.append(f.parent.name);seconds+=meta["wall_seconds"]
        if not weeks: continue
        z=pd.concat(cache)
        result.append(dict(variant=name,completed_weeks=len(weeks),start=weeks[0],end=weeks[-1],
            known_side=int(z.target.notna().sum()),side_ll=binary_loss(z.target.to_numpy(),z.prediction.to_numpy()),
            base_same_ll=binary_loss(z.target.to_numpy(),z.base_p.to_numpy()),side_auc=auc(z.target,z.prediction),
            break_auc=auc(z.break_y,z.break_p),known_slots=z.cash.notna().sum(),cash=z.cash.sum(),
            base_same_cash=z.base.sum(),total_fit_hours=seconds/3600))
    pd.DataFrame(result).to_csv(HERE/"actual_coverage.csv",index=False)

if __name__=="__main__": main()
