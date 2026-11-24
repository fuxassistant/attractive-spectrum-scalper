"""Add a separately fitted symmetric drift estimate to the out-of-time residual dollar forecast."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from evaluate import areas, block_weights, economics, geometry_gate, interval, oriented_label


HERE=Path(__file__).resolve().parent


def geometric_prior(d,folds):
    d=d.copy()
    d["init"]=d.grid_init.astype(int)
    d["bin"]=np.minimum(4,np.floor(5*d.geometry).astype(int))
    scores=np.full(len(d),np.nan);receipts=[]
    for f in folds:
        train=d.iloc[:f["train"]]
        known=train[train.paired]
        assert int(known.mature_ns.max())<f["time"]
        ids=np.arange(f["start"],f["stop"]);recent=d.iloc[ids]
        mean=np.full(len(ids),known.midnull.mean())
        for group in [["init","align"],["init","align","bin"]]:
            stats=known.groupby(group,as_index=False).midnull.agg(n="count",total="sum")
            current=recent[group].merge(stats,on=group,how="left",sort=False,validate="m:1").fillna(0.)
            mean=(current.total.to_numpy()+32*mean)/(32+current.n.to_numpy())
        scores[ids]=mean
        receipts.append(dict(fold_id=f["fold"],n=len(known),latest=int(known.mature_ns.max()),
            first=f["time"],global_mean=known.midnull.mean(),test_min=mean.min(),test_max=mean.max()))
    pd.DataFrame(receipts).to_csv(HERE/"components/geometry_fit.csv",index=False)
    return scores


def main():
    dest=HERE/"components";folds=json.loads((HERE/"layout.json").read_text())["folds"]
    d=pd.read_parquet(HERE/"rows.parquet");d["geo"]=geometric_prior(d,folds)
    d["admit"]=geometry_gate(d)
    d=d[d.fold_id.ge(0)].reset_index(drop=True)
    scores=[];names=["raw","residual","symmetric","symmetric_plus_residual","geometry","geometry_plus_residual"]
    for file in sorted(dest.glob("*_*/predictions.parquet")):
        group=file.parent.name
        orig=pd.read_parquet(HERE/group/"predictions.parquet").pivot(index="origin_id",columns="target",values="gross_est")
        sym=pd.read_parquet(file).set_index("origin_id",verify_integrity=True)
        assert len(sym)==len(orig)==len(d)
        fr=pd.DataFrame(dict(origin_id=d.origin_id.to_numpy(),geometry=d.geo.to_numpy(),raw=orig.loc[d.origin_id,"raw"].to_numpy(),
            residual=orig.loc[d.origin_id,"residual"].to_numpy(),symmetric=sym.loc[d.origin_id,"gross_est"].to_numpy()))
        primary=pd.read_csv(HERE/group/"fits.csv").query("target=='raw'").set_index("fold")
        extra=pd.read_csv(file.parent/"fits.csv").set_index("fold")
        for col in ["initial_weights","sample_order","target_scale","updates","train_pairs","params"]:
            np.testing.assert_array_equal(primary[col],extra[col])
        fr["symmetric_plus_residual"]=fr.symmetric+fr.residual
        fr["geometry_plus_residual"]=fr.geometry+fr.residual
        fr["arch"],seed=group.split("_");fr["seed"]=int(seed);scores.append(fr)
    assert len(scores)==4
    all_scores=pd.concat(scores,ignore_index=True)
    # Average the two independent starting points in money units before setting a side.
    ensemble=all_scores.groupby(["origin_id","arch"],sort=False)[names].mean().reset_index();ensemble["seed"]=-1
    all_scores=pd.concat([all_scores,ensemble],ignore_index=True)
    all_scores.to_parquet(dest/"reconstructed.parquet",index=False)
    w=block_weights();money=[];rank=[];delta=[];curve=[];allmask=np.ones(len(d),bool)
    qreal=oriented_label(d.real_drift.to_numpy());qr=oriented_label(d.residual.to_numpy());qm=oriented_label(d.midnull.to_numpy())
    material=np.where(d.material.to_numpy()==1,qreal,np.nan)
    for (arch,seed),scores in all_scores.groupby(["arch","seed"]):
        scores=scores.set_index("origin_id").loc[d.origin_id]
        for tag,admitted in [("mandatory",allmask),("same_geometry_gate",d.admit.to_numpy())]:
            wr={};sides={}
            for name in names:
                z=scores[name].to_numpy();assert np.isfinite(z).all();side=np.where(z>=0,1,-1)
                sides[name]=side
                stats,weekly=economics(d,None,admitted,side,tag,allmask,w)
                money.append(dict(arch=arch,seed=seed,method=name,**stats))
                wr[name]=weekly
                if tag=="mandatory":
                    for t,y in [("real_side",qreal),("real_side_material",material),("residual",qr),("symmetric",qm)]:
                        count,auc,within,lo,hi=areas(y,z,d.fold_id.to_numpy(),w)
                        rank.append(dict(arch=arch,seed=seed,method=name,truth=t,n=count,auc=auc,within=within,lo=lo,hi=hi))
                if seed==-1:
                    curve.extend(weekly.reset_index().assign(arch=arch,seed=seed,method=name,activity=tag).to_dict("records"))
            for candidate,control in [("symmetric_plus_residual","symmetric"),("geometry_plus_residual","geometry"),
                                      ("symmetric_plus_residual","raw"),("geometry_plus_residual","raw"),("symmetric","geometry")]:
                difference=(wr[candidate].cash-wr[control].cash).to_numpy()
                lo,hi=interval(difference,w)
                known=d.real_drift.notna().to_numpy()&admitted
                dside=sides[candidate]-sides[control]
                np.testing.assert_allclose(difference.sum(),np.sum((dside*d.real_drift.to_numpy())[known]),atol=1e-8)
                delta.append(dict(arch=arch,seed=seed,activity=tag,candidate=candidate,control=control,
                    net=wr[candidate].cash.sum(),reference=wr[control].cash.sum(),added=difference.sum(),lo=lo,hi=hi,
                    changed=int(((dside!=0)&known).sum()),better_weeks=int((difference>1e-8).sum()),worse_weeks=int((difference<-1e-8).sum())))
    pd.DataFrame(money).to_csv(dest/"economics.csv",index=False)
    pd.DataFrame(delta).to_csv(dest/"increments.csv",index=False)
    pd.DataFrame(rank).to_csv(dest/"ranks.csv",index=False)
    pd.DataFrame(curve).to_parquet(dest/"weekly.parquet",index=False)
    print("Reconstruction",len(scores),len(money),len(delta),flush=True)


if __name__=="__main__":main()
