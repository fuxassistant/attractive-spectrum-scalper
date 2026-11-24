"""First event race from the mechanical signal: native opposite brick vs entry-midpoint ±4."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PATH=HERE.parent.parent/"gc_break_risk_20261124/data/paths.parquet"
CLASSES=["favourable_hit","adverse_hit","flip_first","favourable_tie","adverse_tie","neither"]


def main():
    m=pd.read_parquet(HERE/"meta.parquet",columns=["origin_id","entry_ns","signal_ns","side","scale","fold_id"])
    p=pd.read_parquet(PATH,columns=["origin_id","entry_ns","signal_ns","side","scale","flip_ns","first_15","maturity_15_ns","complete_15","support_end_ns"])
    d=m.merge(p,on=["origin_id","entry_ns","signal_ns","side","scale"],validate="one_to_one",sort=False)
    assert len(d)==len(m) and np.array_equal(d.origin_id,m.origin_id)
    t=d.maturity_15_ns.to_numpy(); flip=d.flip_ns.to_numpy()
    end=d.entry_ns.to_numpy()+900_000_000_000
    hit=d.first_15.isin(["up","down"]).to_numpy()
    fav=((d.first_15.eq("up") & d.side.eq(1)) | (d.first_15.eq("down") & d.side.eq(-1))).to_numpy()
    br=(flip>0)&(flip<end)
    assert np.all(t[hit]>=d.loc[hit,"entry_ns"]) and np.all(t[hit]<=end[hit])
    assert np.all(flip[br]>d.loc[br,"signal_ns"])
    hit_first=hit&(~br|(t<flip))
    flip_first=br&(~hit|(flip<t))
    tie=hit&br&(t==flip)
    neither=~hit&~br&d.complete_15.to_numpy()
    classes=np.select([hit_first&fav,hit_first&~fav,flip_first,tie&fav,tie&~fav,neither],
                      [0,1,2,3,4,5],default=-1).astype(np.int8)
    when=np.select([hit_first|tie,flip_first,neither],[t,flip,end],default=-1).astype(np.int64)
    known=classes>=0
    assert np.all(when[known]>=d.loc[known,"signal_ns"]) and np.all(when[known]<=d.loc[known,"support_end_ns"])
    assert np.all(when[~known]==-1)
    assert not np.any((classes==5)&~d.complete_15)
    d["race_class"]=classes;d["race_maturity_ns"]=when
    d["race_name"]=["censored" if c<0 else CLASSES[c] for c in classes]
    d["prefill_flip"]=br&(flip<=d.entry_ns.to_numpy())
    d["race_before_fill"]=known&(when<=d.entry_ns.to_numpy())
    assert np.array_equal(d.prefill_flip,d.race_before_fill)
    d[["origin_id","race_class","race_name","race_maturity_ns","prefill_flip",
       "race_before_fill"]].to_parquet(HERE/"race_labels.parquet",index=False)
    d["period"]=np.where(d.fold_id.lt(0),"initial_october","weekly_future")
    counts=d.groupby(["period","scale","race_class","race_name"],as_index=False).agg(n=("origin_id","size"),pre_fill=("prefill_flip","sum"))
    counts.to_csv(HERE/"race_counts.csv",index=False)
    schema=dict(classes=dict(enumerate(CLASSES)),censor_code=-1,unknown_maturity=-1,
        horizon="signal through entry+15min, physical flip strictly before that timer, ±4 barriers inclusive through timer around actual entry midpoint",
        training_scope="retain all eligible mechanical slots including reversals before entry+100ms; race columns are future labels only",
        maturity="first physical event ns; for ties same physical publication, for neither supported 15min timer, for censored -1",
        n=len(d),n_known=int(known.sum()),pre_fill=int(d.prefill_flip.sum()),
        both_future_independent="future after first hit or flip is not needed; unknown neither remains censored",
        counts=d.race_name.value_counts().to_dict())
    (HERE/"race_schema.json").write_text(json.dumps(schema,indent=2),encoding="utf-8")
    print(counts.to_string(index=False),flush=True)


if __name__=="__main__":main()
