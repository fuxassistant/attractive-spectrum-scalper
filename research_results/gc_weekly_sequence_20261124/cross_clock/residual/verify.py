"""Independent numerical and physical-prefix tests of the paired experiment."""
from pathlib import Path
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from data import HERE,CROSS,RUN,replay,NS


def independent_geometry(row,t,mid,zero):
    asof=t.searchsorted(row.signal_ns,"right")
    assert asof and t[asof-1]==row.signal_ns
    prefix=mid[:asof]
    changed=prefix[np.r_[True,np.diff(prefix)!=0]]
    exact=np.flatnonzero((changed-zero)%(5*NS)==0)
    if not exact.size:
        return 0.,0.,np.nan,np.nan,.5
    close=changed[exact[0]]
    direction=0
    for price in changed[exact[0]+1:]:
        difference=int(price-close)
        sign=np.sign(difference)
        bodies=abs(difference)//(5*NS)
        if bodies < (2 if direction==-sign and sign else 1):continue
        close+=sign*bodies*5*NS
        direction=sign
    current=changed[-1];side=row.side
    f=side*(close+side*5*NS*(1+(direction==-side))-current)/NS
    inv=side*(current-close+side*5*NS*(1+(direction==side)))/NS
    return 1.,side*direction,f,inv,inv/(f+inv)


def prefix_checks(d):
    cat=replay.archive.replay.source_catalog()
    sessions=pd.read_csv(replay.OLD/"data/sessions.csv").set_index(["date","symbol"]).zero
    sample=[]
    for j in [-1,0,20,43]:
        # Selection uses timestamps, never activity, outcomes or the direction eventually taken.
        rows=d[d.fold_id.eq(j)]
        ids=np.linspace(0,len(rows)-1,4).astype(int)
        sample.append(rows.iloc[ids])
    tests=pd.concat(sample).drop_duplicates("origin_id")
    results=[]
    for (utc,date),g in tests.groupby(["utc_date","date"]):
        lo,hi=replay.archive.session_hours.session_bounds_ns(date)
        q=pq.read_table(Path(cat[utc][0]["market"])/"quotes.parquet",columns=replay.archive.QCOL,
              filters=[("available_ns",">=",lo),("available_ns","<",hi)],use_threads=False)
        arrays={c:q[c].to_numpy() for c in q.column_names}
        keep=np.r_[np.diff(arrays["available_ns"])!=0,True];arrays={c:v[keep] for c,v in arrays.items()}
        segments={arrays["available_ns"][a]:(a,b) for a,b in replay.archive.runs(arrays)}
        for z in g.itertuples():
            a,b=segments[z.segment_start]
            t=arrays["available_ns"][a:b];mid=(arrays["bid_nano"][a:b]+arrays["ask_nano"][a:b])//2
            geom=independent_geometry(z,t,mid,int(sessions.loc[(date,z.symbol)]))
            expected=[int(z.grid_init),z.align,z.dist_next_follow,z.dist_next_reverse,z.geometry]
            np.testing.assert_allclose(geom,expected,atol=1e-12,equal_nan=True)
            results.append(dict(origin_id=z.origin_id,fold_id=z.fold_id,signal_ns=z.signal_ns,known_quotes=int(t.searchsorted(z.signal_ns,"right")),
                grid_init=z.grid_init,dist_follow=z.dist_next_follow,dist_reverse=z.dist_next_reverse))
    pd.DataFrame(results).to_csv(HERE/"native_prefix_checks.csv",index=False)
    return len(results)


def main():
    d=pd.read_parquet(HERE/"rows.parquet");cfg=json.loads((HERE/"layout.json").read_text())
    x=np.load(HERE/"inputs.npz");np.testing.assert_array_equal(d.origin_id,x["origin_id"])
    fin=d.paired.to_numpy()
    np.testing.assert_allclose((d.real_drift-d.midnull)[fin],d.residual[fin],atol=1e-12)
    np.testing.assert_allclose((d.mirror_drift-d.midnull)[fin],-d.residual[fin],atol=1e-12)
    array=d[["real_follow","real_opp","mirror_follow","mirror_opp"]].to_numpy()
    for j,stem in enumerate(["real","mirror"]):
        np.testing.assert_allclose(d[stem+"_cost"]+d[stem+"_drift"],-array[:,2*j+1],atol=1e-12,equal_nan=True)
        assert (d[stem+"_cost"].dropna()>0).all()
    full=pd.read_parquet(CROSS/"mirror/paths.parquet")
    octo=pd.read_parquet(HERE/"october_mirror.parquet")
    for g in [full,octo]:
        timer=(g.real_timer_f-g.real_timer_i)/2
        reflecting=(g.mirror_timer_f-g.mirror_timer_i)/2
        np.testing.assert_allclose(timer,-reflecting,rtol=0.,atol=1e-10,equal_nan=True)
    source=pd.read_parquet(RUN/"small_bricks/meta.parquet",columns=["origin_id","signal_ns","seq_start_ns","seq_end_ns","segment_start"])
    source=source.set_index("origin_id",verify_integrity=True).loc[d.origin_id]
    seq_valid=x["seq"][:,:,-1]>0
    assert np.all(np.diff(seq_valid.astype(np.int8),axis=1)>=0)
    observed=seq_valid.any(1)
    assert (source.seq_end_ns.to_numpy()[observed]<=d.signal_ns.to_numpy()[observed]).all()
    assert (source.seq_start_ns.to_numpy()[observed]>=d.segment_start.to_numpy()[observed]).all()
    assert (np.isfinite(x["prior"][d.fold_id.ge(0)])).all()
    receipts=pd.read_csv(RUN/"small_models/early_risk_receipts.csv").dropna(subset=["latest_label","first_signal"])
    assert (receipts.latest_label<receipts.first_signal).all()
    assert len(set(cfg["fields"]))==len(cfg["fields"])
    assert not any(k.startswith(("real_","mirror_")) or k in ["residual","midnull","entry_mid","support_end_ns","mature_ns"] for k in cfg["fields"])
    count=prefix_checks(d)
    updates={};generations=0
    for f in HERE.glob("*_*/fits.csv"):
        fits=pd.read_csv(f)
        assert len(fits)==88 and fits.fold.nunique()==44 and fits.initial_weights.nunique()==1
        assert (fits.train_max_mature_ns<fits.first_score_ns).all()
        for col in ["sample_order","initial_weights","updates","train_pairs","trained_new","old_replay","target_scale"]:
            assert fits.groupby("fold")[col].nunique().eq(1).all()
        assert fits.groupby("fold").final_weights.nunique().eq(2).all()
        updates[f.parent.name]=int(fits[fits.target.eq("raw")].updates.sum())
        generations+=len(fits)
    components=HERE/"components"
    comp_proofs=[]
    cash_rows=0
    if (components/"reconstructed.parquet").is_file():
        reconstructed=pd.read_parquet(components/"reconstructed.parquet")
        actual=d[d.fold_id.ge(0)].reset_index(drop=True).set_index("origin_id",verify_integrity=True)
        summary=pd.read_csv(components/"economics.csv").query("scenario=='mandatory'").set_index(["arch","seed","method"])
        for (arch,seed),group in reconstructed.groupby(["arch","seed"]):
            scored=group.set_index("origin_id",verify_integrity=True).loc[actual.index]
            np.testing.assert_allclose(scored.symmetric_plus_residual,scored.symmetric+scored.residual,atol=1e-6)
            np.testing.assert_allclose(scored.geometry_plus_residual,scored.geometry+scored.residual,atol=1e-6)
            for method in ["raw","residual","symmetric","symmetric_plus_residual","geometry","geometry_plus_residual"]:
                side=np.sign(scored[method].to_numpy());side[side==0]=1
                known=actual.real_follow.notna();cash=np.where(side>=0,actual.real_follow,actual.real_opp)
                ref=summary.loc[(arch,seed,method)]
                assert known.sum()==ref.known
                np.testing.assert_allclose(np.nansum(cash),ref.net,atol=1e-8)
                cash_rows+=1
        for path in components.glob("*_*/fits.csv"):
            aux=pd.read_csv(path).set_index("fold")
            base=pd.read_csv(HERE/path.parent.name/"fits.csv").query("target=='raw'").set_index("fold")
            exact=["sample_order","initial_weights","updates","train_pairs","target_scale","params"]
            assert len(aux)==len(base)==44
            for col in exact:np.testing.assert_array_equal(aux[col],base[col])
            comp_proofs.append(len(aux))
        assert len(comp_proofs)==4 and cash_rows==36
        assert (pd.read_csv(components/"geometry_fit.csv").eval("latest < first")).all()
    rec=dict(initial=len(octo),forward_rows=len(full),real_outer_known=int(full.real_follow.notna().sum()),
             both_outer_known=int((full.real_follow.notna()&full.mirror_follow.notna()).sum()),first_month_both=int(octo.real_follow.notna().mul(octo.mirror_follow.notna()).sum()),
             independent_native_prefix_states=count,matched_model_generations=generations,optimizer_updates_per_single_target=updates,
             fixed_timer_antisymmetry_rows=len(d),supported_prefix_age_rows=int(observed.sum()),
             component_generations_with_identical_optimizer_and_initial_weights=sum(comp_proofs),
             independently_reproduced_component_cash_combinations=cash_rows)
    (HERE/"verification.json").write_text(json.dumps(rec,indent=2),encoding="utf-8")
    print(rec)


if __name__=="__main__":main()
