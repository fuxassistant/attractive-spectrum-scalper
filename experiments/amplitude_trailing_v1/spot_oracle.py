"""Finite-menu hindsight opportunity map on pre-2023 XAUUSD closed-minute histories."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .build import sha256,write_json
from .spot_learn import N_ARM,phase,read_year


def states(x,y,fee):
    """Separate observable opportunities, possible OHLC order and missing path data."""
    geom=x.reshape(len(x),6,16);eligible=np.isfinite(geom).all(axis=2)
    risk=np.maximum(.20,.25*geom[:,:,0])[:,:,None]
    status=y[:,:,:,0];off=~eligible[:,:,None];fill=(status==1)&~off
    complete=~off&((status==0)|(status==1));missing=~off&(status==2)
    if np.any((status==4)&~off) or np.any((status!=4)&off):raise ValueError("Prefix/status mismatch")
    cash=y[:,:,:,1]-fee*fill;mae=y[:,:,:,2];gb=y[:,:,:,3]
    positive=fill&(cash>1e-7);favor=positive&(mae<=1.5*risk)&(gb<=2*risk)
    strict=fill&(cash>=.5*risk)&(mae<=.75*risk)&(gb<=risk)
    began=np.isfinite(y[:,:,:,4])&~off
    low=y[:,:,:,8]-fee*began;hi=y[:,:,:,9]-fee*began
    stand_known=~off&np.isfinite(low)&np.isfinite(hi)
    missing_standing=~off&~stand_known
    maelo=y[:,:,:,10];maehi=y[:,:,:,11]
    s_strict_lo=began&stand_known&(low>=.5*risk)&(maehi<=.75*risk)
    s_strict_hi=began&stand_known&(hi>=.5*risk)&(maelo<=.75*risk)
    s_fav_lo=began&stand_known&(low>1e-7)&(maehi<=1.5*risk)
    s_fav_hi=began&stand_known&(hi>1e-7)&(maelo<=1.5*risk)
    fields=dict(entries=began,close_known=complete,close_missing=missing,filled=fill,
              positive=positive,favorable=favor,strict=strict,standing_known=stand_known,
              standing_missing=missing_standing,standing_ambiguous=stand_known&(hi-low>1e-6),
              standing_positive_lower=began&stand_known&(low>1e-7),standing_positive_upper=began&stand_known&(hi>1e-7),
              standing_favorable_lower=s_fav_lo,standing_favorable_upper=s_fav_hi,
              standing_strict_lower=s_strict_lo,standing_strict_upper=s_strict_hi,
              both_favorable_lower=favor&s_fav_lo)
    return geom,eligible,risk,cash,mae,fields


def group_geometry(minute,geom,ok,count,year):
    # Each fixed pre-origin geometry contributes once to its predeclared stratum.
    n,g=geom.shape[:2];slots,geometry=np.where(ok)
    cycles=geom[slots,geometry,5];width=geom[slots,geometry,0]
    basis=pd.DataFrame(dict(year=year,phase=phase(minute)[slots],lookback=np.asarray([12,12,24,24,48,48])[geometry],
                    tilted=geometry%2,cycles=np.where(cycles>=2,"2+",np.where(cycles==1,"1","0")),
                    width_usd=pd.cut(width,[0,.5,1.,2.,4.,np.inf],labels=["<=.5",".5-1","1-2","2-4",">4"],include_lowest=True),
                    geometries=1))
    for k,v in count.items():
        basis[k+"_arms"]=v[slots,geometry]
        basis["any_"+k]=v[slots,geometry]>0
    return basis.groupby(["year","phase","lookback","tilted","cycles","width_usd"],observed=True).sum().reset_index()


def run_lengths(m,eligible,unknown,tag):
    """Length of consecutive qualifying 12-minute decisions, independently per phase and UTC date."""
    rows=[];ph=phase(m)
    for p in (0,1):
        use=np.flatnonzero(ph==p);begin=-1;last=-1;n=0
        for i in use:
            if begin>=0 and (m[i]-m[last]!=12 or m[i]//1440!=m[last]//1440 or not tag[i]):
                rows.append((p,int(m[begin]),int(m[last]),n,int(m[last]-m[begin])));begin=-1;n=0
            # Confirmed existence is valid even if some other actions remain censored.
            if eligible[i] and tag[i]:
                if begin<0:begin=i
                last=i;n+=1
        if begin>=0:rows.append((p,int(m[begin]),int(m[last]),n,int(m[last]-m[begin])))
    return pd.DataFrame(rows,columns=["phase","start_minute","last_minute","anchors","minutes_between_first_and_last"])


def aggregate_anchor(anchors,year,fee):
    rows=[]
    for p in (0,1):
        a=anchors[anchors.phase==p];usable=a.geometries>0;complete=usable&(a.close_missing==0)
        stand=usable&(a.standing_missing==0)
        row=dict(year=year,phase=p,fee=fee,all_slots=len(a),eligible=int(usable.sum()),
                 close_all_arms_known=int(complete.sum()),standing_all_arms_known=int(stand.sum()),
                 any_eligible_arm_filled=int((a.filled>0).sum()),
                 close_any_favorable=int((a.favorable>0).sum()),
                 close_proven_no_favorable=int(((a.favorable==0)&complete).sum()),
                 close_favorability_unknown=int(((a.favorable==0)&usable&~complete).sum()),
                 standing_guaranteed_risk_positive=int((a.standing_favorable_lower>0).sum()),
                 standing_possible_risk_positive=int((a.standing_favorable_upper>0).sum()),
                 standing_order_sensitive_existence=int(((a.standing_favorable_lower==0)&(a.standing_favorable_upper>0)).sum()),
                 standing_unresolved_when_no_possible=int(((a.standing_favorable_upper==0)&usable&~stand).sum()),
                 any_both_favorable_lower=int((a.both_favorable_lower>0).sum()),
                 any_close_strict=int((a.strict>0).sum()),any_close_positive=int((a.positive>0).sum()))
        for budget in ("half_R","one_R","one_half_R","any"):
            row["ceiling_sum_completed_"+budget]=float(a.loc[complete,"best_"+budget].sum())
        for key in ("favorable","strict","standing_favorable_lower","standing_favorable_upper"):
            row["mean_arms_"+key]=float(a.loc[usable,key].mean()) if usable.any() else 0.
        rows.append(row)
    return pd.DataFrame(rows)


def year_data(src,out,year,base_fee):
    m,x,y,_=read_year(src,year,"fit");anchors=[];geos=[];dur=[];seqs=[]
    for fee in (.20,.50,.80):
        geom,eligible,risk,cash,mae,flags=states(x,y,fee);counts={k:v.sum(axis=2,dtype=np.int16) for k,v in flags.items()}
        per=pd.DataFrame(dict(minute=m,phase=phase(m),geometries=eligible.sum(axis=1),
                              **{k:v.sum(axis=1,dtype=np.int16) for k,v in counts.items()}))
        fit=flags["filled"]
        for budget,name in ((.5,"half_R"),(1.,"one_R"),(1.5,"one_half_R"),(np.inf,"any")):
            can=fit&(mae<=budget*risk)
            qualified=np.where(can,cash,-np.inf).reshape(len(m),-1)
            best=qualified.max(axis=1)
            per["best_"+name]=np.maximum(best,0.)
        anchors.append(aggregate_anchor(per,year,fee))
        if np.isclose(fee,base_fee):
            floor=np.where(fit,cash,-np.inf).reshape(len(m),-1)
            per["best_action"]=np.where(per.best_any>0,floor.argmax(axis=1),-1)
            per.to_parquet(out/f"anchors_{year}.parquet",index=False,compression="zstd")
            geos.append(group_geometry(m,geom,eligible,counts,year))
            hold=y[:,:,:,5];arm=np.broadcast_to(np.arange(N_ARM)[None,None,:],fit.shape)
            for h in range(10):
                for side_role in range(3):
                    q=fit&(hold==h)&(arm%3==side_role)
                    dur.append(dict(year=year,hold_min=h,role=side_role,filled_alternatives=int(q.sum()),
                          positive=int((q&flags["positive"]).sum()),favorable=int((q&flags["favorable"]).sum()),
                          strict=int((q&flags["strict"]).sum())))
            for name in ("favorable","strict","standing_favorable_lower","both_favorable_lower"):
                r=run_lengths(m,per.geometries.to_numpy()>0,per.close_missing.to_numpy()>0,per[name].to_numpy()>0)
                r["year"]=year;r["condition"]=name;seqs.append(r)
    return pd.concat(anchors),pd.concat(geos),pd.DataFrame(dur),pd.concat(seqs)


def main():
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    write_json(a.out/"protocol.json",dict(version="spot_hindsight_availability_v1",years=[2012,2022],
       denominator="Each scheduled UTC anchor and separate phase; a prefix known for at least one geometry is eligible. Distinct counts refer to finite 108 plans, not independent trades. A geometry contributes once to its observation-half cycle and width strata.",
       unknown="Proven absent requires all admissible plan exits known. Partial knowledge can establish existence through an observed positive arm.",
       regular="Complete close-signal next-open paths; strict requires net>=0.50R, sampled MAE<=0.75R, giveback<=1R. Favorable requires positive net, MAE<=1.5R, giveback<=2R.",
       standing="Standing envelopes have cash and MAE, no bounded giveback. Favorable/strict figures include cash and MAE only; optimistic upper bound on joint possibility can be loose when extrema order is unknown. Conservative lower conditions must hold in every represented order.",
       budget="Highest net including WAIT=0 under realized total trade MAE <=0.5R, 1R, 1.5R, unlimited. Exact ceiling reported over anchors where every admissible arm is known. It uses future and is not a decision rule.",
       durations="Actual fill-to-exit minutes in hold table count hypothetical plans. Run lengths count consecutive confirmed qualifying 12-minute decision origins, no continuity claim between anchors. 2012 partial source. .20/.80 cost stress fixes the .50 execution path and changes only cash deduction."))
    output=[[],[],[],[]]
    for yy in range(2012,2023):
        result=year_data(a.source,a.out,yy,.5)
        for dest,v in zip(output,result):dest.append(v)
        print("Opportunity",yy,flush=True)
    byyear,bygeom,duration,runs=[pd.concat(f,ignore_index=True) for f in output]
    byyear.to_csv(a.out/"annual_phase_cost.csv",index=False);bygeom.to_parquet(a.out/"geometry.parquet",index=False)
    duration.to_csv(a.out/"duration_role.csv",index=False);runs.to_parquet(a.out/"opportunity_runs.parquet",index=False)
    write_json(a.out/"complete.json",dict(status="PRE_2023_FINITE_MENU_CEILINGS",years=list(range(2012,2023)),
             source_manifest_sha256=sha256(a.source/"complete.json"),code_sha256=sha256(Path(__file__))))


if __name__=="__main__":main()
