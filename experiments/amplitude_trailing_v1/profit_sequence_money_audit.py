"""Rebuild the frozen sequence-study outcome tensor and two physical phase-zero accounts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .verify import Checks,NS,_sha
from .profit_economics_audit import ARMS


KEY=['date','origin_ns','scale_s','side','target_frac']
METRICS=['net','mae','dd','hold']


def run(source,final,out):
    fr=json.loads((final/'freeze.json').read_text());opened=json.loads((final/'labels_opened.json').read_text())
    if opened['freeze_sha']!=_sha(final/'freeze.json') or opened['outcome_sha']!=_sha(final/'paired_outcomes.npy'):
        raise ValueError('Invalid score seal')
    dates=fr['evaluation_dates'];roles=list(fr['roles']); c=Checks()
    if max(dates)>='2026-05-01' or min(dates)<'2026-03-01':raise ValueError('Unexpected evaluation')
    dec=pd.read_parquet(final/'gated_decisions.parquet');y=np.load(final/'paired_outcomes.npy');restore=np.empty_like(y)
    ledger=pd.read_parquet(final/'portfolio.parquet')
    gate_ref=pd.read_csv(final/'gate_results.csv').query("cohort=='all'").set_index(['role','comparator'])
    grade_ref=pd.read_csv(final/'strict_favorable_transitions.csv').set_index(['role','comparator','grade','prior_pass','selected_pass'])
    gridstats=[];rr=np.empty(len(dec))
    for day in dates:
        cols=[m+'_'+a for a in ARMS for m in METRICS]
        raw=pd.read_parquet(source/'days'/(day+'.parquet'),columns=KEY+['gate_ns','relative_position','risk','status','fill_offset']+cols)
        ix=np.flatnonzero(dec.date.eq(day));d=dec.iloc[ix];g=raw[raw.gate_ns>=0]
        k=KEY+['gate_ns'];m=d[k].merge(g,on=k,validate='one_to_one')
        if len(m)!=len(d) or not m[k].reset_index(drop=True).equals(d[k].reset_index(drop=True)):raise ValueError('Order/keys mismatch')
        restore[ix]=m[cols].to_numpy('float32').reshape(len(ix),len(ARMS),len(METRICS))
        rr[ix]=m.risk
        start=pd.Timestamp(day+' 08:15',tz='UTC').value
        cut=raw[(raw.scale_s==360)&(raw.origin_ns>=start)&(raw.origin_ns<=start+720*NS*60)&((raw.origin_ns-start)%(720*NS)==0)].copy()
        # Match by hard geometry at the exogenous organizer. Source side is never inferred from realized fills.
        dirs=cut[cut.side==1].set_index(['origin_ns','target_frac']).relative_position
        idx=pd.MultiIndex.from_frame(cut[['origin_ns','target_frac']])
        cut=cut[cut.side.to_numpy()==np.where(dirs.reindex(idx).to_numpy()<=.5,1,-1)].set_index(['origin_ns','target_frac'])
        ordered=pd.MultiIndex.from_product([start+720*NS*np.arange(61),[.5,.85]],names=['origin_ns','target_frac'])
        selected=cut.reindex(ordered)
        scores=dec.iloc[ix].set_index(['origin_ns','scale_s','side','target_frac']);select_key=pd.MultiIndex.from_arrays(
            [ordered.get_level_values('origin_ns'),selected.scale_s,selected.side,ordered.get_level_values('target_frac')],names=scores.index.names)
        joined=scores.reindex(select_key);eligible=selected.side.notna().to_numpy();gated=selected.gate_ns.ge(0).to_numpy()
        n=len(selected);idles=~eligible|selected.status.isin([0,3]).to_numpy()
        for role in roles:
            arm=joined['arm_'+role].fillna(0).to_numpy(int)
            if np.any(arm[~gated]):raise ValueError('Action outside live profit gate')
            ref=ledger[(ledger.date==day)&(ledger.role==role)].set_index(['origin_ns','target_frac']).loc[ordered]
            c('schedule_side_status_gate',np.array_equal(eligible,ref.eligible)&
              np.allclose(ref.side,selected.side,equal_nan=True)&np.allclose(ref.status,selected.status,equal_nan=True)&
              np.array_equal(arm,ref.arm)&np.array_equal(gated,ref.gate_ns.ge(0)),[day,role])
            for met in METRICS:
                p=selected[[met+'_'+a for a in ARMS]].to_numpy()
                money=p[np.arange(n),arm].copy()
                if met=='net':money[idles]=0.
                c('cash_ledger_'+met,np.isclose(money,ref[met],rtol=0,atol=1e-7,equal_nan=True),[day,role])
                if met=='net':c('cash_censor',np.isnan(money)==ref.unknown)
    c('archive_tensor',np.isclose(restore,y,rtol=0,atol=0,equal_nan=True))
    c('complete_menu',np.isfinite(restore).all((1,2)).sum()==opened['all_arms_complete'])
    for (role,base),z in gate_ref.iterrows():
        a=dec['arm_'+role].to_numpy();b=dec['arm_'+base].to_numpy()
        y1=restore[np.arange(len(dec)),a].astype(float);y0=restore[np.arange(len(dec)),b].astype(float)
        ok=np.isfinite(y1).all(1)&np.isfinite(y0).all(1);delta=y1[:,0]-y0[:,0]
        c('shared_gate_pnl',np.isclose([ok.sum(),(~ok).sum(),np.nansum(y1[ok,0]),np.nansum(y0[ok,0]),np.nansum(delta[ok])],
          [z.complete_pairs,z.unknown_pairs,z.selected_net,z.comparator_net,z.delta_sum],atol=.003,rtol=0),[role,base])
        for grade in ['strict','favorable']:
            def calc(arr):
                net,mae,dd=arr[:,0],arr[:,1],arr[:,2]
                if grade=='strict':return (net>=.5*rr-1e-6)&(mae<=.75*rr+1e-6)&(dd<=rr+1e-6)
                return (net>1e-6)&(mae<=1.5*rr+1e-6)&(dd<=2*rr+1e-6)
            u,v=calc(y0),calc(y1)
            for i in (0,1):
                for j in (0,1):
                    inc=ok&(u==i)&(v==j);rp=grade_ref.loc[(role,base,grade,i,j)]
                    c('paired_grade_transitions',np.isclose([inc.sum(),delta[inc].sum(),(inc&(a!=b)).sum()],
                        [rp.rows,rp.net_delta,rp.changed_actions],atol=.003,rtol=0),[role,base,grade,i,j])
    for target,sets in ledger.groupby('target_frac'):
        hard=sets[sets.role=='hard'].set_index(['date','origin_ns']).net
        for role,shelf in sets.groupby('role'):
            shelf=shelf.set_index(['date','origin_ns']);net=shelf.net
            usable=net.notna()&hard.notna()
            gridstats.append(dict(role=role,frac=target,dates=len(dates),scheduled=len(shelf),gated=int(shelf.gate_ns.ge(0).sum()),
                comparable=int(usable.sum()),filled=int(shelf.fill_offset.ge(0).sum()),known_money=float(net[usable].sum()),
                known_hard=float(hard[usable].sum()),delta=float((net[usable]-hard[usable]).sum())))
    result=dict(**c.record(),dates=len(dates),gated_rows=len(y),economic_rows=len(ledger),gate_outcome_coordinates=y.size,
                outcomes_sha=opened['outcome_sha'],physical_accounts=gridstats)
    out.mkdir(exist_ok=True,parents=True);(out/'frozen_outcomes_independent.json').write_text(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['source','final','out']:p.add_argument(n,type=Path)
    a=p.parse_args();r=run(a.source,a.final,a.out);print(json.dumps({k:v for k,v in r.items() if k!='physical_accounts'},indent=2));raise SystemExit(r['status']!='PASS')
