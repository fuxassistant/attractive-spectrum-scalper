"""Where full edge-to-edge cycles disappear between an eligible range proposal and the first profitable gate."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .profit_sequence_data import DEST,SOURCE,KEY,save_json


def by_state(q,grain,period,axis):
    rows=[]
    for (scale,value),v in q.groupby(['scale_s',axis],observed=True):
        rows.append(dict(grain=grain,period=period,axis=axis,scale_s=int(scale),state=str(value),sessions=v.date.nunique(),
            proposals=len(v),filled=int(v.filled.sum()),gate=int(v.gate.sum()),uncertain_gate=int(v.uncertain.sum()),
            gate_share_lower=v.gate.mean(),gate_share_upper=(v.gate|v.uncertain).mean()))
    return rows


def run(root=DEST):
    out=root/'development_range_funnel'
    out.mkdir(exist_ok=True)
    days=[d for d in json.loads((SOURCE/'protocol.json').read_text())['dates'] if d<'2026-03-01']
    wanted=KEY+['width','iterations','center_crossings','gate_ns','fill_offset','status']
    source=pd.concat([pd.read_parquet(SOURCE/'days'/(d+'.parquet'),columns=wanted) for d in days],ignore_index=True)
    source['filled']=source.fill_offset.ge(0)
    source['gate']=source.gate_ns.ge(0)
    source['uncertain']=source.status.eq(2)&~source.gate
    source['cycle_band']=source.iterations.clip(upper=3).astype(int).astype(str).replace({'3':'3+'})
    source['center_band']=pd.cut(source.center_crossings,[-1,0,1,3,6,np.inf],labels=['0','1','2..3','4..6','7+'])
    identity=['date','origin_ns','scale_s']
    groups=source.groupby(identity,sort=False)
    if groups.size().ne(4).any() or groups.iterations.nunique().ne(1).any() or groups.center_crossings.nunique().ne(1).any():
        raise ValueError('A unique range must have four sibling proposals sharing both cycle counts')
    ranges=groups.agg(filled=('filled','any'),gate=('gate','any'),uncertain=('uncertain','any'),
        cycle_band=('cycle_band','first'),center_band=('center_band','first')).reset_index()
    ranges['uncertain'] &= ~ranges.gate
    rows=[]
    combo=[]
    for z in [source,ranges]:
        grain='one_range_origin_and_scale' if z is ranges else 'one_side_and_target'
        for period,window in [('October-February',z),('December-February',z[z.date.ge('2025-12-01')])]:
            for feat in ['cycle_band','center_band']:
                rows.extend(by_state(window,grain,period,feat))
            for (cycles,center),v in window.groupby(['cycle_band','center_band'],observed=True):
                combo.append(dict(grain=grain,period=period,full_cycles=cycles,center_crossings=center,
                    proposals=len(v),filled=int(v.filled.sum()),gates=int(v.gate.sum()),uncertain=int(v.uncertain.sum()),sessions=v.date.nunique()))
        if z is ranges:
            ranges.loc[:,identity+['filled','gate','uncertain','cycle_band','center_band']].to_parquet(
                out/'range_stage_keys.parquet',index=False)
    tab=pd.DataFrame(rows)
    totals=tab.groupby(['grain','period','axis','state'])[['proposals','filled','gate','uncertain_gate']].sum()
    totals['fraction_of_proposals']=totals.proposals/totals.groupby(level=['grain','period','axis']).proposals.transform('sum')
    totals['fraction_of_gates']=totals.gate/totals.groupby(level=['grain','period','axis']).gate.transform('sum')
    totals['gate_share_lower']=totals.gate/totals.proposals
    totals['gate_share_upper']=(totals.gate+totals.uncertain_gate)/totals.proposals
    tab.to_csv(out/'funnel_by_scale.csv',index=False)
    totals.to_csv(out/'funnel_all_scales.csv')
    pd.DataFrame(combo).to_csv(out/'full_cycle_vs_center_crossing.csv',index=False)
    save_json(out/'receipt.json',dict(dates=days,source_proposal_rows=len(source),unique_range_proposals=len(ranges),
        underlying_origin_clocks=int(ranges.origin_ns.nunique()),side_target_siblings=4,gate_rows=int(source.gate.sum()),
        unique_ranges_reaching_any_gate=int(ranges.gate.sum()),interpretation='One range fixes an origin and scale. Both side and target variants are collapsed at the range level. At the proposal-row grain the gate is known if observed, unknown if absent on a censored hard path, and otherwise absent. A unique range has an observed gate if any sibling does. Only admitted geometries of width at least 0.50 are in this source. The two range halves identify previously frozen boundaries and the subsequent visits, with cycle = floor(edge alternations / 2). Center crossings are weaker and answer a different question.'))
    return totals


if __name__=='__main__':
    print(run())
