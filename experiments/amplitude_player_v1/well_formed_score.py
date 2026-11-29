"""Score the separately sealed geometry comparator only after official release of test outcomes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.amplitude_trailing_v1.build import sha256,write_json
from . import account,runner
from .well_formed_entries import SOURCES,guard


def summary(z):
    done=z[z.closed];dd,streak=account.risk_path(z)
    return dict(slots=len(z),dates=z.date.nunique(),sent=int(z.sent.sum()),filled=int(z.filled.sum()),closed=len(done),
        unknown=int(z.unknown.sum()),long=int((z.sent&z.side.eq(1)).sum()),short=int((z.sent&z.side.eq(-1)).sum()),
        known_net=z.net.sum(),gross=z.gross.sum(),per_closed=done.net.mean(),winners=int(done.net.gt(0).sum()),
        strict=int(done.strict.sum()),favorable=int(done.favorable.sum()),margin_gate=int((z.sent&z.gate_status.eq(1)).sum()),
        chosen_trail=int(z.arm.gt(0).sum()),executed_amendment=int(z.amendments.gt(0).sum()),
        known_drawdown=dd,losing_streak=streak,known_mae=done.mae.mean(),known_giveback=done.giveback.mean(),mean_hold=done.hold_min.mean())


def compare(z,b,adaptive,ref_adaptive):
    if not np.array_equal(z.episode_id,b.episode_id):raise ValueError('Different scheduled episodes')
    same=z.event_id.eq(b.event_id)&z.arm.eq(b.arm)
    uncertain_gate=(adaptive!=ref_adaptive)&(z.unknown|b.unknown)&z.gate_status.eq(2)
    determined=same&~uncertain_gate
    delta=(z.net-b.net).mask(determined,0.);day=delta.groupby(z.date).sum();lo,hi=account.date_interval(day)
    return dict(slots=len(z),common_known=int((z.net.notna()&b.net.notna()).sum()),unresolved=int(delta.isna().sum()),
         same_entry=int((z.sent&z.event_id.eq(b.event_id)).sum()),different_entry=int(z.event_id.ne(b.event_id).sum()),
         changed_known_cash=int(delta.abs().gt(1.e-8).sum()),known_difference=delta.sum(),week_lo=lo,week_hi=hi,
         positive_dates=int(day.gt(1.e-8).sum()),negative_dates=int(day.lt(-1.e-8).sum()),without_top_two_dates=day.sort_values().iloc[:-2].sum())


def run(root):
    proof=guard(root);base=root/'well_formed_v1';frozen=runner.read(base/'action_seal.json')
    if frozen['rules']!=proof or frozen['entry']!=sha256(base/'entry_seal.json'):raise ValueError('Supplementary freeze changed')
    out=base/'score';out.mkdir(exist_ok=False);sums=[];pairs=[];ledger=[];used={}
    for source,(_,rundir) in SOURCES.items():
        p=root/rundir;seal=runner.read(p/'scored.json');inputs=p/'score'/'event_outcomes.parquet';orig=p/'score'/'ledger.parquet'
        if frozen['sources'][source]['original_gate_seal']!=seal['action_seal'] or sha256(inputs)!=seal['event_outcomes']:
            raise ValueError('Main outcomes do not match the gated source')
        original_rec=runner.read(p/'score'/'receipt.json')
        if original_rec['files']['ledger.parquet']!=sha256(orig):raise ValueError('Original evaluated account changed')
        path=base/source/'actions.parquet'
        if sha256(path)!=frozen['sources'][source]['actions']:raise ValueError('Diagnostic action file changed')
        new=account.score_book(pd.read_parquet(path),pd.read_parquet(inputs));new['source']=source;ledger.append(new)
        main=pd.read_parquet(orig);groups=account.cohort_dates() if source=='project' else {'november':set(new.date)}
        for cohort,dates in groups.items():
            nr={k:v.sort_values('episode_id').reset_index(drop=True) for k,v in new[new.date.isin(dates)].groupby('role')}
            old={k:v.sort_values('episode_id').reset_index(drop=True) for k,v in main[main.date.isin(dates)].groupby('role')}
            for name,z in nr.items():
                ident=dict(source=source,cohort=cohort,role=name);sums.append(dict(**ident,**summary(z)))
                control=name.rsplit('_',1)[0]+'_hard';was_active=name.startswith('wf_active');managed=name.endswith('managed')
                old_name=('active_player' if managed else 'active_same_entry_hard') if was_active else ('mechanical_managed' if managed else 'mechanical_hard')
                refs=[('wait',old['wait'],False),(old_name,old[old_name],managed)]
                if managed:refs.append((control,nr[control],False))
                for ref,rows,ref_managed in refs:pairs.append(dict(**ident,reference=ref,**compare(z,rows,managed,ref_managed)))
        used[source]=dict(release=sha256(p/'scored.json'),original_ledger=sha256(orig))
    pd.DataFrame(sums).to_csv(out/'accounts.csv',index=False);pd.DataFrame(pairs).to_csv(out/'pairs.csv',index=False)
    pd.concat(ledger,ignore_index=True).to_parquet(out/'supplementary_ledger.parquet',index=False,compression='zstd')
    write_json(out/'complete.json',dict(status='ADDITIONAL_PRE_Y_COMPARATOR_SCORED',time_utc=runner.stamp(),action=sha256(base/'action_seal.json'),
         source_inputs=used,score_code=sha256(Path(__file__)),uncertainty='Calendar weeks, same known slot account with explicit unresolved values. Less than five calendar weeks has no interval.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--released',action='store_true',required=True,
                     help='Use only after receiving official authorization to inspect test outcomes.')
    a=p.parse_args();run(a.root)
