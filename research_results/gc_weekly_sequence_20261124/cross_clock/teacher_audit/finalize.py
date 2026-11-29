"""Aggregate independent checks and compare the published weekly teacher contrasts."""
import json
import numpy as np
import pandas as pd
from economics import HERE,CROSS


def main():
    phy=pd.read_csv(HERE/'physical_probes.csv')
    assert phy.origin_id.nunique()==20 and len(phy)==40
    assert phy.groupby(['clock','stratum']).size().eq(5).all()
    checkpoints=pd.read_csv(HERE/'forecasts_reproduced.csv')
    refits=json.loads((HERE/'refits.json').read_text())
    econ=json.loads((HERE/'economic_verification.json').read_text())
    assert econ['reference_crosscheck']=={'score_rows':36,'account_rows':18}
    assert len(checkpoints)==12 and checkpoints.maximum_error.max()==0
    assert len(refits)==4 and all(x['updates']==384 and x['max_weight_difference']==0 and x['mean_loss_error']==0 for x in refits)
    whole=pd.read_csv(HERE/'accounts.csv')
    week=pd.read_csv(HERE/'weekly.csv')
    canon=pd.read_csv(CROSS/'teacher_pairs.csv')
    blocks=np.arange(4)[None,None,:]+np.random.default_rng(20261124).integers(44,size=(3000,11,1))
    ix=(blocks%44).reshape(3000,44);errs=[]
    for row in canon.itertuples():
        g=week[week.arch.eq(row.arch)&week.target.eq(row.target)].pivot(index='fold',columns='mode',values=row.metric)
        ablation={'timer_trained':'timer','hidden_large':'5_hidden_large'}[row.change]
        delta=(g[ablation]-g['5']).to_numpy();q=np.quantile(delta[ix].mean(axis=1),[.025,.975])
        expected=[row.delta_week,row.lo,row.hi];out=[np.mean(delta),*q]
        np.testing.assert_allclose(out,expected,atol=1e-6)
        errs.append(float(np.abs(np.asarray(out)-expected).max()))
    data=dict(status='verified',economic=econ,normalization=json.loads((HERE/'normalization.json').read_text()),
         first_month_independent_refits=len(refits),first_month_reproduced_updates=sum(r['updates'] for r in refits),
         first_month_reproduced_parameter_tensors=sum(r['parameter_tensors'] for r in refits),max_weight_error=0,
         checkpoints_checked=len(checkpoints),prediction_rows_checked=int(checkpoints.probes.sum()),
         stored_outputs_reproduced=int(5*checkpoints.probes.sum()),max_forecast_error=0,
         physical_cases=phy.origin_id.nunique(),physical_end_checks=len(phy),physical_checks_by_stratum=
         {key:int(val) for key,val in phy.groupby('stratum').origin_id.nunique().items()},
         independently_recomputed_weekly_contrasts=len(errs),max_contrast_error=max(errs),
         active_cash_policies_checked=len(whole),positive_cash_policies=int(whole.net.gt(0).sum()),
         native_costs='executable bid/ask at signal + 100ms and close + 100ms, zero extra commission',
         limits=['Source code for network architecture and objective reused; first-month numerical training replayed from random initialization.',
                 'For later fits, official stored checkpoints exist only at folds 21 and 43; cash/teacher metrics cover all 44 promised schedules.',
                 'Physical probes cover 20 selected disjoint examples; full bank checked algebraically for censoring, equality and maturity.'])
    (HERE/'verification.json').write_text(json.dumps(data,indent=2))
    print('Verified',data['stored_outputs_reproduced'],'forward values;',data['first_month_reproduced_parameter_tensors'],'tensors;',len(phy),'source quote/clock endpoints.')


if __name__=='__main__':main()
