"""Train the XAUUSD range player's admission, paired protection and managed-entry value.

Only explicit development years can be opened here. Entry and gate inference take separate
as-of tables, do not read data files, and ignore columns outside their feature allowlists.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

from .events import FEATURES as ENTRY_FEATURES
from .execution import PROTECTION_FEATURES


ROOT = Path('research_results/amplitude_player_v1')
EVENT_ROOT = ROOT / 'events_dev_v1'
EXEC_ROOT = ROOT / 'execution_dev_v1'
DEST = ROOT / 'learner_dev_v1'
KEY = ['event_id','episode_id','decision_minute','side']
GATE_KEYS = ['event_id','gate_status','gate_minute']
GATE_FEATURES = list(dict.fromkeys(['side','risk_unit',*PROTECTION_FEATURES]))
ARMS = ['hard','moderate','tight']
FIT = tuple(range(2013,2022))
TUNE = (2022,2023)
CHECK = (2024,2025)
CROSS = [((2016,2017),2015),((2018,2019),2017),((2020,2021),2019)]
MARGINS = (0.,.05,.10,.20)
STOP_MARGIN_R = .025
TAIL_PENALTY_R = .10
ESTIMATORS = 44
COST = .50


def digest(path):
    with open(path,'rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def dump_json(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,default=lambda o:o.item()),encoding='utf8')
    temp.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def year_minutes(year):
    return pd.Timestamp(f'{year}-01-01',tz='UTC').value//60_000_000_000


def feature_matrix(frame,columns):
    if len(columns)!=len(set(columns)):
        raise ValueError('Repeated causal feature')
    return frame.loc[:,columns].to_numpy(dtype='float32',copy=False)


def location_targets(events,observation,bars):
    """Nine minute outcomes relative to this decision. Close of source minute m is visible at m+1."""
    if observation.episode_id.duplicated().any() or bars.minute.duplicated().any():
        raise ValueError('Repeated observation or bar clock')
    obs=observation.set_index('episode_id').reindex(events.episode_id)
    if obs.end_reason.isna().any() or obs.end_reason.lt(0).any():
        raise ValueError('A released entry must have an observed birth')
    d=events.decision_minute.to_numpy('int64')
    horizon=d+9
    termination=obs.end_minute.to_numpy('int64')
    gap=obs.end_reason.to_numpy()==3
    first_missing=obs.first_unobserved_minute.to_numpy('int64')
    if ((~gap)&(termination<=d)).any() or (gap&(first_missing<d)).any():
        raise ValueError('An event was offered after its range ended')
    survives=np.where(gap,np.where(first_missing>=horizon,1.,np.nan),termination>horizon).astype('float32')
    t=bars.minute.to_numpy('int64')
    closes=bars.close.to_numpy(dtype=float)
    if np.any(np.diff(t)<=0):
        raise ValueError('Nonchronological bar table')
    center=(events.lower.to_numpy()+events.upper.to_numpy())*.5
    if not (np.isfinite(center)&events.side.isin([-1,1]).to_numpy()).all():
        raise ValueError('Invalid range walls/side')
    found=np.zeros(len(events),bool)
    observed=np.ones(len(events),bool)
    for offset in range(9):
        m=d+offset
        index=t.searchsorted(m)
        safe=np.minimum(index,len(t)-1)
        valid=(index<len(t))&(t[safe]==m)&np.isfinite(closes[safe])
        # At the instant of a confirmed break/expiry the zone is already closed.
        active=np.where(gap,m<first_missing,m+1<termination)
        observed &= ~active | valid
        reached=events.side.to_numpy()*(closes[safe]-center)>=-1e-9
        found |= active&observed&valid&reached
    lost=(gap&(first_missing<horizon))|~observed
    returned=np.where(found,1.,np.where(lost,np.nan,0.)).astype('float32')
    return np.column_stack([survives,returned])


@dataclass
class Frames:
    entry: pd.DataFrame
    gate: pd.DataFrame
    cash: np.ndarray
    mae: np.ndarray
    giveback: np.ndarray
    location: np.ndarray
    years: np.ndarray
    episode_ids: np.ndarray
    inputs: list


def read_year(year,event_root,exec_root):
    if year not in FIT+TUNE+CHECK:
        raise ValueError('The learner only admits the registered 2013–2025 development years')
    ef,xf=event_root/str(year),exec_root/str(year)
    er,xr=ef/'complete.json',xf/'complete.json'
    if not er.is_file() or not xr.is_file():
        raise FileNotFoundError(f'Development year {year} does not yet have both receipts')
    cols=list(dict.fromkeys(KEY+list(ENTRY_FEATURES)))
    ev=pd.read_parquet(ef/'events.parquet',columns=cols)
    ep=pd.read_parquet(ef/'episodes.parquet',columns=['episode_id','lower','upper'])
    ob=pd.read_parquet(ef/'observation.parquet',columns=['episode_id','end_reason','end_minute','first_unobserved_minute'])
    b=pd.read_parquet(ef/'bars.parquet',columns=['minute','close'])
    if ev.event_id.duplicated().any() or ep.episode_id.duplicated().any() or not ev.episode_id.isin(ep.episode_id).all():
        raise ValueError('Nonunique or orphan source entry')
    # Every outcome used in a development year is matured inside that year.
    if not ((ev.decision_minute>=year_minutes(year))&(ev.decision_minute+9<year_minutes(year+1))).all():
        raise ValueError(f'Entry target exits its year {year}')
    geometry=ev[KEY].merge(ep,on='episode_id',validate='many_to_one',sort=False)
    labels=location_targets(geometry,ob,b)
    g=pd.read_parquet(xf/'decisions.parquet',columns=list(dict.fromkeys(GATE_KEYS+GATE_FEATURES)))
    if g.event_id.duplicated().any() or set(ev.event_id)!=set(g.event_id):
        raise ValueError('Gate and entry IDs differ')
    g=g.set_index('event_id').loc[ev.event_id].reset_index()
    if not np.allclose(g.risk_unit,ev.risk_unit) or not np.array_equal(g.side,ev.side):
        raise ValueError('Entry and gate have different risk or side')
    led=pd.read_parquet(xf/'ledger.parquet',columns=['event_id','arm','status','net','mae','giveback'])
    if len(led)!=3*len(ev) or led.duplicated(['event_id','arm']).any() or set(led.arm)!={0,1,2}:
        raise ValueError('Incomplete treatment group structure')
    values=[]
    led=led.set_index(['event_id','arm'])
    index=pd.MultiIndex.from_product([ev.event_id,[0,1,2]],names=['event_id','arm'])
    led=led.reindex(index)
    if not led.status.isin([1,2]).all() or not np.array_equal(led.net.isna(),led.status.eq(2)):
        raise ValueError('Missing paired status or zero-filled unknown')
    for k in ['net','mae','giveback']:
        values.append(led[k].to_numpy(dtype='float32').reshape(-1,3))
    return Frames(ev,g,*values,labels,np.full(len(ev),year,'int16'),ep.episode_id.to_numpy(),
        [dict(year=year,event_receipt=digest(er),execution_receipt=digest(xr))])


def read_years(years,event_root,exec_root):
    parts=[read_year(y,event_root,exec_root) for y in years]
    return Frames(pd.concat([p.entry for p in parts],ignore_index=True),pd.concat([p.gate for p in parts],ignore_index=True),
        *[np.concatenate([getattr(p,k) for p in parts]) for k in ['cash','mae','giveback','location','years','episode_ids']],
        [v for p in parts for v in p.inputs])


def weights(events):
    # Each observed date and each represented range within it contribute equal mass.
    episode=events.episode_id.to_numpy('int64')
    e,inv,n=np.unique(episode,return_inverse=True,return_counts=True)
    _,day_inv,day_n=np.unique(e//1440,return_inverse=True,return_counts=True)
    w=1./(n[inv]*day_n[day_inv[inv]])
    return w/w.mean()


def fit_head(x,target,w,seed):
    x=np.ascontiguousarray(x,dtype='float32')
    target=np.asarray(target,dtype='float64').reshape(len(x),-1)
    if not len(x) or not np.isfinite(target).all():
        raise ValueError('Empty or censored batch presented as known supervision')
    mu=np.average(target,axis=0,weights=w)
    sd=np.sqrt(np.average((target-mu)**2,axis=0,weights=w))
    sd=np.where(sd<1e-7,1.,sd)
    floor=max(12,min(96,int(np.sqrt(len(x))*.35)))
    model=None
    if len(x)>=2*floor and (np.ptp(target,axis=0)>1e-7).any():
        model=ExtraTreesRegressor(n_estimators=ESTIMATORS,max_depth=12,min_samples_leaf=floor,
            max_features=.8,random_state=seed,n_jobs=3)
        model.fit(x,(target-mu)/sd,sample_weight=w)
        model.n_jobs=1
    return dict(model=model,mean=mu,sd=sd,n=len(x),features=x.shape[1],min_leaf=floor)


def project(head,x):
    if x.shape[1]!=head['features']:
        raise ValueError('Prediction feature count differs from training')
    n=len(x)
    if head['model'] is None or not n:
        return np.broadcast_to(head['mean'],(n,len(head['mean']))).copy()
    p=np.asarray(head['model'].predict(x)).reshape(n,-1)
    return p*head['sd']+head['mean']


def stopped_value(cash,selected):
    """Zero delta is identified whenever both policies give the identical instruction."""
    ids=np.arange(len(selected))
    d=cash[ids,selected]-cash[:,0]
    return np.where(selected==0,0.,d)


def fit_stop(data,ix):
    valid=ix[(data.gate.gate_status.to_numpy()[ix]==1)&np.isfinite(data.cash[ix]).all(1)]
    if not len(valid):
        raise ValueError('No complete first-profit gate in this fit')
    g=data.gate.iloc[valid]
    x=feature_matrix(g,GATE_FEATURES)
    r=g.risk_unit.to_numpy()[:,None]
    cash=(data.cash[valid,1:]-data.cash[valid,0][:,None])/r
    mae=(data.mae[valid,1:]-data.mae[valid,0][:,None])/r
    dd=(data.giveback[valid,1:]-data.giveback[valid,0][:,None])/r
    y=np.column_stack([cash,cash<-.25-1e-7,mae,dd])
    return fit_head(x,y,weights(data.entry.iloc[valid]),3493)


def predict_stop(bundle,gate_x):
    out=gate_x[GATE_KEYS].copy()
    out['stop_action']=np.zeros(len(gate_x),dtype='int8')
    if not gate_x.gate_status.isin([0,1,2]).all() or gate_x.event_id.duplicated().any():
        raise ValueError('Invalid gate status or duplicate decision')
    reached=gate_x.gate_status.eq(1).to_numpy()
    ids=np.flatnonzero(reached)
    sub=gate_x.iloc[ids]
    p=project(bundle['stop'],feature_matrix(sub,bundle['gate_features']))
    r=sub.risk_unit.to_numpy()
    # Price differences and probabilities use the original hard-stop counterfactual.
    cash=p[:,:2]*r[:,None]
    prob=p[:,2:4].clip(0.,1.)
    score=cash-bundle['stop_tail_penalty_r']*prob*r[:,None]-bundle['stop_margin_r']*r[:,None]
    choice=np.round(np.column_stack([np.zeros(len(r)),score]),8).argmax(1)
    out.iloc[ids,out.columns.get_loc('stop_action')]=choice
    for j,name in enumerate(ARMS[1:]):
        for label,values in [('delta_cash',cash[:,j]),('p_loss_025r',prob[:,j]),('delta_mae',p[:,4+j]*r),('delta_giveback',p[:,6+j]*r)]:
            arr=np.full(len(out),np.nan)
            arr[ids]=values
            out[name+'_'+label]=arr
    return out


def core_config():
    return dict(entry_features=list(ENTRY_FEATURES),gate_features=GATE_FEATURES.copy(),stop_margin_r=STOP_MARGIN_R,
        stop_tail_penalty_r=TAIL_PENALTY_R,primary_margin=None,active_quantile=None,calibration_offset=0.,
        state_weight=.50,arms=ARMS.copy(),cost=COST)


def entry_parts(bundle,events):
    x=feature_matrix(events,bundle['entry_features'])
    risk=events.risk_unit.to_numpy()
    if not np.isfinite(risk).all() or (risk<=0).any():
        raise ValueError('The entry-only risk budget must be finite and positive')
    joint=np.clip(project(bundle['location'],x),0.,1.)
    joint/=joint.sum(1,keepdims=True)
    shape_cash=np.zeros(len(x))
    for marker in range(4):
        code=np.tile([marker//2,marker%2],(len(x),1))
        y=project(bundle['hard_given_state'],np.column_stack([x,code]))[:,0]
        shape_cash+=joint[:,marker]*y*risk
    direct=project(bundle['hard_direct'],x)[:,0]*risk
    hard=bundle['state_weight']*shape_cash+(1.-bundle['state_weight'])*direct
    gate=project(bundle['reach_gate'],x)[:,0].clip(0.,1.)
    conditional=project(bundle['conditional_increment'],x)[:,0]*risk
    return joint,hard,direct,shape_cash,gate,conditional


def predict_entry(bundle,event_x):
    if event_x.event_id.duplicated().any():
        raise ValueError('Duplicate entry decision')
    out=event_x[KEY].copy()
    joint,hard,direct,shape,pg,conditional=entry_parts(bundle,event_x)
    out['p_survive']=joint[:,2]+joint[:,3]
    out['p_return']=joint[:,1]+joint[:,3]
    out['p_gate']=pg
    out['v_hard_direct_cash']=direct
    out['v_hard_state_cash']=shape
    out['v_hard_cash']=hard
    out['v_stop_cash_if_gate']=conditional
    out['v_stop_increment_cash']=pg*conditional
    out['v_managed_cash']=hard+pg*conditional+bundle['calibration_offset']
    value=out.v_managed_cash.round(8)
    threshold=bundle['primary_margin']
    out['enter_primary']=False if threshold is None else value>threshold
    out['enter_active']=False if bundle['active_quantile'] is None else value>=bundle['active_quantile']
    return out


def fit_bundle(data,out):
    bundle=core_config()
    e=data.entry
    x=feature_matrix(e,bundle['entry_features'])
    r=e.risk_unit.to_numpy()
    resolved=np.isfinite(data.location).all(1)
    hard=np.isfinite(data.cash[:,0])
    observed_gate=data.gate.gate_status.ne(2).to_numpy()
    state=(data.location[resolved,0]*2+data.location[resolved,1]).astype(int)
    bundle['location']=fit_head(x[resolved],np.eye(4)[state],weights(e[resolved]),1523)
    bundle['hard_direct']=fit_head(x[hard],data.cash[hard,0]/r[hard],weights(e[hard]),1963)
    q=resolved&hard
    augmented=np.column_stack([x[q],data.location[q]])
    bundle['hard_given_state']=fit_head(augmented,data.cash[q,0]/r[q],weights(e[q]),2357)
    bundle['reach_gate']=fit_head(x[observed_gate],data.gate.gate_status.to_numpy()[observed_gate]==1,weights(e[observed_gate]),2477)
    bundle['target_priors']={'p_survive':float(np.average(data.location[resolved,0],weights=weights(e[resolved]))),
        'p_return':float(np.average(data.location[resolved,1],weights=weights(e[resolved]))),
        'p_gate':float(np.average(data.gate.gate_status.to_numpy()[observed_gate]==1,weights=weights(e[observed_gate]))),
        'hard_cash_per_r':float(np.average(data.cash[hard,0]/r[hard],weights=weights(e[hard])))}
    # A trade entering the conditional-management regression receives an action trained
    # exclusively on earlier years. HARD yields a known zero difference even if cash is absent.
    increment=np.full(len(e),np.nan)
    folds=[]
    for test_years,last_fit_year in CROSS:
        previous=np.flatnonzero(data.years<=last_fit_year)
        block=np.flatnonzero(np.isin(data.years,test_years)&data.gate.gate_status.eq(1).to_numpy())
        if not len(block):
            raise ValueError('No gate in a requested cross-fit block')
        protector=dict(bundle,stop=fit_stop(data,previous))
        decisions=predict_stop(protector,data.gate.iloc[block])
        decisions['fitted_through']=last_fit_year
        decisions['year']=data.years[block]
        folds.append(decisions)
        increment[block]=stopped_value(data.cash[block],decisions.stop_action.to_numpy())/r[block]
    cross=pd.concat(folds,ignore_index=True)
    cross.to_parquet(out/'crossfit_stop_choices.parquet',index=False)
    usable=np.isfinite(increment)
    bundle['conditional_increment']=fit_head(x[usable],increment[usable],weights(e[usable]),3037)
    bundle['stop']=fit_stop(data,np.arange(len(e)))
    return bundle,dict(train_rows=len(e),state_known=int(resolved.sum()),hard_known=int(hard.sum()),
        hard_given_state_known=int(q.sum()),gate_known=int(observed_gate.sum()),gate_reached=int((data.gate.gate_status==1).sum()),
        crossfit_gate_rows=len(cross),crossfit_cash_identified=int(usable.sum()),
        crossfit_controls={str(k):int(v) for k,v in cross.stop_action.value_counts().to_dict().items()},
        crossfit_schedule=[dict(fit_through=k,predict=list(v)) for v,k in CROSS])


def weighted_quantile(values,weights_,q):
    order=np.argsort(values,kind='stable')
    weights_=np.asarray(weights_)[order]
    return float(np.asarray(values)[order][np.searchsorted(np.cumsum(weights_),q*weights_.sum(),side='left')])


def calendar_book(events,episodes,cash,select,value):
    """The first qualified decision in each original slot, including all idle slots."""
    candidates=events[KEY].copy()
    candidates['slot_value']=value
    candidates['_cash']=cash
    chosen=candidates[select].sort_values(['decision_minute','slot_value','event_id'],ascending=[True,False,True]).drop_duplicates('episode_id')
    book=pd.DataFrame({'episode_id':episodes}).merge(chosen[['episode_id','event_id','_cash']],
        on='episode_id',how='left',validate='one_to_one')
    submitted=book.event_id.notna()
    known=(~submitted)|book._cash.notna()
    total=float(book._cash.sum())
    return dict(slots=len(book),submitted=int(submitted.sum()),unknown=int((~known).sum()),known_cash=total,
        known_gain_per_slot=total/len(book),active_months=int(pd.to_datetime(book.loc[submitted,'episode_id'],unit='m',utc=True).dt.strftime('%Y-%m').nunique()))


def tune_bundle(bundle,tune,out):
    entry=tune.entry
    first=tune.years==2022
    second=tune.years==2023
    ep_year=pd.to_datetime(tune.episode_ids,unit='m',utc=True).year.to_numpy()
    stop=predict_stop(bundle,tune.gate)
    cash=tune.cash[np.arange(len(stop)),stop.stop_action.to_numpy()]
    pre=predict_entry(bundle,entry)
    observed=first&np.isfinite(cash)
    offset=float(np.average(cash[observed]-pre.v_managed_cash.to_numpy()[observed],weights=weights(entry[observed])))
    bundle['calibration_offset']=offset
    score=np.round(pre.v_managed_cash.to_numpy()+offset,8)
    months=pd.to_datetime(entry.decision_minute,unit='m',utc=True).dt.strftime('%Y-%m')
    month_w=(1./months.map(months.value_counts())).to_numpy()
    bundle['active_quantile']=round(weighted_quantile(score,month_w,.75),8)
    cands=[]
    for label in [None,*MARGINS]:
        admitted=np.zeros(len(entry),bool) if label is None else score>label
        row=calendar_book(entry.loc[second],tune.episode_ids[ep_year==2023],cash[second],admitted[second],score[second])
        cands.append(dict(policy='WAIT' if label is None else 'ADMIT',margin=label,**row))
    valid=[(i,v) for i,v in enumerate(cands) if i==0 or (v['submitted']>=30 and v['active_months']>=8)]
    winner=max(valid,key=lambda pair:(round(pair[1]['known_cash'],8),-pair[0]))[1]
    bundle['primary_margin']=winner['margin']
    pd.DataFrame(cands).to_csv(out/'threshold_calibration_2023.csv',index=False)
    active=calendar_book(entry.loc[second],tune.episode_ids[ep_year==2023],cash[second],
        score[second]>=bundle['active_quantile'],score[second])
    return dict(offset_2022=offset,offset_known=int(observed.sum()),selection_year=2023,selected=winner,
        active_quantile_2022_2023=bundle['active_quantile'],diagnostic_book_2023=active)


def evaluation_rows(bundle,data,entries,stops):
    from sklearn.metrics import roc_auc_score
    if not np.array_equal(data.entry.event_id,entries.event_id) or not np.array_equal(data.gate.event_id,stops.event_id):
        raise ValueError('Saved decisions do not align with their targets')
    result=[]
    for year in np.unique(data.years):
        sel=data.years==year
        for j,var in enumerate(['p_survive','p_return','p_gate']):
            y=data.location[:,j] if j<2 else np.where(data.gate.gate_status.eq(2),np.nan,data.gate.gate_status.eq(1).astype(float))
            keep=sel&np.isfinite(y)
            pred=entries[var].to_numpy()[keep]
            observed=y[keep]
            w=weights(data.entry[keep])
            baseline=bundle['target_priors'][var]
            result.append(dict(year=year,target=var,unit='probability',rows=int(keep.sum()),unknown=int((sel&~keep).sum()),
                actual_mean=np.average(observed,weights=w),predicted_mean=np.average(pred,weights=w),
                model_mse=np.average((observed-pred)**2,weights=w),prior_mse=np.average((observed-baseline)**2,weights=w),
                auc=roc_auc_score(observed,pred,sample_weight=w) if len(np.unique(observed))>1 else np.nan))
        a=stops.stop_action.to_numpy()
        actual=data.cash[np.arange(len(a)),a]
        for name,target,pred in [
            ('hard_direct',data.cash[:,0],entries.v_hard_direct_cash),('hard_state_mixture',data.cash[:,0],entries.v_hard_state_cash),
            ('hard_combined',data.cash[:,0],entries.v_hard_cash),('managed_cash',actual,entries.v_managed_cash),
            ('stop_increment',stopped_value(data.cash,a),entries.v_stop_increment_cash)]:
            keep=sel&np.isfinite(target)
            w=weights(data.entry[keep])
            realized=target[keep]
            estimated=pred.to_numpy()[keep]
            result.append(dict(year=year,target=name,unit='USD/oz',rows=int(keep.sum()),unknown=int((sel&~keep).sum()),
                actual_mean=np.average(realized,weights=w),predicted_mean=np.average(estimated,weights=w),
                model_mse=np.average((realized-estimated)**2,weights=w)))
        for arm,name in enumerate(ARMS[1:],1):
            keep=sel&data.gate.gate_status.eq(1).to_numpy()&np.isfinite(data.cash[:,[0,arm]]).all(1)
            if not keep.any():
                continue
            delta=data.cash[keep,arm]-data.cash[keep,0]
            observed=delta<-.25*data.entry.risk_unit.to_numpy()[keep]-1e-7
            pred=stops[name+'_p_loss_025r'].to_numpy()[keep]
            result.append(dict(year=year,target=name+'_loss_gt_025r',unit='probability',rows=int(keep.sum()),
                actual_mean=observed.mean(),predicted_mean=pred.mean(),model_mse=np.mean((pred-observed)**2)))
    return result


def load_model(path):
    path=Path(path)
    if path.is_dir():path=path/'model.joblib'
    if (path.parent/'freeze.json').is_file():
        recorded=json.loads((path.parent/'freeze.json').read_text())['model_sha']
        if digest(path)!=recorded:raise ValueError('Model does not match its freeze record')
    return joblib.load(path)


def inference_year(out,bundle,year,event_root,exec_root):
    # No observation, bar future or execution ledger is requested in this phase.
    e=pd.read_parquet(event_root/str(year)/'events.parquet',columns=list(dict.fromkeys(KEY+bundle['entry_features'])))
    g=pd.read_parquet(exec_root/str(year)/'decisions.parquet',columns=GATE_KEYS+bundle['gate_features'])
    ek=predict_entry(bundle,e)
    gk=predict_stop(bundle,g)
    folder=out/'predictions'
    folder.mkdir(exist_ok=True)
    ef=folder/f'entry_predictions_{year}.parquet'
    gf=folder/f'stop_predictions_{year}.parquet'
    ek.to_parquet(ef,index=False)
    gk.to_parquet(gf,index=False)
    return dict(year=year,entry_rows=len(ek),gate_rows=len(gk),observed_gates=int(gk.gate_status.eq(1).sum()),
        primary_admitted=int(ek.enter_primary.sum()),active_admitted=int(ek.enter_active.sum()),
        entries_sha=digest(ef),stops_sha=digest(gf))


def poison_check(bundle,sample):
    results={}
    for role,frame,fn in [('entry',sample.entry,predict_entry),('stop',sample.gate,predict_stop)]:
        ix=np.unique(np.linspace(0,len(frame)-1,min(1600,len(frame)),dtype=int))
        if role=='stop':
            n=np.flatnonzero(frame.gate_status.eq(1))
            ix=np.unique(np.r_[ix,n[::max(1,len(n)//500)]])
        original=frame.iloc[ix].copy()
        expected=fn(bundle,original).sort_values('event_id').reset_index(drop=True)
        poisoned=original.sample(frac=1,random_state=3801).assign(net=1e8,status=-999,observed_end_minute=-1,
            future_return=1.,exit_price=-1e20,strict=False,favorable=True)
        actual=fn(bundle,poisoned).sort_values('event_id').reset_index(drop=True)
        pd.testing.assert_frame_equal(expected,actual,check_exact=True)
        results[role]=len(original)
    return results


def train(event_root=EVENT_ROOT,exec_root=EXEC_ROOT,out=DEST):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'fit_receipt.json').exists():
        receipt=json.loads((out/'fit_receipt.json').read_text())
        load_model(out)
        return receipt
    source_path=Path(__file__)
    started=now()
    if not (out/'freeze.json').exists():
        train_data=read_years(FIT,event_root,exec_root)
        training_inputs=train_data.inputs
        print('TRAIN',len(train_data.entry),'rows',now(),flush=True)
        bundle,support=fit_bundle(train_data,out)
        del train_data
        tune_data=read_years(TUNE,event_root,exec_root)
        calibrate=tune_bundle(bundle,tune_data,out)
        poison=poison_check(bundle,tune_data)
        model_file=out/'model.joblib'
        temp=out/'model.part'
        joblib.dump(bundle,temp,compress=2)
        temp.replace(model_file)
        freeze=dict(status='MODEL_AND_THRESHOLDS_FROZEN_BEFORE_2024_2025_CHECK',frozen_at=now(),
            fit_years=FIT,tune_years=TUNE,check_years=CHECK,model_sha=digest(model_file),source_sha=digest(source_path),
            entry_features=bundle['entry_features'],gate_features=bundle['gate_features'],input_receipts=training_inputs+tune_data.inputs,
            support=support,calibration=calibrate,poison_and_reordered_replay=poison,
            targets='zone survives to decision+9 without confirmed break/expiry; a subsequent full-minute close reaches midpoint strictly before episode break/expiry, within 9 minutes. Unknown observation is censored. Stop heads predict same-entry cash differences and P(delta_net<-0.25R), MAE and giveback; terminal grades are diagnostics.',
            integration='HARD = 50% direct value + 50% joint survival/return posterior times conditional hard value. Management = P(first gate) times conditional realized uplift trained with three earlier-year stop fits. 2022 adds a session-/episode-weighted cash offset. 2023 compares WAIT and four positive-value margins on the one-account schedule. Top-quartile diagnostic is set from 2022–23 X with equal month weight.',
            crossfit_sha=digest(out/'crossfit_stop_choices.parquet'),criterion='2023 known net on whole schedule; unresolved orders counted explicitly. Positive contender needs 30 orders across eight months. Ties select WAIT then lower margin.')
        dump_json(out/'freeze.json',freeze)
        del tune_data
    else:
        freeze=json.loads((out/'freeze.json').read_text())
        if freeze['source_sha']!=digest(source_path):
            raise ValueError('Frozen learner source differs; use a new version')
    bundle=load_model(out)
    print('FROZEN',freeze['frozen_at'],freeze['model_sha'],flush=True)
    predictions=[inference_year(out,bundle,y,event_root,exec_root) for y in TUNE+CHECK]
    dump_json(out/'prediction_receipt.json',dict(before_chronology_outcomes_at=now(),model_sha=freeze['model_sha'],years=predictions))
    rows=[]
    for y in TUNE+CHECK:
        data=read_year(y,event_root,exec_root)
        e=pd.read_parquet(out/'predictions'/f'entry_predictions_{y}.parquet')
        g=pd.read_parquet(out/'predictions'/f'stop_predictions_{y}.parquet').set_index('event_id').loc[data.entry.event_id].reset_index()
        rows.extend(evaluation_rows(bundle,data,e,g))
    pd.DataFrame(rows).to_csv(out/'annual_head_diagnostics.csv',index=False)
    receipt=dict(status='COMPLETE',started_at=started,complete_at=now(),model_sha=freeze['model_sha'],freeze_sha=digest(out/'freeze.json'),
        prediction_sha=digest(out/'prediction_receipt.json'),metrics_sha=digest(out/'annual_head_diagnostics.csv'),
        rows=predictions,outer_test_accessed=False,primary_margin=bundle['primary_margin'],active_threshold=bundle['active_quantile'])
    dump_json(out/'fit_receipt.json',receipt)
    return receipt


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--event-root',type=Path,default=EVENT_ROOT)
    ap.add_argument('--execution-root',type=Path,default=EXEC_ROOT)
    ap.add_argument('--output',type=Path,default=DEST)
    args=ap.parse_args()
    with threadpool_limits(limits=3):
        receipt=train(args.event_root,args.execution_root,args.output)
    print(receipt['status'],receipt['model_sha'],flush=True)
