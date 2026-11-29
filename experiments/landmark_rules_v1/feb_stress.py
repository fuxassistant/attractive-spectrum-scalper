"""Backward stress on GCJ6 with the frozen August GCZ6 encoder/models/rule choices."""
from pathlib import Path
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from . import context,engine,evaluate
from .february import DEST,DATES


def infer(anchors,ckpt):
    eligible=anchors.eligible.to_numpy(bool)
    names=ckpt['names']
    probs={}
    values={'fixed':np.tile(ckpt['mean'],(len(anchors),1)),
            'pair':np.stack([ckpt['pair_prior'].get(p,ckpt['mean']) for p in anchors.pair])}
    for name,m in ckpt['models'].items():
        x=anchors[m['features']].to_numpy(float)
        x=np.where(np.isfinite(x),x,m['impute']).astype('float32')
        values[name]=m['economics'].predict(x)
        probs[name]=m['shape'].predict(x)
    gate=eligible&(probs['sequence']>=ckpt['gate_floor'])
    picks={'WAIT':np.full(len(anchors),'WAIT',dtype=object)}
    for name,v in values.items():
        best=v.argmax(axis=1)
        for suffix,cond in [('all',eligible),('positive',eligible&(v.max(axis=1)>0)),('common_activity',gate)]:
            picks[name+'_'+suffix]=np.where(cond,np.asarray(names)[best],'WAIT')
    picks['admitted']=picks[ckpt['admitted']]
    return picks,probs


def run():
    path=evaluate.OUT/"rule_models.joblib"
    ckpt=joblib.load(path)
    records=[engine.run_day(context.load_day((DEST/d).resolve()),d,context.FEATURES) for d in DATES]
    anc,out,legs=[pd.concat(v,ignore_index=True) for v in zip(*records)]
    picks,probs=infer(anc,ckpt)
    # Equivalence check against the August implementation, independently of external results.
    original=pd.read_parquet(evaluate.OUT/"anchors.parquet").sort_values("anchor_ns")
    ref=pd.read_parquet(evaluate.OUT/"policy_book.parquet")
    for k,v in infer(original,ckpt)[0].items():
        assert np.array_equal(v,ref[ref.policy==k].sort_values("anchor_ns").rule)
    menu=out.pivot(index="anchor_ns",columns="rule",values="net").reindex(anc.anchor_ns)
    all_known=menu.notna().all(axis=1).to_numpy()
    a=anc.activity.to_numpy()
    known=anc.eligible.to_numpy(bool)&np.isfinite(a)
    high=known&(probs['sequence']>=ckpt['gate_floor'])
    rows=[]
    logs=[]
    for name,rules in picks.items():
        b=anc[['date','anchor_ns','eligible','pair']].assign(rule=rules).merge(out,on=['date','anchor_ns','rule'],validate='1:1')
        logs.append(b.assign(policy=name))
        fills=b[['anchor_ns','rule']].merge(legs,on=['anchor_ns','rule'])
        for d in ['all',*DATES]:
            ix=np.full(len(b),True) if d=='all' else b.date.eq(d).to_numpy()
            s=b[ix]; complete=s[all_known[ix]]; fr=fills if d=='all' else fills[fills.date.eq(d)]
            rows.append(dict(policy=name,sample=d,slots=len(s),eligible=s.eligible.sum(),selected=s.rule.ne('WAIT').sum(),
                used=(s.n>0).sum(),unresolved=s.unknown.sum(),known_net=s.net.sum(),common_menu_slots=len(complete),
                common_net=complete.net.sum(),longs=fr.side.eq(1).sum(),shorts=fr.side.eq(-1).sum()))
    metrics=pd.DataFrame(rows)
    output=DEST.parent/'february_stress'
    output.mkdir(exist_ok=True)
    metrics.to_csv(output/'policy_metrics.csv',index=False)
    pd.concat(logs,ignore_index=True).to_parquet(output/'policy_book.parquet',index=False)
    out.to_parquet(output/'outcomes.parquet',index=False)
    legs.to_parquet(output/'trades.parquet',index=False)
    anc.to_parquet(output/'anchors.parquet',index=False)
    q=menu.to_numpy()[all_known&anc.eligible.to_numpy(bool)]
    note=dict(contract='GCJ6',trained_contract='GCZ6',historical_backward_stress=True,dates=DATES,
        eligible=int(anc.eligible.sum()),fully_known_eligible=len(q),oracle_positive=int((q.max(axis=1)>0).sum()),
        oracle_net=q.max(axis=1).sum(),activity_known=int(known.sum()),activity_rate=a[known].mean(),
        high=int(high.sum()),high_rate=a[high].mean(),auc={k:roc_auc_score(a[known],v[known]) for k,v in probs.items()},
        model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),calibrated_winner=ckpt['admitted'])
    (output/'receipt.json').write_text(json.dumps(note,indent=2))
    print(note)
    print(metrics[metrics['sample'].eq('all')].to_string(index=False))

if __name__=="__main__":
    run()
