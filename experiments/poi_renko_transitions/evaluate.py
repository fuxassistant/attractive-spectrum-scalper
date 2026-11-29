"""Chronological forecast ablations, activity gate and paired executable replay."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from .study import BASE, CLOCK, FLOW, LEVEL, OUT, PRIOR


CLASSES = ["consolidate", "continue", "correct", "unresolved"]
SPECS = {"geometry": BASE, "renko": BASE+CLOCK,
         "shifted": BASE+CLOCK+["shift_"+k for k in LEVEL],
         "local": BASE+CLOCK+LEVEL, "history": BASE+CLOCK+LEVEL+PRIOR,
         "full": BASE+CLOCK+LEVEL+PRIOR+FLOW}


def classifier():
    return HistGradientBoostingClassifier(max_iter=16, learning_rate=.12, max_leaf_nodes=7,
                                          min_samples_leaf=55, early_stopping=False, random_state=17)


def bootstrap_daily(values, dates):
    daily = pd.DataFrame({"v":values, "d":dates}).groupby("d").v.agg(["sum","count"])
    resampled = np.random.default_rng(20261126).integers(len(daily), size=(2000,len(daily)))
    means = daily["sum"].to_numpy()[resampled].sum(1)/daily["count"].to_numpy()[resampled].sum(1)
    return np.quantile(means,[.025,.975]).tolist()


def score_rows(test, probs, name, group):
    known = test.outcome != "censored"
    t, p = test[known], probs[known]
    truth = t.outcome.to_numpy()
    hit = np.isin(truth, ["continue","correct"])
    cond = p[:,1]/(p[:,1]+p[:,2])
    onehot = truth[:,None]==np.array(CLASSES)[None,:]
    return dict(model=name, group=group, n=len(t), n_side=hit.sum(),
                logloss=log_loss(truth,p,labels=CLASSES), brier=((p-onehot)**2).sum(1).mean(),
                auc_activity=roc_auc_score(hit,p[:,1]+p[:,2]),
                auc_side=roc_auc_score(truth[hit]=="continue",cond[hit]),
                auc_consolidation=roc_auc_score(truth=="consolidate",p[:,0]))


def directional_interval(test, pt):
    hit = test.outcome.isin(["continue","correct"]).to_numpy()
    truth = (test.outcome.to_numpy()[hit]=="continue")
    side = (pt[:,1]/(pt[:,1]+pt[:,2]))[hit]
    days, which = np.unique(test.date.to_numpy()[hit],return_inverse=True)
    rng = np.random.default_rng(901)
    samples = []
    for _ in range(1000):
        weights = rng.multinomial(len(days),np.ones(len(days))/len(days))[which]
        samples.append(roc_auc_score(truth,side,sample_weight=weights))
    return np.quantile(samples,[.025,.975]).tolist()


def summarize_policy(t, act, name):
    known = t.outcome.to_numpy() != "censored"
    active = act!=0
    pnl = np.where(act==1,t.follow,np.where(act==-1,t.fade,0.))
    evaluable = ~active | known
    obs = evaluable & active
    gains = np.where(obs,pnl,0)
    eq = np.r_[0,np.cumsum(gains)]
    low, high = bootstrap_daily(pnl[evaluable],t.date.to_numpy()[evaluable])
    return dict(policy=name, signals=active.sum(), resolved=obs.sum(), unknown=(active & ~known).sum(),
                follow_signals=(act==1).sum(),fade_signals=(act==-1).sum(),
                known_net=gains.sum(), mean_trade=pnl[obs].mean() if obs.any() else np.nan,
                known_drawdown=(np.maximum.accumulate(eq)-eq).max(), per_evaluable=pnl[evaluable].mean(),
                ci_lo=low,ci_hi=high)


def action(p, strength, cutoff, minimum_activity=0):
    sign = np.where(p[:,1]>=p[:,2],1,-1)
    return np.where((strength>=cutoff) & (p[:,1]+p[:,2]>=minimum_activity),sign,0)


def strength(p):
    return np.abs(p[:,1]-p[:,2])


def state_groups(t):
    place = np.select([(t.near_old==1)&(t.near_new==1), t.near_old==1, t.near_new==1],
                      ["old+new","old","new"], default="none")
    mode = np.select([t.idle_s_1>=90,(t.prints_1>=3)&(t.alignment_1>=.6),
                      t.switches_1>=2], ["stalled","permeable","alternating"], default="other")
    return place, mode


def draw_map(m, output):
    fig, axes = plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
    places, modes = ["none","new","old","old+new"], ["permeable","alternating","stalled","other"]
    for ax, field, title, limits in zip(axes, ["hit_rate","side_rate"],
            ["Достигнута одна из границ", "Продолжение среди достигнутых границ"], [(0,1),(0,1)]):
        rates = m.pivot(index="mode",columns="place",values=field).reindex(index=modes,columns=places)
        counts = m.pivot(index="mode",columns="place",values="n" if field=="hit_rate" else "hits").reindex_like(rates)
        ax.imshow(rates, vmin=limits[0], vmax=limits[1], cmap="YlGnBu", aspect="auto")
        for (y,x), value in np.ndenumerate(rates.to_numpy()):
            if np.isfinite(value):
                ax.text(x,y,f"{value:.0%}\nn={counts.iloc[y,x]:.0f}",ha="center",va="center",
                        color="white" if value>.62 else "black",fontsize=9)
        ax.set_xticks(range(4),["вдали","новая","старая","обе"])
        ax.set_yticks(range(4),["проход","чередование","застой","прочее"])
        ax.set_title(title,fontsize=11)
    fig.savefig(output,dpi=155)
    plt.close(fig)


def main(out: Path = OUT):
    events = pd.read_parquet(out/"events.parquet").sort_values("decision_ns").reset_index(drop=True)
    train = events[(events.date<"2026-04-01") & (events.outcome!="censored")]
    cal = events[events.date.between("2026-04-01","2026-05-31")].copy()
    test = events[events.date>="2026-06-01"].copy()
    assert train.decision_ns.max() < cal.decision_ns.min() <= cal.decision_ns.max() < test.decision_ns.min()
    assert not events.decision_ns.duplicated().any()
    for k in ("near","target"):
        assert (events[k+"_published_ns"]<=events.decision_ns).all()
    ok = events.outcome!="censored"
    assert (events.entry_ns[ok]>events.decision_ns[ok]).all()
    assert (events.exit_ns[ok]-events.entry_ns[ok]).between(1,540*10**9).all()
    assert (events.exit_ns[ok].to_numpy()[:-1]<events.decision_ns[ok].to_numpy()[1:]).all()
    assert ((events.follow+events.fade)[ok]<=1e-8).all()
    preds, scores = {}, []
    named = test.named_target.to_numpy()==1
    specs = SPECS.copy()
    if (events.clock=="contact").all():
        from .contact import CONTACT
        specs["full"] = list(dict.fromkeys(specs["full"]+CONTACT))
    for name, columns in specs.items():
        model = classifier().fit(train[columns], train.outcome)
        assert list(model.classes_) == CLASSES
        pc = model.predict_proba(cal[columns])
        pt = model.predict_proba(test[columns])
        preds[name] = pt
        for mask,g in [(np.ones(len(test),bool),"all"),(named,"named"),(~named,"fallback")]:
            if mask.any():
                scores.append(score_rows(test[mask],pt[mask],name,g))
        if name=="full":
            for j,cl in enumerate(CLASSES):
                test["p_"+cl] = pt[:,j]
            joblib.dump(dict(columns=columns,model=model),out/"model.joblib")
            cal_p, test_p = pc, pt
    pd.DataFrame(scores).to_csv(out/"forecasts.csv",index=False)
    known = test.outcome.to_numpy()!="censored"
    actual = np.array([CLASSES.index(v) for v in test.outcome[known]])
    diffs = []
    for n,b in [("renko","geometry"),("local","renko"),("local","shifted"),("history","local"),("full","geometry")]:
        delta = np.log(preds[b][known][np.arange(len(actual)),actual])-np.log(preds[n][known][np.arange(len(actual)),actual])
        lo,hi = bootstrap_daily(delta,test.date[known].to_numpy())
        diffs.append(dict(model=n,baseline=b,delta_logloss=delta.mean(),ci_lo=lo,ci_hi=hi))
    pd.DataFrame(diffs).to_csv(out/"paired.csv",index=False)
    strict_cut, best = np.inf, 0.
    validation = []
    for cut in (.025,.05,.10,.15,.20,.30):
        a = action(cal_p,strength(cal_p),cut,.55)
        result = summarize_policy(cal,a,str(cut))
        validation.append(result)
        if result["resolved"]>=40 and result["ci_lo"]>0 and result["per_evaluable"]>best:
            strict_cut, best = cut,result["per_evaluable"]
    pd.DataFrame(validation).to_csv(out/"calibration.csv",index=False)
    forced_cut = np.quantile(strength(cal_p),.8)
    confident = action(test_p,strength(test_p),forced_cut)
    strict = action(test_p,strength(test_p),strict_cut,.55)
    n = len(test)
    policies = {"WAIT":np.zeros(n,int), "always_follow":np.ones(n,int),
                "always_fade":-np.ones(n,int), "strict":strict, "favorable":confident,
                "matched_follow":(confident!=0).astype(int),
                "matched_fade":-(confident!=0).astype(int)}
    evaluated = [summarize_policy(test,a,name) for name,a in policies.items()]
    pd.DataFrame(evaluated).to_csv(out/"policies.csv",index=False)
    test["strict_action"],test["favorable_action"] = strict,confident
    test["place"],test["mode"] = state_groups(test)
    test.to_parquet(out/"test_predictions.parquet",index=False)
    rows = []
    for (place,mode),g in test[known].groupby(["place","mode"]):
        hit = g.outcome.isin(["continue","correct"])
        rows.append(dict(place=place,mode=mode,n=len(g),hits=hit.sum(),hit_rate=hit.mean(),
                         side_rate=(g[hit].outcome=="continue").mean(),quiet_rate=(g.outcome=="consolidate").mean()))
    m = pd.DataFrame(rows)
    m.to_csv(out/"state_map.csv",index=False)
    draw_map(m,out/"state_map.png")
    activity_cuts = np.quantile(cal_p[:,1]+cal_p[:,2],[.25,.5,.75])
    activity = test_p[:,1]+test_p[:,2]
    bands = []
    for j in range(4):
        ids = (np.searchsorted(activity_cuts,activity)==j) & known
        part = test[ids]
        bands.append(dict(band=j+1,n=len(part),mean_pred=activity[ids].mean(),
                          observed_hit=part.outcome.isin(["continue","correct"]).mean(),
                          observed_quiet=(part.outcome=="consolidate").mean()))
    pd.DataFrame(bands).to_csv(out/"activity_bands.csv",index=False)
    info = {"split":[[t.date.min(),t.date.max(),int(t.date.nunique()),len(t)] for t in (train,cal,test)],
            "strict_cut":float(strict_cut) if np.isfinite(strict_cut) else "WAIT","favorable_cut":forced_cut,
            "test_counts":test.outcome.value_counts().to_dict(),"cost_per_roundtrip_extra":0,
            "full_side_auc_ci":directional_interval(test,test_p),"activity_cuts":activity_cuts.tolist()}
    (out/"summary.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info))


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clock", choices=["grid","contact"],default="grid")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        main(OUT/"contact" if args.clock=="contact" else OUT)
