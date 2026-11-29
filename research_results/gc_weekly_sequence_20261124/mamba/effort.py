"""Does the next-minute SSL contracts-per-dollar forecast identify stagnant entries?"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
import train as t


@torch.no_grad()
def forecast(d):
    cfg=t.REPRESENTATIONS["ssl"]
    m,_=t.initialized(d,cfg)
    rows=[]
    for i,fold in enumerate(d.folds):
        m.load_state_dict(torch.load(t.HERE/"runs/ssl"/f"gen_{i:02d}.pt",map_location=t.DEVICE,weights_only=True))
        m.eval()
        lo,hi=fold["test_start_idx"],fold["test_stop"]
        for k in range(lo,hi,256):
            ids=np.arange(k,min(hi,k+256))
            seq=d.seq[ids]
            _,trace=m.encode(seq,m.input,trace=True)
            predicted=m.next_minute(trace[:,-1])[:,3].cpu().numpy()
            last=seq[:,-1,4].cpu().numpy()
            ok=(seq[:,-1,-2].cpu().numpy()>.5)&(seq[:,-1,12].cpu().numpy()>.5)
            part=d.meta.iloc[ids][["origin_id","date","session_bucket","scale","family"]].copy()
            part["fold"]=fold["test_start"]
            part["fold_id"]=i
            part["expected_effort"]=predicted
            part["last_effort"]=last
            part["supported"]=ok
            rows.append(part)
    return pd.concat(rows,ignore_index=True)


def main():
    t.DEVICE="cpu"
    torch.set_num_threads(2)
    d=t.Archive()
    all_scores=forecast(d)
    source=all_scores[all_scores.supported].copy()
    source["usable"]=False
    source["top_expected"]=False
    source["top_last"]=False
    thresholds=[]
    for i,fold in enumerate(d.folds):
        if i<4:continue
        start=fold["test_start"]
        prev=(pd.Timestamp(start)-pd.Timedelta(weeks=4)).strftime("%Y-%m-%d")
        g=source[source.fold_id.eq(i)]
        hist=source[source.date.ge(prev)&source.date.lt(start)]
        for (scale,family,session),part in g.groupby(["scale","family","session_bucket"]):
            v=hist[(hist.scale==scale)&(hist.family==family)&(hist.session_bucket==session)]
            level="mechanic_session"
            if len(v)<25:v=hist[(hist.scale==scale)&(hist.family==family)];level="mechanic"
            if len(v)<25:v=hist;level="pooled"
            if len(v)<25:continue
            a,b=v[["expected_effort","last_effort"]].quantile(.75)
            source.loc[part.index,"usable"]=True
            source.loc[part.index,"top_expected"]=part.expected_effort>=a
            source.loc[part.index,"top_last"]=part.last_effort>=b
            thresholds.append(dict(week=start,scale=scale,family=family,session=session,support=len(v),
                                   last_date=v.date.max(),level=level,expected_q75=a,last_q75=b))
    source.to_parquet(t.HERE/"effort_scores.parquet",index=False)
    pd.DataFrame(thresholds).to_csv(t.HERE/"effort_thresholds.csv",index=False)
    ledger=pd.read_parquet(t.HERE.parent/"evaluation/ledger.parquet")
    g=ledger[ledger.common].merge(source[source.usable][["origin_id","expected_effort","last_effort","top_expected","top_last"]],
                                  on="origin_id",validate="one_to_one").sort_values("signal_ns")
    sys.path.insert(0,str(t.HERE.parent/"evaluation"))
    from evaluate import summarize
    econ=[];stats=[]
    summarize(g,np.ones(len(g),int),"effort","common","all",econ)
    for key in ["top_expected","top_last"]:
        summarize(g,(~g[key]).to_numpy(int),"effort","common",key+"_veto",econ)
        for flag,part in g.groupby(key):
            stats.append(dict(feature=key,high=flag,n=len(part),reached_15=part.y_reach.mean(),early_flip=part.y_break.mean(),
                              cash_known=part.follow.count(),mean_follow=part.follow.mean(),median_spread=part.x_spread.median()))
    pd.DataFrame(stats).to_csv(t.HERE/"effort_associations.csv",index=False)
    out=pd.DataFrame(econ);out.to_csv(t.HERE/"effort_economics.csv",index=False)
    print(pd.DataFrame(stats).to_string(index=False));print(out[out.week.eq("overall")][
        ["rule","traded","known_traded","net","delta_random","delta_random_lo","delta_random_hi","max_dd_known"]].to_string(index=False))


if __name__=="__main__":main()
