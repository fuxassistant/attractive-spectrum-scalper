"""Two preregistered combination rules across the main LSTM and Mamba architectures."""
import numpy as np
import pandas as pd
from ledger import HERE, RUN, NS


FIELDS=["p_follow","p_reach","p_break","ev_follow","ev_invert"]


def main():
    ledger=pd.read_parquet(HERE/"ledger.parquet")
    scores=[]
    for name,key in [("lstm","base"),("mamba","mamba_core")]:
        pred=pd.read_parquet(RUN/name/"predictions.parquet")
        pred=pred.loc[pred.variant.eq(key),["origin_id",*FIELDS]].copy()
        if len(pred)!=len(ledger):raise ValueError(f"Incomplete base model {name}: {len(pred)}")
        scores.append(pred.rename(columns={k:f"{name}_{k}" for k in FIELDS}))
    g=ledger.merge(scores[0],on="origin_id",validate="1:1").merge(scores[1],on="origin_id",validate="1:1")
    pieces=[]; decisions=[]; loss_history=[]
    for week,items in g.groupby("week",sort=True):
        previous=loss_history[-4:]
        if previous:
            fresh=items.signal_ns.min()-31*60*NS
            assert max(d["maturity"] for d in previous)<fresh
            losses={k:np.mean([h[k] for h in previous]) for k in ["lstm","mamba"]}
            if losses["lstm"]==losses["mamba"]:chosen="equal"
            else:chosen=min(losses,key=losses.get)
        else:chosen="equal"
        def blend(h,which):
            out=pd.DataFrame(dict(origin_id=h.origin_id,fold=week))
            for head in FIELDS:
                if which=="equal":
                    if head=="p_follow":
                        both=h.lstm_p_reach+h.mamba_p_reach
                        prob=(h.lstm_p_reach*h.lstm_p_follow+h.mamba_p_reach*h.mamba_p_follow)/both
                        out[head]=prob.where(both>1e-12,(h.lstm_p_follow+h.mamba_p_follow)/2)
                    else:out[head]=(h["lstm_"+head]+h["mamba_"+head])/2
                else:out[head]=h[which+"_"+head]
            return out
        for name,which in [("equal_joint","equal"),("trailing4",chosen)]:
            frame=blend(items,which)
            frame["variant"]=name
            pieces.append(frame)
        common=items[items.common].copy()
        no_agreement=(common.lstm_p_follow>=.5)!=(common.mamba_p_follow>=.5)
        for tag,subset in [("agree",common[~no_agreement]),("disagree",common[no_agreement])]:
            a=np.where(subset.lstm_p_follow>=.5,subset.follow,subset.opp)
            b=np.where(subset.mamba_p_follow>=.5,subset.follow,subset.opp)
            decisions.append(dict(fold=week,condition=tag,picked=chosen,slots=len(subset),known=np.isfinite(a).sum(),
                                  lstm=np.nansum(a),mamba=np.nansum(b),prior_weeks=len(previous),
                                  trailing_lstm_ll=losses["lstm"] if previous else np.nan,
                                  trailing_mamba_ll=losses["mamba"] if previous else np.nan))
        y=items[items.y_follow.notna()]
        if len(y):
            hist={"maturity":int(y.maturity_15_ns.max())}
            for name in ["lstm","mamba"]:
                p=np.clip(y[name+"_p_follow"].to_numpy(),1e-6,1-1e-6)
                hist[name]=np.mean(-y.y_follow*np.log(p)-(1-y.y_follow)*np.log1p(-p))
            loss_history.append(hist)
    pd.concat(pieces,ignore_index=True).to_parquet(HERE/"ensemble_predictions.parquet",index=False)
    pd.DataFrame(decisions).to_csv(HERE/"ensemble_disagreements.csv",index=False)
    print("Causal ensemble predicted",len(g),"origins for two rules.")


if __name__=="__main__":main()
