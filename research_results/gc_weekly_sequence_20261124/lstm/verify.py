"""Physical replay of every saved weekly checkpoint and order/teacher counterfactuals."""
import argparse
import json
import numpy as np
import pandas as pd
import torch

from network import MarketLSTM, RECIPES
from train import DATA, Data, EPOCHS, HERE, binary_loss, predict


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--configs",nargs="+",default=list(RECIPES))
    ap.add_argument("--limit",type=int,default=999)
    args=ap.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    data=Data()
    schema=json.loads((DATA/"schema.json").read_text(encoding="utf-8"))
    results=[]; ablation=[]
    for fold in data.folds[:args.limit]:
        a,b=fold["test_start_idx"],fold["test_stop"]
        s,x=data.normalized(fold,start=a,end=b)
        p=data.p[a:b]
        scale=data.scale[a:b]
        y=data.exp_labels[a:b,5]
        for name in args.configs:
            path=HERE/"runs"/name/fold["tag"]
            if not (path/"receipt.json").exists():
                continue
            info=json.loads((path/"receipt.json").read_text())
            assert info["train_max_ns"]+1800_000_000_000 < info["first_test_ns"]
            saved=torch.load(path/"weights.pt",map_location="cpu",weights_only=True)
            net=MarketLSTM(saved["seq_size"],saved["static_size"],RECIPES[name])
            net.load_state_dict(saved["state"])
            first=data.history_start(fold,RECIPES[name])
            ss,xx=data.normalized(fold,start=a,end=b,history_first=first) if first else (s,x)
            if RECIPES[name].teacher_source!="trees":
                data.set_teacher(RECIPES[name]); candidate_p=data.p[a:b]; data.set_external(data.external)
            else:
                candidate_p=p
            actual=predict(net,ss,xx,candidate_p,0,b-a,scale)
            with np.load(path/"outputs.npz") as out:
                original=out["probs"][EPOCHS.index(saved["epoch"])]
                assert np.array_equal(data.ids[a:b],out["origin_id"])
            max_delta=float(np.max(np.abs(actual-original)))
            np.testing.assert_allclose(actual,original,atol=1e-5,rtol=2e-6)
            records=dict(fold=fold["tag"],variant=name,forecasts=len(actual),epoch=saved["epoch"],max_delta=max_delta)
            results.append(records)
            if name in ("base","no_break_feature","orderless","side_cash","side_cash_without_break"):
                # Keep both the sequence support and complete multivariate minute
                # vectors, reverse only the covered portion in each physical path.
                sw=s.clone()
                for i in range(len(sw)):
                    valid=torch.nonzero(s[i,:,-1]).ravel()
                    sw[i,valid]=s[i,valid.flip([0])]
                r=predict(net,sw,x,p,0,b-a,scale)
                zeros=predict(net,s,x,torch.zeros_like(p),0,b-a,scale)
                if name in ("no_break_feature","side_cash_without_break"):
                    np.testing.assert_array_equal(zeros,actual)
                if name=="orderless":
                    np.testing.assert_allclose(r,actual,rtol=1e-4,atol=2e-5)
                def diag(tag,v):
                    return dict(fold=fold["tag"],variant=name,change=tag,n=b-a,
                        mean_delta=float(np.abs(v[:,5]-actual[:,5]).mean()),
                        switched=int(np.sum((v[:,5]>=.5)!=(actual[:,5]>=.5))),
                        original_ll=binary_loss(y,actual[:,5]),new_ll=binary_loss(y,v[:,5]))
                ablation.extend([diag("reverse_supported_minutes",r),diag("hide_external_risk",zeros)])
                if name in ("base","side_cash"):
                    # Three different interventions. Keep finite-value indicators with
                    # the channels they describe; missingness is encoded at the input.
                    cols=[
                        schema["seq_names"].index("log_contracts_per_dollar"),
                        schema["seq_names"].index("log_effort_per_range")
                    ]
                    n_raw=(s.shape[-1]-1)//2
                    cols=cols+[c+n_raw for c in cols]
                    effort=s.clone()
                    effort[:,:,cols]=sw[:,:,cols]
                    f=predict(net,effort,x,p,0,b-a,scale)
                    ablation.append(diag("reverse_effort_only",f))
                    order=s.clone()
                    ok=order[:,-5:,-1:]>0
                    recent=order[:,-5:,:-1]
                    order[:,-5:,:-1]=torch.where(ok,torch.zeros_like(recent),recent)
                    v=predict(net,order,x,p,0,b-a,scale)
                    ablation.append(diag("erase_last5_observations_keep_physical_mask",v))
                    stat=x.clone()
                    keys=schema["static_names"]
                    idx=[i for i,c in enumerate(keys) if "vwap" in c]
                    stat[:,idx+[i+len(keys) for i in idx]]=0
                    v=predict(net,s,stat,p,0,b-a,scale)
                    ablation.append(diag("hide_static_VWAP",v))
    if not results:
        raise RuntimeError("No available weekly checkpoints")
    pd.DataFrame(results).to_csv(HERE/"reproduction.csv",index=False)
    pd.DataFrame(ablation).to_csv(HERE/"input_ablation.csv",index=False)
    note=dict(fits=len(results),predictions=sum(x["forecasts"] for x in results),max_delta=max(x["max_delta"] for x in results))
    (HERE/"verification.json").write_text(json.dumps(note,indent=2),encoding="utf-8")
    print(note)


if __name__=="__main__": main()
