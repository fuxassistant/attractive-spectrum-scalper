"""Replay one historical baseline decision with its causal input and separately revealed labels."""
import json
import numpy as np
import pandas as pd
import torch
from network import BASE, MarketLSTM
from train import DATA, Data, EPOCHS, HERE, OUT, predict


def clean(row):
    return [None if not np.isfinite(v) else float(v) for v in row]


def main():
    torch.set_num_threads(1)
    data=Data()
    day=data.meta[data.meta.date.astype(str).eq("2026-03-03")]
    at=pd.Timestamp("2026-03-03T18:30:00Z").value
    ix=(day.signal_ns-at).abs().idxmin()
    record=data.meta.iloc[ix]
    fold=next(f for f in data.folds if f["test_start_idx"]<=ix<f["test_stop"])
    folder=HERE/"runs"/"base"/fold["tag"]
    info=json.loads((folder/"receipt.json").read_text())
    ck=torch.load(folder/"weights.pt",map_location="cpu",weights_only=True)
    net=MarketLSTM(ck["seq_size"],ck["static_size"],BASE)
    net.load_state_dict(ck["state"])
    s,x=data.normalized(fold,start=ix,end=ix+1)
    guess=predict(net,s,x,data.p[ix:ix+1],0,1,data.scale[ix:ix+1])[0]
    with np.load(folder/"outputs.npz") as bundle:
        original=bundle["probs"][EPOCHS.index(info["epoch"]),ix-fold["test_start_idx"]]
    np.testing.assert_allclose(guess,original,atol=1e-5,rtol=2e-6)
    schema=json.loads((DATA/"schema.json").read_text(encoding="utf-8"))
    evidence=dict(origin_id=int(data.ids[ix]),signal_utc=pd.Timestamp(record.signal_ns,tz="UTC").isoformat(),
        baseline_mechanic=[str(record.family),float(record.scale),int(record.side)],fold=fold["tag"],
        last_training_signal_utc=pd.Timestamp(info["train_max_ns"],tz="UTC").isoformat(),validation_week=info["selection_source"],epoch=info["epoch"],
        available_at_decision=dict(previous_break_probability=float(data.external[ix]),
            static=dict(zip(schema["static_names"],clean(data.static[ix]))),
            chronological_minute_channel_names=schema["seq_names"],minutes=[clean(row) for row in data.seq[ix]]),
        outputs=dict(zip(OUT,clean(guess))),selected_confidence_gap=info["gap"],
        action=int(0 if abs(guess[5]-.5)<info["gap"] else (1 if guess[5]>=.5 else -1)),
        archived_output_max_delta=float(np.max(np.abs(guess-original))),
        revealed_later=dict(first_side_at_15min_follow=clean([data.exp_labels[ix,5]])[0],
                            break_before_deadline=clean([data.exp_labels[ix,0]])[0],
                            follow_net_usd_oz=clean([data.exp_labels[ix,-2]])[0],
                            invert_net_usd_oz=clean([data.exp_labels[ix,-1]])[0]))
    (HERE/"one_decision.json").write_text(json.dumps(evidence,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print(evidence["origin_id"],evidence["signal_utc"],evidence["outputs"],evidence["revealed_later"])


if __name__=="__main__": main()
