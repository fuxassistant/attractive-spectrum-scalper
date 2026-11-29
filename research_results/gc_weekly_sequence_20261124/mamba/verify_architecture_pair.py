"""Verify isolated substitution of the recurrent mixer before any training."""
import json
from pathlib import Path
import torch
from mixer import MarketSSD,substitute_lstm

HERE=Path(__file__).resolve().parent
out=[]
for seed in [2183,7321]:
    torch.manual_seed(seed)
    primary=MarketSSD(18,130)
    torch.manual_seed(seed)
    alt=MarketSSD(18,130)
    cpu=torch.get_rng_state().clone()
    cuda=torch.cuda.get_rng_state().clone() if torch.cuda.is_available() else None
    substitute_lstm(alt,24,seed)
    assert torch.equal(cpu,torch.get_rng_state())
    assert cuda is None or torch.equal(cuda,torch.cuda.get_rng_state())
    shared={n:p for n,p in primary.named_parameters() if not n.startswith("mixers.")}
    replacement=dict(alt.named_parameters())
    assert all(torch.equal(p,replacement[n]) for n,p in shared.items())
    out.append(dict(seed=seed,shared_tensors=len(shared),shared_parameters=sum(p.numel() for p in shared.values()),
        ssd=sum(p.numel() for p in primary.parameters()),lstm=sum(p.numel() for p in alt.parameters()),
        ssd_mixer=sum(p.numel() for p in primary.mixers.parameters()),lstm_mixer=sum(p.numel() for p in alt.mixers.parameters()),
        lstm_hidden=alt.mixers[0].hidden,cpu_rng_equal=True,cuda_rng_equal=cuda is not None))
(HERE/"matched_architecture.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
print(out)
