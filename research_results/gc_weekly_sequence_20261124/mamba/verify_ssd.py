"""Check the full project Mamba-2 mixer against independently stepped recurrence."""
import copy
import json
from pathlib import Path
import time
import torch
from torch.nn import functional as F
from mamba2_reference import Mamba2Block
from mixer import MarketSSD, opt_groups

HERE = Path(__file__).resolve().parent


def serial(block, x):
    z, channel, step = block.in_proj(x).split([
        block.d_inner, block.d_inner+2*block.d_state, block.nheads
    ], -1)
    xv, b, c = F.silu(block.conv(F.pad(channel.transpose(1, 2),
                       (block.d_conv-1, 0))).transpose(1, 2)).split([
        block.d_inner, block.d_state, block.d_state], -1)
    xv = xv.unflatten(-1, (block.nheads, block.headdim))
    dt = F.softplus(step + block.dt_bias)
    state = x.new_zeros(x.shape[0], block.nheads, block.headdim, block.d_state)
    outputs = []
    for pos in range(x.shape[1]):
        a = torch.exp(-block.A_log.exp() * dt[:, pos])
        inject = xv[:, pos, :, :, None] * b[:, pos, None, None, :]
        state = a[..., None, None]*state + dt[:, pos, :, None, None]*inject
        y = (state*c[:, pos, None, None, :]).sum(-1) + block.D[None,:,None]*xv[:,pos]
        outputs.append(y.flatten(1))
    gated = torch.stack(outputs,1)*F.silu(z)
    return block.out_proj(F.rms_norm(gated,(block.d_inner,),block.norm_weight,eps=1e-5))


def gradcheck(device, dtype):
    torch.manual_seed(2183)
    block=Mamba2Block(16,d_state=8,expand=1,headdim=8,chunk_size=8).to(device,dtype)
    alternate=copy.deepcopy(block)
    x=torch.randn(3,23,16,device=device,dtype=dtype,requires_grad=True)
    y=x.detach().clone().requires_grad_()
    out=block(x)
    ref=serial(alternate,y)
    weight=torch.randn_like(out)
    (out*weight).sum().backward()
    (ref*weight).sum().backward()
    max_err=float((out-ref).detach().abs().max())
    max_grad=max(float((a.grad-b.grad).abs().max()) for a,b in zip(block.parameters(),alternate.parameters()))
    input_grad=float((x.grad-y.grad).abs().max())
    changed=x.detach().clone()
    changed[:,12:] = 6*torch.randn_like(changed[:,12:])
    causal=float((block(changed)[:,:12]-out[:,:12]).detach().abs().max())
    tol=3e-4 if dtype==torch.float32 else 1e-10
    assert max(max_err,max_grad,input_grad,causal) < tol
    return dict(device=device,dtype=str(dtype),forward=max_err,gradient=max_grad,
                input_gradient=input_grad,prefix=causal,atol=tol)


def timing(device):
    samples=128
    m=MarketSSD(18,130,layers=1,dropout=.1).to(device)
    opt=torch.optim.AdamW(opt_groups(m),lr=.001)
    x=torch.randn(samples,60,18,device=device)
    l=torch.randn(samples,130,device=device)
    p=torch.randn(samples,2,device=device)
    for step in range(16):
        if step==3:
            if device=="cuda": torch.cuda.synchronize()
            start=time.perf_counter()
        loss=sum(v.square().mean() for v in m(x,l,p))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    if device=="cuda": torch.cuda.synchronize()
    return dict(batch=samples,seconds_per_step=(time.perf_counter()-start)/13,
                params=sum(x.numel() for x in m.parameters()))


if __name__=="__main__":
    torch.set_num_threads(2)
    result=[gradcheck("cpu",torch.float64)]
    if torch.cuda.is_available(): result.append(gradcheck("cuda",torch.float32))
    report=dict(checks=result,benchmark=timing("cuda" if torch.cuda.is_available() else "cpu"))
    (HERE/"ssd_verification.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(report)
