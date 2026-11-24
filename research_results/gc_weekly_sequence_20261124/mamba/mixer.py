"""Multi-task event-time readout on the validated Mamba-2 SSD mixer."""
import torch
from torch import nn
from torch.nn import functional as F
from mamba2_reference import Mamba2Block


class MarketSSD(nn.Module):
    def __init__(self, seq_width, local_width, width=24, layers=1, dropout=.1, d_state=8,
                 mixture=False,other_width=0,ssl=False,race=False):
        super().__init__()
        self.input = nn.Linear(seq_width, width)
        self.second_input = nn.Linear(other_width,width) if other_width else None
        self.fuse = nn.Linear(4*width,2*width) if other_width else None
        self.mixers = nn.ModuleList([
            Mamba2Block(width, d_state=d_state, expand=1, headdim=8, chunk_size=16)
            for _ in range(layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in range(layers)])
        self.final_norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)
        self.local = nn.Sequential(nn.Linear(local_width, 40), nn.LayerNorm(40), nn.SiLU())
        self.body = nn.Sequential(nn.Linear(40 + width * 2, 48), nn.LayerNorm(48),
                                  nn.SiLU(), nn.Dropout(dropout))
        self.mixture = mixture
        self.reach = nn.Linear(48, 6 if mixture else 3)
        self.breakage = nn.Linear(48, 1)
        self.direction = nn.Sequential(nn.Linear(48 if mixture else 50, 24), nn.SiLU(),
                                       nn.Linear(24, 6 if mixture else 3))
        self.cash = nn.Linear(48, 4)
        # Initial weights and dropout RNG of the matched primary model remain identical.
        with torch.random.fork_rng(devices=[]):
            self.next_minute=nn.Linear(width,4) if ssl else None
            self.race_head=nn.Linear(50,6) if race else None
            self.after_flip=nn.Linear(50,2) if race else None

    def encode(self,seq,projection,trace=False):
        # For every minute retain its actual age and explicit support, including gaps.
        # Unsupported minutes have zero market values, all presence flags false.
        # The mixer evolves through real elapsed time, including an unobserved clock step.
        observed = seq[..., -2:-1]
        h = projection(seq)
        for layer, norm in zip(self.mixers, self.norms):
            h = h + self.dropout(layer(norm(h)))
        h = self.final_norm(h)
        average = (h * observed).sum(1) / observed.sum(1).clamp_min(1)
        summary=torch.cat([h[:,-1],average],dim=-1)
        return (summary,h) if trace else summary

    def forward(self, seq, local, risk):
        minute_trace=None
        if self.next_minute is not None:
            state,minute_trace=self.encode(seq,self.input,trace=True)
        elif self.second_input is None:
            state=self.encode(seq,self.input)
        else:
            minute,brick=seq
            parts=torch.cat([self.encode(minute,self.input),self.encode(brick,self.second_input)],dim=-1)
            state=self.fuse(parts)
        encoded = self.body(torch.cat([state,self.local(local)], dim=-1))
        break_logit=self.breakage(encoded).squeeze(1)
        cash=F.softplus(self.cash(encoded))
        if not self.mixture:
            direction_input=torch.cat([encoded,risk],1)
            base=(break_logit,self.reach(encoded),self.direction(direction_input),cash)
            if self.race_head is not None:
                return (*base,{"race":self.race_head(direction_input),"after":self.after_flip(direction_input)})
            if self.next_minute is None:return base
            return (*base,self.next_minute(minute_trace[:,:-1]))
        branch_reach=self.reach(encoded).reshape(-1,2,3)
        branch_dir=self.direction(encoded).reshape(-1,2,3)
        external=(1+risk[:,0])/2
        q=torch.where(risk[:,1]>.5,external,break_logit.sigmoid().detach())
        joint=torch.stack([1-q,q],dim=1)[:,:,None]*branch_reach.sigmoid()
        total_reach=joint.sum(1)
        follow=(joint*branch_dir.sigmoid()).sum(1)/total_reach.clamp_min(1e-7)
        return (break_logit,torch.logit(total_reach,eps=1e-7),torch.logit(follow,eps=1e-7),
                cash,branch_reach,branch_dir)


def opt_groups(model):
    kept, regular = [], []
    for p in model.parameters():
        if p.ndim == 1 or getattr(p, "_no_weight_decay", False):
            kept.append(p)
        else:
            regular.append(p)
    return [{"params": regular, "weight_decay": .01}, {"params": kept, "weight_decay": 0.}]


class ProjectedLSTM(nn.Module):
    """Drop-in residual mixer with the closest feasible recurrent parameter count."""
    def __init__(self,width,target_parameters):
        super().__init__()
        def count(hidden):
            # PyTorch LSTM has separate input and recurrent biases per gate.
            return 4*hidden*(width+hidden+2)+(hidden*width if hidden!=width else 0)
        self.hidden=min(range(1,width+1),key=lambda h:abs(count(h)-target_parameters))
        self.recurrent=nn.LSTM(width,self.hidden,batch_first=True,num_layers=1,dropout=0.)
        self.projection=nn.Identity() if self.hidden==width else nn.Linear(self.hidden,width,bias=False)

    def forward(self,x):
        states,_=self.recurrent(x)
        return self.projection(states)


def substitute_lstm(model,width,seed):
    """Replace only mixers after common parameter initialization; preserve global RNG."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed+913)
        model.mixers=nn.ModuleList([ProjectedLSTM(width,sum(p.numel() for p in block.parameters()))
                                    for block in model.mixers])
