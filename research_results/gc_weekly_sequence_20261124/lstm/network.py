"""Temporal encoder, conditional heads and day-balanced multi-task objectives."""
from dataclasses import asdict, dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Recipe:
    name: str = "base"
    hidden: int = 32
    layers: int = 1
    dropout: float = .15
    batch: int = 256
    lr: float = .001
    step_lr: bool = False
    lr_period: int = 2
    external_break: bool = True
    money_weight: float = .15
    break_weight: float = .40
    bag: bool = False
    trade_target: str = ""
    past_weeks: int = 0
    seed_offset: int = 0
    teacher_source: str = "trees"
    flat_weight: bool = False
    history_minutes: int = 60

    def config(self):
        return asdict(self)


BASE = Recipe()
RECIPES = {r.name: r for r in [
    BASE, replace(BASE, name="no_break_feature", external_break=False),
    replace(BASE, name="step_lr", step_lr=True),
    replace(BASE, name="two_layers", layers=2),
    replace(BASE, name="dropout0", dropout=0),
    replace(BASE, name="dropout35", dropout=.35),
    replace(BASE, name="small_batch", batch=64),
    replace(BASE, name="low_lr", lr=.0003),
    replace(BASE, name="money_gradient", money_weight=.75, break_weight=.20),
    replace(BASE, name="orderless", bag=True),
    replace(BASE, name="wide", hidden=64),
    replace(BASE, name="side_geometry",trade_target="geometry"),
    replace(BASE, name="side_cash",trade_target="cash"),
    replace(BASE, name="side_cash_weighted",trade_target="weighted"),
    replace(BASE, name="side_cash_without_break",trade_target="cash",external_break=False),
    replace(BASE, name="rolling4",past_weeks=4),
    replace(BASE, name="seed2",seed_offset=1009),
    replace(BASE, name="seed2_no_break",seed_offset=1009,external_break=False),
    replace(BASE, name="own_break",teacher_source="lstm"),
]}


class MarketLSTM(nn.Module):
    def __init__(self, seq_size, static_size, recipe):
        super().__init__()
        self.recipe = recipe
        h = recipe.hidden
        if recipe.bag:
            self.minute = nn.Sequential(nn.Linear(seq_size,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU())
        else:
            self.lstm = nn.ModuleList(
                nn.LSTM(seq_size if i==0 else h,h,batch_first=True)
                for i in range(recipe.layers)
            )
        self.dropout = nn.Dropout(recipe.dropout)
        self.local = nn.Sequential(nn.Linear(static_size,32),nn.LayerNorm(32),nn.SiLU())
        self.trunk = nn.Sequential(nn.Linear(h+32,48),nn.LayerNorm(48),nn.SiLU())
        self.event = nn.Linear(48,1)
        self.reach = nn.Linear(48,3)
        self.direction = nn.Sequential(nn.Linear(50,24),nn.SiLU(),nn.Linear(24,3))
        self.cash = nn.Linear(48,2)
        if recipe.trade_target:
            self.trade_side = nn.Sequential(nn.Linear(50,24),nn.SiLU(),nn.Linear(24,1))

    def forward(self, seq, static, external):
        if seq.shape[1]!=self.recipe.history_minutes:
            if seq.shape[1]<self.recipe.history_minutes:
                raise ValueError("Input is shorter than the declared physical history.")
            seq=seq[:,-self.recipe.history_minutes:]
        if self.recipe.bag:
            m = self.minute(seq)
            active = seq[:,:,-1:]
            state = (active*m).sum(dim=1) / active.sum(dim=1).clamp_min(1.)
        else:
            o = seq
            for i, layer in enumerate(self.lstm):
                if i:
                    o = self.dropout(o)
                o, _ = layer(o)
            state = o[:,-1]
        trunk = self.trunk(torch.cat([self.dropout(state), self.local(static)],dim=-1))
        trunk = self.dropout(trunk)
        p = external if self.recipe.external_break else torch.zeros_like(external)
        inputs = torch.cat([trunk,p],dim=1)
        outputs = (self.event(trunk).squeeze(1), self.reach(trunk), self.direction(inputs), self.cash(trunk))
        if self.recipe.trade_target:
            return (*outputs,self.trade_side(inputs).squeeze(1))
        return outputs


def weighted_known(loss, target, weight):
    while weight.ndim < target.ndim:
        weight = weight.unsqueeze(-1)
    valid = torch.isfinite(target)
    weighted = weight*valid
    return (loss*weighted).sum(dim=0) / weighted.sum(dim=0).clamp_min(1e-8)


def tasks(outputs, targets, weight, recipe, scale):
    event, reach, direction, cash = outputs[:4]
    ye, yr, yd, yc = targets
    def binary(logits, y):
        loss = F.binary_cross_entropy_with_logits(logits,torch.nan_to_num(y),reduction="none")
        return weighted_known(loss,y,weight)
    horizon_weights = reach.new_tensor([.20,.60,.20])
    event_loss = binary(event,ye)*recipe.break_weight
    reach_loss = (binary(reach,yr)*horizon_weights).sum()*.35
    side_loss = (binary(direction,yd)*horizon_weights).sum()
    ycl = torch.nan_to_num(yc).clamp(-6,6)
    cash_loss = weighted_known((cash-ycl).square(),yc,weight).mean()*recipe.money_weight
    if not recipe.trade_target:
        return [side_loss,reach_loss,event_loss,cash_loss]
    margin = (yc[:,0]-yc[:,1])*scale
    cash_side = torch.where(margin.isfinite() & (margin.abs()>1e-6), (margin>0).float(), torch.nan)
    target = yd[:,1] if recipe.trade_target=="geometry" else cash_side
    orient_loss = F.binary_cross_entropy_with_logits(outputs[4],torch.nan_to_num(target),reduction="none")
    weight_trade = weight
    if recipe.trade_target=="weighted":
        # A $2 difference in counterfactual net between sides is about a $1 trade move.
        # Preserve small examples, limit extreme examples and keep task scale stable.
        weight_trade = weight*(.25 + .75*(torch.nan_to_num(margin).abs()/2).clamp(max=4.))
    return [.2*side_loss,reach_loss,event_loss,cash_loss,.8*weighted_known(orient_loss,target,weight_trade)]
