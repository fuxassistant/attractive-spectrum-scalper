# Local replay API

All JSON uses null for unknown; absolute nanosecond clocks are strings.
GET `/api/scenes` -> `{scenes:[{id,date,title,phase,side}],protocol:{...}}`.
POST `/api/session` `{scene_id}` -> state.
POST `/api/reset` `{session_id}` -> new state; original attempt stays in journal.
POST `/api/action` `{session_id,mode:'semantic',action_id}` or
`{session_id,mode:'direct',side:1|-1,take_R:1|2}` or `{session_id,mode:'wait'}` -> state.
POST `/api/advance` `{session_id,seconds:positive number <=303}` -> state.
POST `/api/loss` `{session_id,probabilities:[7],learning_rate:.5,focus_index:0}` -> loss lab.
GET `/api/receipt?session_id=...` -> downloadable complete attempt receipt.
Errors: `{error:'human explanation'}` with HTTP 400. No future response prior to maturity.

State shape:
```javascript
{
 session_id, scene_id, attempt, repeated, cursor_seconds, horizon_seconds:300,
 asof_utc, origin_utc, symbol, date, phase, phase_label, side, risk_per_oz,
 can_open, can_advance, finished, decision:null|{mode,action_id,physical_side,take_R,entry_price,stop_price,take_price},
 prices:[{seconds,price}], // BID; visible prefix only, min/max preserved by PREFIX buckets
 candles:[{seconds,open,high,low,close,closed}], // visible prefix 15s OHLC
 poi:{low,high,anchor_price,extreme_price,anchor_seconds,extreme_seconds,recognized_seconds,note},
 past:{title,description,facts:[{label,value}],events:[{seconds,label,price}],features:[{name,value}],feature_digest},
 predictions:[{action_id,label,physical_side,take_R,q_clean,q_economic,path_prob:[7],retention_prob:[5]}],
 path_labels:[7], retention_labels:[5],
 position:null|{status,event,event_seconds,mark_R,realized_R,equity_path:[{seconds,value}],shadow_path:[{seconds,value}]},
 feedback:{stage:'decision'|'running'|'mature',first_event:null|{event,seconds},note},
 outcome:null|{action_id,state_index,state_label,retention_state_index,retention_label,clean_reward_R,economic_reward_R,economic_status,terminal_R,mfe_R,mae_R,time_underwater_fraction,clean_exit_seconds,economic_release_seconds},
 comparison:[], // at maturity: all four actions + outcomes, never before
 lab:null|{loss,components,gradient,after_step,curve,state_labels,probabilities,logits,target,gradient_check,component_gradients},
 heads:null|{}, // separate retention/mean heads at maturity (see loss_lab.py)
 temporal_audit:null|{}, // discrete labels around boundaries (at maturity)
 notes:[string]
}
```

Frozen X and predictions refer to t0 throughout the round. Advancing shows execution
and delayed feedback, not a fresh feature recomputation. One fixed-horizon action
per round; repeated rounds are explicitly unblinded. WAIT has no trade loss; it
reveals four counterfactual action cards at maturity for study, not a WAIT target.
The lab changes a copied forecast, never stored model weights or user decision.
