"""Whole-origin analogue memory: one weight vector for every action and head.

This prespecified follow-on uses an already inspected period. It preserves the
primary study. Every memory item contains the four fixed actions' full outcome
vector; mixtures cannot invent contradictory first-passage probabilities.
Current-query targets never enter inference. Counterfactual historical labels
are available under the exogenous tape assumption, not observed bandit rewards.
"""
from __future__ import annotations

import argparse
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.mechanical_lab.data import ROOT, digest
from experiments.loser_walkforward_v2.prepare import dump, check
from experiments.zone_conditional_v1.model import paired_day_interval
from .model import row_scores
from .run import policy_replay

NS = 1_000_000_000
ACTIONS = ("continuation_1r", "continuation_2r", "counter_1r", "counter_2r")
VARIANTS = ("analogue_geometry", "analogue_place", "analogue_hot")
GEOMETRY = ("x_geo_depth", "x_geo_amplitude", "x_path_efficiency", "x_context_alignment",
            "x_activity_trade_total_log", "x_geo_spread", "x_clock_ny_sin", "x_clock_ny_cos")
PLACE = ("two_dwell_fraction", "two_current_dwell_share", "log_two_completed",
         "two_pass_with_fraction", "two_reject_against_fraction", "signed_log_last_duration_change",
         "ongoing", "log_ongoing_duration")
SPEC = dict(version="whole_origin_analogue_v1", geometry=list(GEOMETRY), place=list(PLACE),
            train_k=64, local_weight=.75, prior_weight=.25, recent_k=32,
            hot_weight=.5, minimum_recent=20, minimum_recent_ess=20., clip=8.,
            distance="Mean squared standardized values plus missing indicators within each group; equal geometry/place groups",
            kernel="1/(1+distance), normalized; same phase required",
            first_episode="First issued origin before target knownness filtering",
            source_scope="Follow-on on previously inspected data; no fresh holdout or winner search",
            bank_support="All four actions full-H known and economic COMPLETE/EMPTY, all feedback mature",
            policy=dict(minimum_predicted_economic_R=.05, decision_spacing_seconds=331))


def previous_weekday(value):
    d = date.fromisoformat(value) - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return str(d)


def feature_vector(row):
    """The only query numerical inputs; no outcome/availability label read."""
    geometry = [float(row[c]) for c in GEOMETRY]
    count = float(row["x_place_order_two_completed"])
    ratio = lambda name: float(row[name]) / count if count > 0 else np.nan
    change = float(row["x_place_order_two_last_duration_change_s"])
    place = [float(row["x_place_profile_two_dwell_fraction"]),
             float(row["x_place_profile_two_current_dwell_share"]), np.log1p(max(0., count)),
             ratio("x_place_order_two_pass_with"), ratio("x_place_order_two_reject_against"),
             np.sign(change)*np.log1p(abs(change)), float(row["x_place_order_ongoing"]),
             np.log1p(max(0., float(row["x_place_order_ongoing_duration_s"])))]
    return np.asarray(geometry + place, float)


def feature_matrix(frame):
    return np.asarray([feature_vector(row) for row in frame.to_dict("records")], float)


class WholePathMemory:
    """Reusable inference object backed by historical whole-action outcomes.

    assess(query_X, matured_bank, variant) accepts only causal query features
    plus identity/date/phase/contract/clock. A caller may supply a larger recent
    bank: admission still enforces prior/current weekday, same contract, strict
    maturity and exclusion of the current episode. Training-prior predictions
    are available only via an explicit diagnostic flag and are never issued.
    """

    def __init__(self, training_bank, *, metadata, training_cutoff_ns, transform=None):
        self.bank = training_bank.reset_index(drop=True).copy()
        self.metadata = dict(metadata)
        self.training_cutoff_ns = int(training_cutoff_ns)
        if not len(self.bank) or not self.bank.release_ns.lt(self.training_cutoff_ns).all():
            raise ValueError("Frozen bank must fully mature before training cutoff")
        if not self.bank.split.eq("train").all() or self.bank.excluded_main.any():
            raise ValueError("Only admitted training memory may fit transforms")
        raw = feature_matrix(self.bank)
        if transform is None:
            median = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0. for c in raw.T])
            filled = np.where(np.isfinite(raw), raw, median)
            std = filled.std(0); std[std < 1e-6] = 1.
            transform = dict(median=median.tolist(), mean=filled.mean(0).tolist(), std=std.tolist())
        self.transform = transform
        self.x = self.scale(raw)
        self.y = np.stack(self.bank.outcomes.to_numpy()).reshape((-1, 4, 14))
        self.phase = self.bank.phase.to_numpy()
        self.priors = {}
        for phase in ("DRIVE", "COUNTER"):
            ix = np.flatnonzero(self.phase == phase)
            if not len(ix):
                raise ValueError("Both phases need at least one frozen whole-origin observation")
            self.priors[phase] = self.y[ix].mean(0)
        self._recent_source = None

    def scale(self, raw):
        raw = np.atleast_2d(raw)
        missing = ~np.isfinite(raw)
        filled = np.where(missing, self.transform["median"], raw)
        values = np.clip((filled-self.transform["mean"])/self.transform["std"], -8, 8)
        # Group geometry values+missing, then place values+missing.
        return np.c_[values[:, :8], missing[:, :8], values[:, 8:], missing[:, 8:]]

    @staticmethod
    def distances(x, query, include_place):
        geometry = ((x[:, :16]-query[:16])**2).mean(1)
        if not include_place:
            return geometry
        return .5*geometry+.5*((x[:, 16:]-query[16:])**2).mean(1)

    @staticmethod
    def nearest(distance, candidates, k):
        # Stable candidate order is chronological; deterministic exact ties.
        order = np.argsort(distance, kind="stable")[:k]
        selected = candidates[order]
        weights = 1/(1+distance[order]); weights /= weights.sum()
        return selected, weights, distance[order]

    def _recent(self, bank):
        if bank is not self._recent_source:
            if bank.split.eq("train").any() or bank.excluded_main.any() or not bank.release_ns.gt(0).all():
                raise ValueError("Recent bank must contain admitted nontraining completed feedback")
            self._recent_source = bank
            self.recent = bank.reset_index(drop=True).copy()
            self.rx = self.scale(feature_matrix(self.recent)) if len(bank) else np.empty((0, 32))
            self.ry = np.stack(self.recent.outcomes.to_numpy()).reshape((-1, 4, 14)) if len(bank) else np.empty((0, 4, 14))
            self.rphase = self.recent.phase.to_numpy()
            self.rdate = self.recent.date.to_numpy()
            self.rsymbol = self.recent.symbol.to_numpy()
            self.repisode = self.recent.episode_id.to_numpy()
            self.rrelease = self.recent.release_ns.to_numpy(np.int64)

    def assess(self, query_X, matured_bank=None, variant="analogue_place", *, diagnostic_training_prior=False):
        if variant not in VARIANTS:
            raise ValueError("Unknown fixed analogue variant")
        q = query_X
        if not isinstance(q["t_ns"],(int,np.integer)) or isinstance(q["t_ns"],(bool,np.bool_)):
            raise TypeError("Query publication clock must be an exact integer")
        t = int(q["t_ns"]); phase = str(q["phase"])
        if phase not in self.priors:
            raise ValueError("Known DRIVE/COUNTER phase required")
        if t < self.training_cutoff_ns and not diagnostic_training_prior:
            raise ValueError("Frozen training bank is not available at this query")
        prior = self.priors[phase]
        selected = np.array([], int); weights = np.array([], float); distances = np.array([], float)
        recent_selected = np.array([], int); recent_weights = np.array([], float); recent_distances = np.array([], float)
        prior_weight = 1.; hot_used = False; pool_count = 0; ess = 0.
        value = prior.copy()
        if not diagnostic_training_prior:
            x = self.scale(feature_vector(q))[0]
            candidates = np.flatnonzero(self.phase == phase)
            d = self.distances(self.x[candidates], x, variant != "analogue_geometry")
            selected, weights, distances = self.nearest(d, candidates, SPEC["train_k"])
            weights *= SPEC["local_weight"]; prior_weight = SPEC["prior_weight"]
            value = np.einsum("i,ijk->jk", weights, self.y[selected]) + prior_weight*prior
            if variant == "analogue_hot" and matured_bank is not None:
                self._recent(matured_bank)
                previous = previous_weekday(str(q["date"]))
                allowed = [str(q["date"])]
                meta = self.metadata.get(previous)
                if meta is not None and not meta["excluded_main"] and meta["symbol"] == q["symbol"]:
                    allowed.append(previous)
                mask = ((self.rphase == phase) & np.isin(self.rdate, allowed)
                        & (self.rsymbol == q["symbol"]) & (self.rrelease < t)
                        & (self.repisode != q["episode_id"]))
                candidates = np.flatnonzero(mask)
                pool_count = len(candidates)
                if pool_count >= SPEC["minimum_recent"]:
                    d = self.distances(self.rx[candidates], x, True)
                    recent_selected, recent_weights, recent_distances = self.nearest(d, candidates, SPEC["recent_k"])
                    ess = float(1/np.sum(recent_weights**2))
                    if ess >= SPEC["minimum_recent_ess"]:
                        hot_used = True
                        weights *= .5; prior_weight *= .5; recent_weights *= .5
                        value = .5*value + np.einsum("i,ijk->jk", recent_weights, self.ry[recent_selected])
                    else:
                        recent_selected = np.array([], int); recent_weights = np.array([], float); recent_distances = np.array([], float)
        ids = self.bank.origin_id.iloc[selected].tolist()
        dates = self.bank.date.iloc[selected].tolist()
        releases = self.bank.release_ns.iloc[selected].astype(int).tolist()
        pools = ["train"]*len(selected)
        if hot_used:
            ids += self.recent.origin_id.iloc[recent_selected].tolist()
            dates += self.recent.date.iloc[recent_selected].tolist()
            releases += self.recent.release_ns.iloc[recent_selected].astype(int).tolist()
            pools += ["recent"]*len(recent_selected)
        receipt = dict(origin_id=q["origin_id"], t_ns=t, date=q["date"], phase=phase, variant=variant,
                       issued=not diagnostic_training_prior, neighbor_origin_ids=ids,
                       neighbor_dates=dates, neighbor_weights=np.r_[weights, recent_weights if hot_used else []].tolist(),
                       neighbor_distances=np.r_[distances, recent_distances if hot_used else []].tolist(),
                       neighbor_pools=pools, neighbor_release_ns=releases,
                       prior_phase=phase, prior_weight=prior_weight, recent_pool_count=pool_count,
                       recent_k=len(recent_selected) if hot_used else 0, recent_ess=ess, hot_used=hot_used)
        return dict(path=value[:, :7], retention=value[:, 7:12], q_clean=value[:, 12],
                    q_economic=value[:, 13], whole_vector=value, neighbors=receipt)


def whole_origins(f):
    """First-origin selection is established BEFORE outcome admissibility."""
    ids = f.drop_duplicates("origin_id").origin_id.to_numpy()
    index = np.column_stack([f.index[f.action_id.eq(a)].to_numpy() for a in ACTIONS])
    for a in range(4):
        if not np.array_equal(f.origin_id.iloc[index[:, a]], ids):
            raise ValueError("Four action rows must align chronologically by origin")
    origins = f.iloc[index[:, 0]].copy().reset_index(drop=True)
    y = np.zeros((len(origins), 4, 14))
    known = np.ones(len(origins), bool)
    release = np.zeros(len(origins), np.int64)
    for a in range(4):
        rows = f.iloc[index[:, a]]
        ok = rows.full_horizon_known.to_numpy(bool) & rows.economic_status.isin(["COMPLETE", "EMPTY"]).to_numpy()
        ok &= np.isfinite(rows.clean_reward_R.to_numpy()) & np.isfinite(rows.economic_reward_R.to_numpy())
        known &= ok
        for i in np.flatnonzero(ok):
            y[i, a, int(rows.clean_state_index.iloc[i])] = 1.
            y[i, a, 7+int(rows.retention_state_index.iloc[i])] = 1.
        y[:, a, 12] = rows.clean_reward_R.to_numpy()
        y[:, a, 13] = rows.economic_reward_R.to_numpy()
        release = np.maximum(release, np.maximum(rows.release_ns.to_numpy(np.int64), rows.economic_release_ns.to_numpy(np.int64)))
    origins["release_ns"] = release
    origins["whole_known"] = known
    origins["first_issued_episode"] = ~origins.episode_id.duplicated(keep="first")
    origins["outcomes"] = list(y.reshape((-1, 56)))
    return origins, index


def mixture_coherence(path, retention, means, tolerance=2e-12):
    """Arrays shaped origins x actions x outcomes, all four in ACTIONS order."""
    differences = []
    for one, two in ((0, 1), (2, 3)):
        differences.extend((np.cumsum(path[:, two, :3], 1)-np.cumsum(path[:, one, :3], 1)).ravel())
        differences.extend(path[:, one, :3].sum(1)-(1-retention[:, one, 0]))
    differences = np.asarray(differences)
    mirror = max(float(np.max(abs(path[:, 0, :3]-path[:, 2, 3:6]))),
                 float(np.max(abs(path[:, 0, 3:6]-path[:, 2, :3]))),
                 float(np.max(abs(path[:, 0, 6]-path[:, 2, 6]))))
    mean_mirror = float(np.max(abs(means[:, 0]+means[:, 2])))
    if np.any(differences > tolerance) or mirror > tolerance or mean_mirror > tolerance:
        raise AssertionError("Whole-origin mixture violated a path implication")
    return dict(inequality_comparisons=len(differences), violations=int((differences>tolerance).sum()),
                maximum_excess=float(max(0., differences.max())), first_event_mirror_error=mirror,
                clean_1r_mean_mirror_error=mean_mirror)


def verify_saved(out, f, memory, recent, origins, index):
    """Reconstruct every saved prediction from whole Y and receipt weights."""
    neighbors = pd.read_parquet(out/"neighbors.parquet")
    with np.load(out/"predictions.npz") as file:
        pred = {key: file[key] for key in file.files}
    bank = pd.read_parquet(out/"bank.parquet").set_index("origin_id")
    lookup = {oid: np.asarray(row.outcomes).reshape(4,14) for oid,row in bank.iterrows()}
    priors = json.loads((out/"training_bank.json").read_text())
    prior_values = {phase: np.mean([lookup[oid] for oid in ids],axis=0) for phase,ids in priors.items()}
    errors=[]; maximum=0.
    for row in neighbors.itertuples(index=False):
        total = float(row.prior_weight)
        expected = total*prior_values[row.prior_phase]
        if any(w<0 for w in row.neighbor_weights):raise AssertionError("Negative mixture weight")
        for oid,w,release,pool in zip(row.neighbor_origin_ids,row.neighbor_weights,row.neighbor_release_ns,row.neighbor_pools):
            if row.issued and release>=row.t_ns:raise AssertionError("Future feedback entered analogue memory")
            if int(bank.loc[oid,"release_ns"])!=release:raise AssertionError("Neighbor maturity receipt differs")
            if bank.loc[oid,"phase"]!=row.phase:raise AssertionError("Analogue crossed phase hard match")
            expected += w*lookup[oid];total+=w
        if abs(total-1)>2e-12:raise AssertionError("Mixture mass differs from1")
        i=int(row.query_index); actual=np.c_[pred[row.variant+"__path"][index[i]],
            pred[row.variant+"__retention"][index[i]],pred[row.variant+"__q_clean"][index[i]],
            pred[row.variant+"__q_economic"][index[i]]]
        error=float(np.max(abs(actual-expected)));maximum=max(maximum,error)
        if error>2e-12:raise AssertionError("Saved prediction not reproduced by whole-origin memory")
    coherence={}
    for variant in VARIANTS:
        coherence[variant]=mixture_coherence(pred[variant+"__path"][index],pred[variant+"__retention"][index],
                                             pred[variant+"__q_clean"][index])
    # Actual held-out query poison: all not-yet-mature recent Y may change;
    # the same issued answer and neighbor receipts must remain unchanged.
    poison_checks=[]
    eligible=origins.loc[origins.split.ne("train") & ~origins.excluded_main]
    samples=eligible.iloc[[0,len(eligible)//2,len(eligible)-1]]
    for query in samples.to_dict("records"):
        base=memory.assess(query,recent,"analogue_hot")
        poisoned=recent.copy();future=poisoned.release_ns.ge(int(query["t_ns"]))
        for i in poisoned.index[future]:poisoned.at[i,"outcomes"]=np.asarray(poisoned.at[i,"outcomes"])[::-1]+17
        modified=memory.assess(query,poisoned,"analogue_hot")
        if not np.array_equal(base["whole_vector"],modified["whole_vector"]) or base["neighbors"]!=modified["neighbors"]:
            raise AssertionError("Unmatured future labels changed an earlier query")
        poison_checks.append(dict(origin_id=query["origin_id"],poisoned_origins=int(future.sum()),exact=True))
    return dict(status="VERIFIED",reconstructed_queries=len(neighbors),reconstructed_action_rows=4*len(neighbors),
                maximum_prediction_error=maximum,coherence=coherence,future_label_poison=poison_checks)


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--study",required=True);ap.add_argument("--out",required=True)
    args=ap.parse_args();study=ROOT/args.study;out=ROOT/args.out;out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise FileExistsError("Supplement output must be empty")
    source=json.loads((study/"manifest.json").read_text())
    for name,sha in source["artifacts"].items():check(study/name,sha)
    protocol=json.loads((study/"protocol.json").read_text());cutoff=int(protocol["train_cutoff_ns"])
    f=pd.read_parquet(study/"observations.parquet").sort_values(["t_ns","action_id"]).reset_index(drop=True)
    origins,index=whole_origins(f)
    bank_mask=origins.first_issued_episode & origins.whole_known & ~origins.excluded_main
    training=origins.loc[bank_mask & origins.split.eq("train") & origins.release_ns.lt(cutoff)].copy()
    recent=origins.loc[bank_mask & origins.split.ne("train")].copy()
    metadata={d:dict(symbol=g.symbol.iloc[0],excluded_main=bool(g.excluded_main.iloc[0])) for d,g in origins.groupby("date")}
    memory=WholePathMemory(training,metadata=metadata,training_cutoff_ns=cutoff)
    dump(out/"protocol.json",dict(spec=SPEC,source_study=str(study),source_manifest_sha256=digest(study/"manifest.json"),
        source_observations_sha256=digest(study/"observations.parquet"),training_cutoff_ns=cutoff,
        training_origins=len(training),recent_admissible_origins=len(recent),
        training_phase_counts=training.phase.value_counts().to_dict(),metadata=metadata,
        transform=memory.transform,implementation_sha256=digest(Path(__file__)),
        training_predictions="In-sample phase-prior diagnostics only, unissued; no own-query label read by assess",
        excluded="Incomplete whole vectors are omitted from historical bank only after first-issued selection; current queries retained"))
    prior_ids={phase:training.loc[training.phase.eq(phase),"origin_id"].tolist() for phase in ("DRIVE","COUNTER")}
    dump(out/"training_bank.json",prior_ids)
    bank_columns=["origin_id","t_ns","date","symbol","phase","episode_id","split","excluded_main","release_ns","outcomes"]
    bank_columns += list(GEOMETRY)+["x_place_profile_two_dwell_fraction","x_place_profile_two_current_dwell_share",
        "x_place_order_two_completed","x_place_order_two_pass_with","x_place_order_two_reject_against",
        "x_place_order_two_last_duration_change_s","x_place_order_ongoing","x_place_order_ongoing_duration_s"]
    pd.concat([training,recent]).loc[:,bank_columns].to_parquet(out/"bank.parquet",index=False)
    pred={};receipts=[]
    for variant in VARIANTS:
        for head,k in (("path",7),("retention",5)):pred[variant+"__"+head]=np.empty((len(f),k))
        for kind in ("clean","economic"):pred[variant+"__q_"+kind]=np.empty(len(f))
    records=origins.to_dict("records")
    for i,query in enumerate(records):
        diagnostic=query["split"]=="train" or bool(query["excluded_main"])
        for variant in VARIANTS:
            answer=memory.assess(query,recent,variant,diagnostic_training_prior=diagnostic)
            for head in ("path","retention","q_clean","q_economic"):
                pred[variant+"__"+head][index[i]]=answer[head]
            receipts.append(dict(query_index=i,**answer["neighbors"]))
        if i%2000==0:print(json.dumps(dict(stage="analogue_queries",done=i,total=len(origins))),flush=True)
    pd.DataFrame(receipts).to_parquet(out/"neighbors.parquet",index=False)
    np.savez_compressed(out/"predictions.npz",**pred)
    daily=[]
    for variant in VARIANTS:
        for (split,day),group in f.loc[f.split.ne("train") & ~f.excluded_main].groupby(["split","date"]):
            ix=group.index[group.full_horizon_known];ei=group.index[group.economic_status.isin(["COMPLETE","EMPTY"])]
            scores={k:float(np.nanmean(v)) for k,v in row_scores(pred[variant+"__path"][ix],f.clean_state_index.iloc[ix].to_numpy(int)).items()}
            ry=f.retention_state_index.iloc[ix].to_numpy(int)
            scores["retention_nll"]=float(-np.log(np.maximum(pred[variant+"__retention"][ix,ry],1e-15)).mean())
            for kind,indices in (("clean",ix),("economic",ei)):
                scores[kind+"_q_mse"]=float(((pred[variant+"__q_"+kind][indices]-f[kind+"_reward_R"].iloc[indices])**2).mean())
            daily.append(dict(variant=variant,split=split,date=day,origins=group.origin_id.nunique(),**scores))
    daily=pd.DataFrame(daily);daily.to_parquet(out/"daily_metrics.parquet",index=False)
    measures=[c for c in daily if c not in ("variant","split","date","origins")]
    metrics=[]
    for (variant,split),g in daily.groupby(["variant","split"]):
        metrics.append(dict(variant=variant,split=split,days=len(g),origins=int(g.origins.sum()),
                            **{m:float(g[m].mean()) for m in measures}))
    reference=pd.read_parquet(study/"daily_metrics.parquet")
    comparisons=[]
    all_daily=pd.concat([daily,reference],ignore_index=True)
    for left,right in (("analogue_geometry","geometry"),("analogue_place","sequence"),
        ("analogue_place","analogue_geometry"),("analogue_hot","analogue_place"),("analogue_hot","sequence")):
        for measure in measures:
            a=all_daily.loc[all_daily.variant.eq(left)&all_daily.split.eq("test")].set_index("date")[measure]
            b=all_daily.loc[all_daily.variant.eq(right)&all_daily.split.eq("test")].set_index("date")[measure]
            comparisons.append(dict(left=left,right=right,metric=measure,**paired_day_interval((a-b).to_numpy())))
    trace,policy=policy_replay(f,pred,SPEC["policy"]);trace.to_parquet(out/"policy_trace.parquet",index=False)
    dump(out/"metrics.json",dict(prediction_metrics=metrics,policy_metrics=policy,contrasts=comparisons,
        variants=list(VARIANTS),bank=dict(training=len(training),recent=len(recent)),
        source_scope=SPEC["source_scope"],admission="EXPLORATORY_WHOLE_ORIGIN_MEMORY; no capital-growth admission"))
    verification=verify_saved(out,f,memory,recent,origins,index);dump(out/"verification.json",verification)
    dump(out/"manifest.json",dict(status="ANALOGUE_SUPPLEMENT_COMPLETE_EXPLORATORY",
        artifacts={p.name:digest(p) for p in out.iterdir() if p.is_file() and p.name!="manifest.json"}))
    print(json.dumps(dict(status="COMPLETE",training=len(training),recent=len(recent),queries=len(origins),verification=verification["status"])),flush=True)


if __name__=="__main__":main()
