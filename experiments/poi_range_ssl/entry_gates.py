"""Exploratory compression-at-entry controls and outcome-conditioned order diagnostics."""
import numpy as np
import pandas as pd

from experiments.poi_selfcrit_90.scores import day_interval
from .data import OUT
from .evaluate import marks


def main():
    origins = pd.read_parquet(OUT/"forecast_index.parquet")
    probs = np.load(OUT/"probabilities.npz")
    labels = np.load(OUT/"answers.npz")["events"]
    origins["rotation"] = probs["ssl_E3"][:,1]
    origins["contraction"] = probs["ssl_E2"][:,0]
    # A ranking score, not an independence assumption or joint probability.
    origins["both_scores"] = np.sqrt(origins.rotation*origins.contraction)
    origins["real_rotation"] = labels[:,3]
    origins["real_width"] = labels[:,2]
    fills = pd.read_parquet(OUT/"fills.parquet").query("latency_ms == 100")
    keep = ["episode_id","rotation","contraction","both_scores","real_rotation","real_width"]
    df = fills.merge(origins[keep], on="episode_id", validate="one_to_one")
    london = pd.to_datetime(df.visit_ns,utc=True).dt.tz_convert("Europe/London")
    new_york = london.dt.tz_convert("America/New_York")
    local_min = london.dt.hour*60+london.dt.minute
    us_min = new_york.dt.hour*60+new_york.dt.minute
    # Daily clock references in the user's design; no assumption that an auction ran that date.
    df["phase"] = np.select([local_min<630,local_min<900,us_min<810],
        ["London_to_1030","1030_to_1500_London","London_1500_to_NY_1330"],default="after_NY_1330")
    initiatives = ["rotation","contraction","both_scores"]
    thresholds = df.loc[df.split.eq("cal") & df.eligible,initiatives].quantile(2/3)
    rows, outcomes, clock_rows, rotation_rows = [], [], [], []
    for split, group in df.groupby("split"):
        group = group.sort_values(["date","visit_ns"]).reset_index(drop=True)
        for gate in ["mechanical", *initiatives]:
            choose = group.eligible if gate == "mechanical" else group.eligible & (group[gate]>=thresholds[gate])
            status, cash = marks(group,choose.to_numpy())
            opened = group[(status==1) & group.status.isin(["both","single"])]
            lo,hi = day_interval(cash,group.date)
            rows.append(dict(split=split,gate=gate,threshold=thresholds.get(gate,np.nan),
                             proposals=choose.sum(),submitted=np.isin(status,[1,3]).sum(),fills=len(opened),
                             unknown=(status==3).sum(),known_total=np.nansum(cash),
                             mean_vs_wait=np.nanmean(cash),lo=lo,hi=hi))
            if gate=="rotation":
                tagged=group.assign(cash=cash,status=status)
                for phase,g in tagged.groupby("phase",sort=False):
                    clock_rows.append(dict(split=split,phase=phase,onsets=len(g),submitted=g.status.isin([1,3]).sum(),
                        unknown=g.status.eq(3).sum(),net_known=g.cash.sum(),
                        fraction_rotation=g.loc[g.real_rotation>=0,"real_rotation"].mean(),
                        fraction_contraction=g.loc[g.real_width>=0,"real_width"].eq(0).mean()))
            known=opened[opened.real_rotation>=0]
            groups=known.groupby("real_rotation").pnl
            if groups.ngroups==2:
                no_turn,turn=groups.mean().reindex([0,1])
                rotation_rows.append(dict(split=split,gate=gate,fills=len(known),turns=int(known.real_rotation.sum()),
                    fraction=known.real_rotation.mean(),with_rotation=turn,without_rotation=no_turn,
                    break_even_fraction=-no_turn/(turn-no_turn) if turn>0>no_turn else np.nan))
            if gate == "mechanical":
                for task in ["real_rotation","real_width"]:
                    for state, cases in opened.groupby(task):
                        outcomes.append(dict(split=split,teacher=task,state=int(state),observed_fills=len(cases),
                                             mean_pnl=cases.pnl.mean(),wins=cases.pnl.gt(0).sum(),
                                             mean_10s=cases.markout10.mean(),
                                             fill_delay_median=(cases.fill_ns-cases.visit_ns).median()/1.e9))
    pd.DataFrame(rows).to_csv(OUT/"entry_gates.csv",index=False)
    pd.DataFrame(outcomes).to_csv(OUT/"teacher_vs_fills.csv",index=False)
    pd.DataFrame(clock_rows).to_csv(OUT/"clock_slices.csv",index=False)
    pd.DataFrame(rotation_rows).to_csv(OUT/"rotation_economics.csv",index=False)


if __name__ == "__main__":
    main()
