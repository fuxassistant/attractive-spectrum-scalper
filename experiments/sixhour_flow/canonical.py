"""Reproduce the full 242-date high-cadence panel, including the July 3 source repair."""
import argparse
import json
import os

# Paths must be bound before the research modules import their tables.
if __name__=="__main__":os.environ["GC_FLOW_CANONICAL"]="1"

import pandas as pd
from threadpoolctl import threadpool_limits
from .features import BASE_OUT,OUT

JULY="2026-07-03"


def link_partition(name,suffix="parquet"):
    target=OUT/name
    target.mkdir(exist_ok=True,parents=True)
    sources=sorted((BASE_OUT/name).glob("*."+suffix))
    assert len(sources)==241,(name,len(sources))
    for p in sources:
        dest=target/p.name
        if not dest.exists():os.link(p,dest)


def core_inputs():
    from . import micro_labels,legs,risk_paths
    for name in ("events","micro","risk_paths"):link_partition(name)
    link_partition("legs","npz")
    added=OUT/"events"/(JULY+".parquet")
    if not added.exists():os.link(BASE_OUT/"july03"/"events.parquet",added)
    micro_labels.label(added);legs.day(added);risk_paths.day(added)
    f=pd.concat([pd.read_parquet(p,columns=["uid","date","decision_ns"]) for p in sorted((OUT/"events").glob("*.parquet"))])
    assert f.uid.is_unique and len(f)==60628 and f.date.nunique()==242
    (OUT/"calendar.json").write_text(json.dumps(dict(dates=sorted(f.date.unique()),n=len(f),
            july3=int((f.date==JULY).sum()),source="native recovered GCQ6",commission_usd_per_oz=0.,
            flow_labels_after_two_way_transit_repair=True),indent=2),encoding="utf8")


def secondary_inputs():
    from . import poc,shape,delayed,moving_lines,session_edges
    p=OUT/"events"/(JULY+".parquet")
    for name in ("poc","shape","delayed","lines","session_edges","session_edges/coverage"):link_partition(name)
    poc.label(JULY);shape.label(p);delayed.label(p);moving_lines.day(p);session_edges.produce(p)


def run(part):
    if OUT==BASE_OUT:raise RuntimeError("Use python -m experiments.sixhour_flow.canonical to bind full-calendar paths")
    if part=="inputs":core_inputs();return
    if part=="secondary":secondary_inputs();return
    if part=="ridge":
        from . import event_models,event_eval,event_adapt,event_budget,hurdle,pressure,friction
        event_models.run(False);event_eval.run();event_adapt.run();event_budget.run();hurdle.run();pressure.run();friction.run()
    if part=="risk":
        from . import micro,pace_bins,risk_calibration
        micro.run();pace_bins.run();risk_calibration.run()
    if part=="legs":
        from . import leg_model,leg_eval,ensemble,meta
        leg_model.run(["last","pooled","ordered","scramble"],[2911,4931],True)
        leg_eval.run();ensemble.run();meta.run()
    if part=="trees":
        from . import event_models,event_eval
        event_models.run(True);event_models.run(False,True);event_eval.run()
    if part=="places":
        from . import poc_eval,shape_eval,delayed_eval,lines_eval,edges_eval,edge_first,edge_first_stats
        poc_eval.run();shape_eval.run();delayed_eval.run();lines_eval.run();edges_eval.run();edge_first.run();edge_first_stats.run()
    if part=="rescue":
        from . import rescue,rescue_expiry,rescue_eval,rescue_marks,rescue_value,recovery_plot,recovery_cases
        rescue.run();rescue_expiry.run();rescue_eval.run();rescue_marks.run();rescue_value.run();recovery_plot.run();recovery_cases.run()
    if part=="activity":
        from . import active_break,active_eval
        active_break.run();active_eval.run()
    if part=="waves":
        from . import first_waves,wave_eval,native_first,wave_scales,edges_visual,wave_visual
        from . import waves_plot,native_edge_example,quarter_build,quarter_eval,quarter_plot,raw_brick_audit
        from . import phase_stress,phase_null,quarter_risk,frozen_plot,phase_case_plot,frozen_exit
        first_waves.run();wave_eval.run();wave_scales.run();native_first.run()
        if not (edges_visual.VIS/'case_index.json').exists():edges_visual.run()
        if not (wave_visual.VIS/'case_index.json').exists():wave_visual.run()
        waves_plot.run();native_edge_example.run();quarter_build.run();quarter_eval.run();quarter_plot.run();raw_brick_audit.run()
        phase_stress.run();phase_null.run();quarter_risk.run();frozen_plot.run();phase_case_plot.choose();phase_case_plot.draw();frozen_exit.generate();frozen_exit.evaluate()
    if part=="effort":
        from . import effort_data,effort_eval,effort_semantics,effort_audit,effort_plot
        effort_data.run();effort_eval.run();effort_semantics.run();effort_audit.run();effort_plot.run()
    if part=="audit":
        from . import decision_audit,tail_rooms,calendar_review,risk_controls
        from . import transit_plot,edges_reconcile,canonical_plot,recheck_audit,calendar_causality,canonical_verify
        decision_audit.run();tail_rooms.run();calendar_review.run();risk_controls.run()
        transit_plot.run();edges_reconcile.run();canonical_plot.run();recheck_audit.run();calendar_causality.run();canonical_verify.run()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("part",choices=["inputs","secondary","ridge","risk","legs","trees","places","rescue","activity","waves","effort","audit"])
    with threadpool_limits(1):run(p.parse_args().part)
