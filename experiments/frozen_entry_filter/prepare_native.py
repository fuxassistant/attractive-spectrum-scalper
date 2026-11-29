"""Stage the unchanged portable parent's BBO and raw route watermarks for new UTC files."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.entry_retest_study.forward import native_inputs as native

OUT = ROOT / "research_results/frozen_entry_filter"
DATES = sorted(d.name for d in native.MAP.iterdir() if d.is_dir() and d.name > "2026-09-10")


def prepare(day):
    start = pd.Timestamp(day, tz="UTC").value // native.MIN
    all_minutes = np.arange(start-1, start+1440)
    with patch.object(native,"DEST",OUT):
        native.prepare(day, all_minutes, {})
    # entry_allowed in these newly prepared UTC files is the native-only gate.
    receipt = json.loads((OUT/"native"/day/"receipt.json").read_text())
    assert receipt["route"] and receipt["all_publications"]


if __name__ == "__main__":
    for day in sys.argv[1:] or DATES:
        prepare(day)
