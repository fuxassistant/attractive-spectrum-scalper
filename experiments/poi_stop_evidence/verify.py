"""Verify published case links, sample support, shared-clock economics and packaged artifacts."""
import hashlib
import json
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from PIL import Image

from experiments.poi_atlas.verify import Page
from .accounts import OUT


def main():
    pages = {p:Page(p) for p in OUT.rglob("*.html")}
    refs = 0
    for p, page in pages.items():
        for href in page.urls:
            url = urlsplit(href)
            target = p.parent / unquote(url.path) if url.path else p
            assert not url.scheme and target.is_file(), (p, href)
            if url.fragment:
                assert unquote(url.fragment) in pages[target].ids, (p, href)
            refs += 1
    pictures = list(OUT.rglob("*.png"))
    for p in pictures:
        with Image.open(p) as image:
            image.verify()
    cases = pd.read_parquet(OUT/"features.parquet")
    assert len(cases) == 1110 and cases.episode_id.is_unique
    decisions = pd.read_parquet(OUT/"choices.parquet").query("fold=='test'")
    assert (decisions.groupby("policy").episode_id.nunique() == 685).all()
    assert not decisions.duplicated(["policy", "episode_id"]).any()
    labels = pd.read_parquet(OUT/"technical_labels.parquet")
    assert len(labels) == 4440
    a = pd.read_csv(OUT/"account_pairs.csv")
    selected = a.query("cohort=='all' and period=='late' and control=='wait' and policy=='snapshot' and support=='pair'").iloc[0]
    assert selected.days == 57 and selected.units == 12
    assert np.isclose(selected.net-selected.base, selected.delta)
    transfer = pd.read_csv(OUT/"transfer_snapshot_summary.csv").query("period=='all'").set_index("variant")
    snapshot = transfer.loc["zone"]
    assert snapshot.anchors == 676 and snapshot.public == 256 and snapshot.proposed == 10
    assert snapshot.unknown_selected == 2 and snapshot.common_anchors == 660
    np.testing.assert_allclose(transfer.delta.loc[["zone","paid"]], [-3.6, 1.5], atol=1e-8, rtol=0)
    late_receipt = json.loads((OUT/"transfer_snapshot_receipt.json").read_text(encoding="utf8"))
    assert late_receipt["model_sha256"] == hashlib.sha256((OUT/"models.joblib").read_bytes()).hexdigest()
    lat = pd.read_csv(OUT/"latency_pairs.csv")
    fixed = lat.query("period=='late' and support=='both_latencies' and policy=='snapshot'").sort_values("continuation_ms")
    np.testing.assert_equal(fixed.days.to_numpy(), [57,57])
    np.testing.assert_allclose(fixed.delta, [10.7,14.5], atol=1e-7, rtol=0)
    review = json.loads((OUT/"review/outcome_review.json").read_text(encoding="utf8"))
    blind_hash = hashlib.sha256((OUT/"review/blind_review.json").read_bytes()).hexdigest()
    assert review["blind_sha256"] == blind_hash
    old_log = Path("research_results/poi_atlas/qa/tests_all.log").read_text(encoding="utf-8-sig")
    new_log = (OUT/"tests_all.log").read_text(encoding="utf-8-sig")
    old_fail = {line for line in old_log.splitlines() if line.startswith("FAILED ")}
    new_fail = {line for line in new_log.splitlines() if line.startswith("FAILED ")}
    assert len(new_fail) == 20 and old_fail==new_fail
    receipt = dict(local_references=refs, figures=len(pictures), inputs=len(cases),
                   technical_examples=len(labels), late_decisions=685, known_action_pairs=653,
                   policies=decisions.policy.nunique(), legacy_test_failures=len(old_fail),
                   full_suite=new_log.splitlines()[-1], post_transfer_poi_suite=(OUT/"tests_poi.log").read_text(
                       encoding="utf-8-sig").splitlines()[-1], september_anchors=int(snapshot.anchors),
                   september_decisions=int(snapshot.public), blind_sha256=blind_hash)
    (OUT/"verification.json").write_text(json.dumps(receipt,indent=2), encoding="utf8")
    packaged = OUT.with_name("poi_stop_evidence_gc.zip")
    with ZipFile(packaged, "w", ZIP_DEFLATED) as output:
        for file in sorted(p for p in OUT.rglob("*") if p.is_file()):
            output.write(file, file.relative_to(OUT).as_posix())
    with ZipFile(packaged) as archive:
        assert archive.testzip() is None
        print(receipt, len(archive.namelist()), packaged.stat().st_size)


if __name__ == "__main__":
    main()
