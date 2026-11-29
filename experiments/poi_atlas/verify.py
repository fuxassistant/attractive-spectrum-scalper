"""Verify every offline link, picture, feature case and audited checkpoint before packing."""
import argparse
import hashlib
import json
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
from PIL import Image


ROOT = Path("research_results/poi_atlas").resolve()


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.urls = []
        self.ids = set()
        self.feed(path.read_text(encoding="utf8"))

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        for key in ("src", "href"):
            if attrs.get(key):
                self.urls.append(attrs[key])


def four_cases(file, group, category, fields):
    data = pd.read_csv(ROOT / file)
    counts = data.groupby(group)[category].agg(["size", "nunique"])
    assert len(counts) == fields and counts.eq(4).all().all(), file
    return len(data)


def verify():
    pages = {path: Page(path) for path in ROOT.rglob("*.html")}
    references = 0
    for path, page in pages.items():
        for url in page.urls:
            target = urlsplit(url)
            assert not target.scheme and not target.netloc, (path, url)
            file = (path.parent / unquote(target.path)).resolve() if target.path else path
            assert file.is_relative_to(ROOT) and file.is_file(), (path, url)
            if target.fragment and file.suffix.lower() == ".html":
                assert unquote(target.fragment) in pages[file].ids, (path, url)
            references += 1
    pictures = list(ROOT.rglob("*.png")) + list(ROOT.rglob("*.jpg"))
    for path in pictures:
        with Image.open(path) as img:
            assert min(img.size) > 100, path
            img.verify()

    cases = {
        "base": four_cases("base/cases.csv", ["id"], "case", 86),
        "policy": four_cases("policy/examples.csv", ["stage", "feature"], "category", 60),
        "gru": four_cases("gradient/cases.csv", ["head"], "selection", 7),
        "trees": four_cases("trees/cases.csv", ["head"], "case", 6),
    }
    dates = pd.read_csv(ROOT / "calendar/weeks.csv")
    assert (len(dates), int(dates.admitted_days.sum()), int(dates.onsets.sum())) == (8, 39, 674)
    raw = pd.read_csv(ROOT / "calendar/native_40d_sources.csv")
    assert len(raw) == 40 and raw["day"].nunique() == 40
    audit = json.loads((ROOT / "gradient/audit.json").read_text(encoding="utf8"))
    checks = audit["checkpoint_comparisons"]
    assert audit["normalization_exact"] and len(checks) == 8
    assert all(c["param_max_abs"] == 0 and c["prob_max_abs"] < 2e-7 for c in checks)
    native = pd.read_csv(ROOT / "gradient/chart_asof.csv")
    assert len(native) == 28 and native.max_bbo_difference.eq(0).all()
    steps = pd.read_csv(ROOT / "gradient/steps.csv")
    assert len(steps) == 2544 and steps["norm"].notna().all()
    policy = pd.read_csv(ROOT / "policy/examples.csv")
    assert (policy.feature_ns <= policy.cutoff_ns).all()
    base = pd.read_csv(ROOT / "base/cases.csv")
    assert (base.packet_end_ns.dropna() <= base.loc[base.packet_end_ns.notna(), "cut_ns"]).all()
    review = json.loads((ROOT / "review/outcome_review.json").read_text(encoding="utf8"))
    digest = hashlib.sha256((ROOT / "review/blind_review.json").read_bytes()).hexdigest()
    assert digest == review["blind_sha256"]
    return dict(html=len(pages), local_references=references, images=len(pictures),
                examples=cases, checked_checkpoints=len(checks), optimizer_steps=len(steps),
                diagnostic_weeks=len(dates), native_40day_dates=len(raw),
                prefix_commitment=digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", action="store_true")
    args = parser.parse_args()
    receipt = verify()
    qa = ROOT / "qa"
    qa.mkdir(exist_ok=True)
    (qa / "verification.json").write_text(json.dumps(receipt, indent=2), encoding="utf8")
    print(receipt)
    if args.zip:
        archive = ROOT.with_name("poi_atlas_gc_8w.zip")
        contents = sorted(p for p in ROOT.rglob("*") if p.is_file())
        with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=6) as output:
            for file in contents:
                output.write(file, file.relative_to(ROOT).as_posix())
        with ZipFile(archive) as incoming:
            assert incoming.testzip() is None and len(incoming.namelist()) == len(contents)
        print(f"{archive.name} | {len(contents)} files | {archive.stat().st_size} bytes")


if __name__ == "__main__":
    main()
