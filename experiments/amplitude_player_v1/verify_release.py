"""Verify links, decisions, receipts and the full-schedule ledgers in the published player result."""
import argparse
import re
from pathlib import Path
from xml.etree import ElementTree

from experiments.amplitude_trailing_v1.build import sha256, write_json
from .runner import guard, read


def verify(root):
    frozen = guard(root)
    receipts = {}
    for tag in ["test_run_v1","late_run_v1"]:
        folder=root/tag
        entry, actions, score = [read(folder/f) for f in ["entry_seal.json","action_seal.json","scored.json"]]
        if not read(root/"freeze.json")["time_utc"] <= entry["time_utc"] <= actions["time_utc"] <= score["time_utc"]:
            raise ValueError("Decision chronology differs")
        if entry["freeze"]!=frozen or actions["entry_seal"]!=sha256(folder/"entry_seal.json") or score["action_seal"]!=sha256(folder/"action_seal.json"):
            raise ValueError("Broken decision chain")
        if score["score_receipt"]!=sha256(folder/"score/receipt.json") or score["event_outcomes"]!=sha256(folder/"score/event_outcomes.parquet"):
            raise ValueError("Money receipt differs")
        for dirname, key in [("score","files"),("diagnostics","artifacts")]:
            for name, expected in read(folder/dirname/"receipt.json")[key].items():
                if sha256(folder/dirname/name)!=expected:
                    raise ValueError(f"Changed result {tag}/{dirname}/{name}")
        receipts[tag]=sha256(folder/"scored.json")
    links = {}
    docs = [root/"REPORT_RU.md", Path(__file__).with_name("README.md"),root/"well_formed_v1/REPORT_RU.md"]
    for doc in docs:
        matches = re.findall(r"\[[^\]]+\]\(([^)]+)\)",doc.read_text(encoding="utf8"))
        for link in matches:
            if not link.startswith(("https://","http://","#")) and not (doc.parent/link.strip("<>").split("#")[0]).exists():
                raise ValueError(f"Broken link in {doc}: {link}")
        links[str(doc)]=len(matches)
    suites = [s.attrib for s in ElementTree.parse(root/"verification.xml").iter("testsuite")]
    if not suites or any(int(s[k]) for s in suites for k in ["failures","errors"]):
        raise ValueError("Regression suite has errors")
    references=[root/"cli_replay.json",root/"execution_independent_v1/audit_receipt.json",
                root/"events_dev_v1/input_audit.json",root/"late_fxpro_m1_v1/source_qa.json",
                root/"well_formed_v1/score/complete.json",root/"learner_pre2026_independent.json",
                root/"posthoc_hazard_v1/receipt.json"]
    for name, expected in read(references[-1])["files"].items():
        if sha256(references[-1].parent/name)!=expected:
            raise ValueError("Timing control result changed")
    write_json(root/"release_verification.json",dict(status="PASS",freeze=frozen,scored=receipts,
               report_sha=sha256(docs[0]),verified_links=links,tests=suites,
               independent={str(p.relative_to(root)):sha256(p) for p in references}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path)
    verify(p.parse_args().root)
