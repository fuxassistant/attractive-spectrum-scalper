"""Build this standalone research snapshot with integrity hashes and a deterministic ZIP."""
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


HERE = Path(__file__).resolve().parent
NAME = "GC_Renko_Race_Portable_2026-08-31.zip"
ROOT_FILES = [
    "README_RU.md", "requirements.txt", "score.py", "verify.py", "native_math.py", "rebuild_example.py",
    "schema.json", "input_contract.json", "snapshot.json", "source_lineage.json", "break_trees.json", "race.cbm",
    "conditional.parquet", "shadow_history.parquet", "example_inputs.parquet", "example_settlements.parquet",
]


def main():
    names = list(ROOT_FILES)
    names += [p.relative_to(HERE).as_posix() for sub in ("reference", "native") for p in (HERE / sub).glob("*") if p.is_file()]
    hashes = {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in sorted(names)}
    (HERE / "checksums.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    with ZipFile(HERE / NAME, "w") as bundle:
        for n in sorted([*hashes, "checksums.json"]):
            info = ZipInfo(n, date_time=(2026, 11, 24, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            bundle.writestr(info, (HERE / n).read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=6)
    print(NAME, (HERE / NAME).stat().st_size, hashlib.sha256((HERE / NAME).read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
