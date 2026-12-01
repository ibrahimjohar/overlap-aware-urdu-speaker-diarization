"""Corrected Audacity label files -> RTTM.

Usage: python audacity_to_rttm.py corrected\\NAME [output_folder]
Paths that are not absolute are taken relative to the test_set folder.
Default output: test_set\\gold_rttm\\NAME
"""

import pathlib
import re
import sys

ROOT = pathlib.Path(r"D:\Overlap-Urdu FYP - Development\FYP-data\main\corpus\test_set")
src = pathlib.Path(sys.argv[1])
if not src.is_absolute():
    src = ROOT / src
dst = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "gold_rttm" / src.name
if not dst.is_absolute():
    dst = ROOT / dst
dst.mkdir(parents=True, exist_ok=True)

warnings, n = 0, 0
for lab in sorted(src.glob("*_labels.txt")):
    wid = lab.name[: -len("_labels.txt")]
    rows = []
    for i, line in enumerate(lab.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("\\"):
            continue
        p = line.split("\t")
        try:
            s, e, name = float(p[0]), float(p[1]), p[2].strip().replace(" ", "_")
        except (ValueError, IndexError):
            print(f"WARNING {lab.name} line {i}: cannot read '{line}'")
            warnings += 1
            continue
        if e <= s:
            print(f"WARNING {lab.name} line {i}: end before start, skipped")
            warnings += 1
            continue
        if not re.fullmatch(r"SPEAKER_\d+", name):
            print(f"WARNING {lab.name} line {i}: unusual speaker name '{name}'")
            warnings += 1
        rows.append((s, e, name))
    rows.sort()
    with open(dst / f"{wid}.rttm", "w", encoding="utf-8") as f:
        for s, e, k in rows:
            f.write(f"SPEAKER {wid} 1 {s:.3f} {e - s:.3f} <NA> <NA> {k} <NA> <NA>\n")
    n += 1
print(f"{n} RTTM files written to {dst} ({warnings} warnings)")
