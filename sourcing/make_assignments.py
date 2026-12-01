"""
make_assignments.py - split the 54 test windows between the three annotators.

Rule: the 15 shared windows are split into three groups of 5, and each group is
given to a pair (A+B, B+C, C+A). The 39 other windows go 13 to each person in
row order. Result: every annotator gets 13 own + 10 shared = 23 windows, and
each shared window has exactly two independent annotators.

Usage (from the sourcing folder):
  python make_assignments.py
  python make_assignments.py --names ibrahim areeba ukkashah
"""
import argparse
import csv
from pathlib import Path

CORPUS = Path(r"D:\Overlap-Urdu FYP - Development\FYP-data\main\corpus")

ap = argparse.ArgumentParser()
ap.add_argument("--corpus", default=str(CORPUS))
ap.add_argument("--names", nargs=3, default=["ibrahim", "areeba", "ukkashah"])
args = ap.parse_args()

test = Path(args.corpus) / "test_set"
with open(test / "windows.csv", newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

is_shared = lambda r: str(r["shared"]).strip().lower() in {"1", "true", "yes", "y"}
shared = [r for r in rows if is_shared(r)]
own = [r for r in rows if not is_shared(r)]
a, b, c = args.names
pairs = [(a, b), (b, c), (c, a)]

out = []
for i, r in enumerate(shared):
    p = pairs[min(i * 3 // len(shared), 2)]
    for who, other in ((p[0], p[1]), (p[1], p[0])):
        out.append({"annotator": who, "window_id": r["window_id"], "group": r["group"],
                    "shared": "yes", "partner": other})
per = len(own) // 3
for i, r in enumerate(own):
    who = args.names[min(i // per, 2)]
    out.append({"annotator": who, "window_id": r["window_id"], "group": r["group"],
                "shared": "no", "partner": ""})

out.sort(key=lambda x: (x["annotator"], x["window_id"]))
path = test / "assignments.csv"
with open(path, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=["annotator", "window_id", "group", "shared", "partner"])
    w.writeheader()
    w.writerows(out)

print(f"{len(shared)} shared + {len(own)} own windows -> {path}")
for n in args.names:
    mine = [x for x in out if x["annotator"] == n]
    print(f"  {n}: {len(mine)} windows ({sum(x['shared'] == 'yes' for x in mine)} shared)")
