"""Draft RTTM -> Audacity label files (one per clip), for correcting speaker timelines."""

import pathlib

ROOT = pathlib.Path(r"D:\Overlap-Urdu FYP - Development\FYP-data\main\corpus\test_set")
SRC, DST = ROOT / "draft_rttm", ROOT / "labels"
DST.mkdir(exist_ok=True)

n = 0
for rttm in sorted(SRC.glob("*.rttm")):
    rows = []
    for line in rttm.read_text(encoding="utf-8").splitlines():
        f = line.split()
        if len(f) >= 8 and f[0] == "SPEAKER":
            s = float(f[3])
            rows.append((s, s + float(f[4]), f[7]))
    rows.sort()
    text = "".join(f"{s:.3f}\t{e:.3f}\t{k}\n" for s, e, k in rows)
    (DST / f"{rttm.stem}_labels.txt").write_text(text, encoding="utf-8")
    n += 1
print(n, "label files written to", DST)
