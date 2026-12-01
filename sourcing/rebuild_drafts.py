"""Rebuild draft .txt files from the saved word tables (no GPU needed).

- words with speaker UNKNOWN get the nearest speaker within 1 s
- a turn is marked LOW CONFIDENCE when its mean word probability is below the threshold
Usage: python rebuild_drafts.py [threshold]   (default 0.5)
"""

import csv
import pathlib
import sys

ROOT = pathlib.Path(r"D:\Overlap-Urdu FYP - Development\FYP-data\main\corpus\test_set")
DRAFTS, RTTM = ROOT / "drafts", ROOT / "draft_rttm"
THRESH = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
GAP, NEAR = 1.5, 1.0


def read_rttm(path):
    segs = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            f = line.split()
            if len(f) >= 8 and f[0] == "SPEAKER":
                s, d = float(f[3]), float(f[4])
                segs.append((s, s + d, f[7]))
    return segs


def nearest(a, b, segs):
    best, best_d = None, NEAR + 1
    for s, e, k in segs:
        d = a - e if e <= a else (s - b if s >= b else 0)
        if d < best_d:
            best, best_d = k, d
    return best if best_d <= NEAR else None


def fmt(t):
    m, s = divmod(t, 60)
    return f"{int(m):02d}:{s:04.1f}"


stats = {}
for wcsv in sorted(DRAFTS.glob("*_words.csv")):
    wid = wcsv.name[: -len("_words.csv")]
    with open(wcsv, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        continue
    segs = read_rttm(RTTM / f"{wid}.rttm")
    for r in rows:
        if r["speaker"] == "UNKNOWN":
            k = nearest(float(r["start"]), float(r["end"]), segs)
            if k:
                r["speaker"] = k
    with open(wcsv, "w", newline="", encoding="utf-8-sig") as f:
        cw = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        cw.writeheader()
        cw.writerows(rows)

    turns, cur = [], None
    for r in rows:
        s, e, p = float(r["start"]), float(r["end"]), float(r["prob"])
        if cur and r["speaker"] == cur["spk"] and s - cur["end"] <= GAP:
            cur["words"].append((r["word"], p))
            cur["end"] = e
        else:
            cur = {"spk": r["speaker"], "start": s, "end": e, "words": [(r["word"], p)]}
            turns.append(cur)

    group = wid.split("_")[0]
    g = stats.setdefault(group, [0, 0])
    with open(DRAFTS / f"{wid}.txt", "w", encoding="utf-8") as f:
        f.write(
            f"# {wid}  (draft: Whisper large-v3 + draft speaker timeline; correct text and speakers)\n"
        )
        for t in turns:
            mean_p = sum(p for _, p in t["words"]) / len(t["words"])
            low = mean_p < THRESH
            g[0] += low
            g[1] += 1
            tag = "  [LOW CONFIDENCE]" if low else ""
            f.write(
                f"[{fmt(t['start'])}-{fmt(t['end'])}] {t['spk']}: {' '.join(w for w, _ in t['words'])}{tag}\n"
            )

print(f"threshold {THRESH}")
for group, (low, total) in stats.items():
    print(f"{group}: {low}/{total} turns low confidence ({100 * low / total:.0f}%)")
