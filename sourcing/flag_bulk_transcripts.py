"""
flag_bulk_transcripts.py - turn grouping and [LOW CONFIDENCE] flags for the bulk excerpts
(the same rules rebuild_drafts.py applies to the test windows). CPU only.

Reads   auto_transcripts\\bulk_index.csv, auto_transcripts\\<video_id>_words.csv, machine_rttm\\<video_id>.rttm
Writes  auto_transcripts\\turns\\<excerpt_id>.txt     one turn per line, times relative to the excerpt start:
                                                     [mm:ss.s-mm:ss.s] SPEAKER_NN: words  [LOW CONFIDENCE]
        auto_transcripts\\turns_index.csv             per excerpt: words, turns, low-confidence turns,
                                                     UNKNOWN words before and after reassignment
The word files are not changed.

Rules (see docs/preprocessing_rules.md): UNKNOWN words get the nearest machine speaker within 1.0 s;
a turn is consecutive words of one speaker with gaps of at most 1.5 s; a turn is LOW CONFIDENCE when
its mean word probability is below the threshold (default 0.7).

Usage (from sourcing): python flag_bulk_transcripts.py [--threshold 0.7]
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

CORPUS = Path(r"D:\Overlap-Urdu FYP - Development\FYP-data\main\corpus")
GAP, NEAR = 1.5, 1.0


def read_rttm(path):
    segs = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            f = line.split()
            if len(f) >= 8 and f[0] == "SPEAKER":
                s = float(f[3])
                segs.append((s, s + float(f[4]), f[7]))
    return segs


def nearest(a, b, segs):
    best, best_d = None, NEAR + 1
    for s, e, k in segs:
        d = a - e if e <= a else (s - b if s >= b else 0)
        if d < best_d:
            best, best_d = k, d
    return best if best_d <= NEAR else None


def fmt(t):
    m, s = divmod(max(t, 0.0), 60)
    return f"{int(m):02d}:{s:04.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--threshold", type=float, default=0.7)
    a = ap.parse_args()
    at = Path(a.corpus) / "auto_transcripts"
    out = at / "turns"
    out.mkdir(exist_ok=True)

    with open(at / "bulk_index.csv", newline="", encoding="utf-8-sig") as f:
        idx = [r for r in csv.DictReader(f) if r.get("status") == "ok"]
    by_video = defaultdict(list)
    for r in idx:
        by_video[r["video_id"]].append(r)

    rows, totals = [], defaultdict(lambda: [0, 0, 0])
    for vid, exs in sorted(by_video.items()):
        words = defaultdict(list)
        with open(at / f"{vid}_words.csv", newline="", encoding="utf-8-sig") as f:
            for w in csv.DictReader(f):
                words[w["excerpt_id"]].append(w)
        segs = read_rttm(Path(a.corpus) / "machine_rttm" / f"{vid}.rttm")
        for ex in exs:
            eid, t0 = ex["excerpt_id"], float(ex["start"])
            ws = sorted(words.get(eid, []), key=lambda w: float(w["start"]))
            unk_before = sum(w["speaker"] == "UNKNOWN" for w in ws)
            turns, cur = [], None
            for w in ws:
                s, e, p, k = float(w["start"]), float(w["end"]), float(w["prob"]), w["speaker"]
                if k == "UNKNOWN":
                    k = nearest(s, e, segs) or "UNKNOWN"
                if cur and k == cur["spk"] and s - cur["end"] <= GAP:
                    cur["words"].append((w["word"], p))
                    cur["end"] = e
                else:
                    cur = {"spk": k, "start": s, "end": e, "words": [(w["word"], p)]}
                    turns.append(cur)
            unk_after, low = 0, 0
            lines = [f"# {eid}  (automatic: Whisper large-v3 + pyannote community-1 speakers; "
                     f"times relative to {t0:.1f} s in the video; flag = mean word probability < {a.threshold})\n"]
            for t in turns:
                mean_p = sum(p for _, p in t["words"]) / len(t["words"])
                is_low = mean_p < a.threshold
                low += is_low
                if t["spk"] == "UNKNOWN":
                    unk_after += len(t["words"])
                tag = "  [LOW CONFIDENCE]" if is_low else ""
                lines.append(f"[{fmt(t['start'] - t0)}-{fmt(t['end'] - t0)}] {t['spk']}: "
                             f"{' '.join(x for x, _ in t['words'])}{tag}\n")
            (out / f"{eid}.txt").write_text("".join(lines), encoding="utf-8")
            rows.append([eid, ex["group"], vid, len(ws), len(turns), low,
                         round(low / len(turns), 3) if turns else 0, unk_before, unk_after])
            g = totals[ex["group"]]
            g[0] += len(turns)
            g[1] += low
            g[2] += len(ws)

    with open(at / "turns_index.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["excerpt_id", "group", "video_id", "words", "turns", "low_conf_turns",
                    "low_conf_share", "unknown_words_before", "unknown_words_after"])
        w.writerows(rows)
    print(f"{len(rows)} excerpts -> {out}")
    for g, (t, l, n) in sorted(totals.items()):
        print(f"  {g:8s} {n:7d} words {t:6d} turns  {l:5d} low confidence ({100 * l / t:.0f}%)")
    print(f"  UNKNOWN words: {sum(r[7] for r in rows)} before, {sum(r[8] for r in rows)} after reassignment")


if __name__ == "__main__":
    main()
