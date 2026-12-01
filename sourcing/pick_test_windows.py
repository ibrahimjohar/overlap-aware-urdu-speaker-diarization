"""Pick the human-verified test windows: 60 s clips, stratified by source.

Reads the newest reports/categories_*.csv and machine_rttm/*.rttm, picks windows
(70% highest-overlap, 30% random so the sample is not only what pyannote flagged),
cuts the WAV clips and writes a draft speaker-timeline (RTTM) per clip.
Windows whose machine-estimated overlap is above --max-overlap are excluded.
"""

import argparse
import csv
import math
import random
import wave
from pathlib import Path

import numpy as np

CORPUS = Path(r"D:\Overlap-Urdu FYP - Development\FYP-data\main\corpus")
RES = 0.1  # seconds per activity frame
ELIGIBLE = {"main_overlap", "secondary_overlap", "diversity", "release_anchor"}
SHARES = {"tamasha": 0.4, "triple": 0.3, "other": 0.3}


def group_of(channel):
    c = channel.lower()
    if "tamasha" in c:
        return "tamasha"
    if "triple" in c:
        return "triple"
    return "other"


def read_rttm(path):
    segs = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        f = line.split()
        if len(f) >= 8 and f[0] == "SPEAKER":
            s, d = float(f[3]), float(f[4])
            segs.append((s, s + d, f[7]))
    return segs


def windows_for(segs, win, step, margin):
    end = max(e for _, e, _ in segs)
    n = int(math.ceil(end / RES)) + 2
    diff = np.zeros(n + 1, dtype=np.int32)
    for s, e, _ in segs:
        diff[min(n, int(s / RES))] += 1
        diff[min(n, int(math.ceil(e / RES)))] -= 1
    cnt = np.cumsum(diff)[:n]
    sp = np.concatenate([[0], np.cumsum(cnt >= 1)])
    ov = np.concatenate([[0], np.cumsum(cnt >= 2)])
    w = int(win / RES)
    out, t = [], margin
    while t + win <= end - margin:
        a = int(t / RES)
        b = a + w
        out.append((t, (ov[b] - ov[a]) / w, (sp[b] - sp[a]) / w))
        t += step
    return out


def pick(cands, n, random_share, rng, win, cap_top=2, cap_all=3):
    chosen, per = [], {}

    def ok(c, cap):
        if per.get(c["video"], 0) >= cap:
            return False
        return all(
            not (x["video"] == c["video"] and abs(x["start"] - c["start"]) < win)
            for x in chosen
        )

    n_top = int(round(n * (1 - random_share)))
    for c in sorted(cands, key=lambda c: -c["ovl"]):
        if len(chosen) >= n_top:
            break
        if ok(c, cap_top):
            chosen.append(dict(c, kind="top_overlap"))
            per[c["video"]] = per.get(c["video"], 0) + 1
    pool = cands[:]
    rng.shuffle(pool)
    for c in pool:
        if len(chosen) >= n:
            break
        if ok(c, cap_all):
            chosen.append(dict(c, kind="random"))
            per[c["video"]] = per.get(c["video"], 0) + 1
    return chosen


def cut_wav(src, dst, start, dur):
    with wave.open(str(src), "rb") as w:
        fr = w.getframerate()
        w.setpos(int(start * fr))
        frames = w.readframes(int(dur * fr))
        params = w.getparams()
    with wave.open(str(dst), "wb") as o:
        o.setparams(params)
        o.writeframes(frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--win", type=float, default=60)
    ap.add_argument("--step", type=float, default=30)
    ap.add_argument("--total-min", type=float, default=54)
    ap.add_argument("--shared-min", type=float, default=15)
    ap.add_argument("--random-share", type=float, default=0.3)
    ap.add_argument("--max-overlap", type=float, default=0.75)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    csv_path = (
        Path(args.csv)
        if args.csv
        else sorted((CORPUS / "reports").glob("categories_*.csv"))[-1]
    )
    print("using", csv_path.name, "| max overlap per window:", args.max_overlap)
    rows = [
        r
        for r in csv.DictReader(open(csv_path, encoding="utf-8", errors="replace"))
        if r["category"] in ELIGIBLE
    ]

    N = int(round(args.total_min * 60 / args.win))
    quota = {g: int(round(N * s)) for g, s in SHARES.items()}
    quota["other"] = N - quota["tamasha"] - quota["triple"]
    NS = int(round(args.shared_min * 60 / args.win))
    squota = {g: int(round(NS * s)) for g, s in SHARES.items()}
    squota["other"] = NS - squota["tamasha"] - squota["triple"]

    cands = {g: [] for g in SHARES}
    info, skipped = {}, 0
    for r in rows:
        vid = r["video_id"]
        rttm, wav = (
            CORPUS / "machine_rttm" / f"{vid}.rttm",
            CORPUS / "audio_wav16k" / f"{vid}.wav",
        )
        if not (rttm.exists() and wav.exists()):
            skipped += 1
            continue
        segs = read_rttm(rttm)
        if not segs:
            skipped += 1
            continue
        g = group_of(r["channel"])
        info[vid] = (r, segs, wav)
        for t, ovl, speech in windows_for(segs, args.win, args.step, margin=120):
            if speech >= 0.7 and ovl <= args.max_overlap:
                cands[g].append(
                    {"video": vid, "start": t, "ovl": ovl, "speech": speech}
                )
    print("videos skipped (no RTTM or WAV):", skipped)

    out = CORPUS / "test_set"
    (out / "clips").mkdir(parents=True, exist_ok=True)
    (out / "draft_rttm").mkdir(parents=True, exist_ok=True)

    table = []
    for g in SHARES:
        print(f"{g}: {len(cands[g])} candidate windows, quota {quota[g]}")
        chosen = pick(cands[g], quota[g], args.random_share, rng, args.win)
        if len(chosen) < quota[g]:
            print(f"  WARNING: only {len(chosen)} windows available for {g}")
        shared_ids = {id(c) for c in rng.sample(chosen, min(squota[g], len(chosen)))}
        for c in chosen:
            r, segs, wav = info[c["video"]]
            a, b = c["start"], c["start"] + args.win
            wid = f"{g}_{c['video']}_{int(a):05d}"
            cut_wav(wav, out / "clips" / f"{wid}.wav", a, args.win)
            clipped = [
                (max(s, a) - a, min(e, b) - a, k) for s, e, k in segs if e > a and s < b
            ]
            with open(out / "draft_rttm" / f"{wid}.rttm", "w", encoding="utf-8") as f:
                f.writelines(
                    f"SPEAKER {wid} 1 {s:.3f} {e - s:.3f} <NA> <NA> {k} <NA> <NA>\n"
                    for s, e, k in clipped
                )
            table.append(
                {
                    "window_id": wid,
                    "group": g,
                    "channel": r["channel"],
                    "video_id": c["video"],
                    "title": r["title"],
                    "start": round(a, 1),
                    "end": round(b, 1),
                    "overlap_frac": round(c["ovl"], 3),
                    "speech_frac": round(c["speech"], 3),
                    "speakers": len({k for _, _, k in clipped}),
                    "kind": c["kind"],
                    "shared": id(c) in shared_ids,
                }
            )

    with open(out / "windows.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)

    print("\ngroup | windows | minutes | videos | mean overlap | shared")
    for g in SHARES:
        t = [x for x in table if x["group"] == g]
        if t:
            print(
                f"{g} | {len(t)} | {len(t) * args.win / 60:.0f} | {len({x['video_id'] for x in t})} | "
                f"{sum(x['overlap_frac'] for x in t) / len(t):.2f} | {sum(x['shared'] for x in t)}"
            )
    print("written to", out)


if __name__ == "__main__":
    main()
