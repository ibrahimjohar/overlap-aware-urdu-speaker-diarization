"""
whisper_bulk.py - bulk automatic transcription of overlap-rich excerpts.

What it does
  1. Reads the newest reports\\categories_*.csv and keeps the eligible videos.
  2. Cuts each video's audio into 5-minute chunks, scores each chunk with the
     machine speaker labels (machine_rttm), and picks chunks per video:
     70% highest-overlap, 30% random (same recipe as the test set).
  3. Skips any chunk that touches a test window (test_set\\windows.csv).
  4. Transcribes the chunks with Whisper large-v3 on the GPU, in priority
     order: triple -> tamasha -> other. Word-level times and speakers.
  5. Resumable: finished chunks are listed in auto_transcripts\\bulk_index.csv.

Usage (from the sourcing folder, venv active)
  python whisper_bulk.py --dry-run                 plan only, no GPU
  python whisper_bulk.py --stop-after-min 200      real run, stops cleanly
"""

import argparse
import csv
import glob
import math
import os
import random
import sys
import time
import wave
from pathlib import Path

import numpy as np

CORPUS = Path(r"D:\Overlap-Urdu FYP - Development\FYP-data\main\corpus")
ELIGIBLE = {"main_overlap", "secondary_overlap", "diversity", "release_anchor"}
CHUNK = 300  # seconds per excerpt
MARGIN = 120  # seconds skipped at the start and end of each video
MIN_SPEECH = 0.6  # a chunk must be at least 60% speech
TOP_SHARE = 0.7  # share of chunks taken by highest overlap
GROUPS = ["triple", "tamasha", "other"]  # priority order
INDEX_FIELDS = [
    "excerpt_id",
    "group",
    "video_id",
    "start",
    "end",
    "overlap_frac",
    "speech_frac",
    "words",
    "mean_prob",
    "audio_sec",
    "run_sec",
    "status",
]
WORD_FIELDS = ["excerpt_id", "start", "end", "word", "prob", "speaker"]


def pick_col(fields, *names):
    low = {f.lower().strip(): f for f in fields}
    for n in names:
        if n in low:
            return low[n]
    return None


def group_of(channel, title):
    text = f"{channel} {title}".lower()
    if "triple" in text:
        return "triple"
    if "tamasha" in text:
        return "tamasha"
    return "other"


def load_videos(corpus):
    files = sorted(glob.glob(str(corpus / "reports" / "categories_*.csv")))
    if not files:
        sys.exit("No categories_*.csv found in " + str(corpus / "reports"))
    with open(files[-1], newline="", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        fields = rd.fieldnames or []
        cv = pick_col(fields, "video_id", "id", "videoid")
        cc = pick_col(fields, "category", "cat")
        ch = pick_col(fields, "channel", "channel_title", "channel_name", "uploader")
        ct = pick_col(fields, "title")
        if not cv or not cc:
            sys.exit(
                f"Cannot find video id / category columns in {files[-1]}: {fields}"
            )
        out = []
        for r in rd:
            if (r.get(cc) or "").strip() not in ELIGIBLE:
                continue
            out.append(
                (
                    r[cv].strip(),
                    group_of(r.get(ch, "") if ch else "", r.get(ct, "") if ct else ""),
                )
            )
    return out


def read_rttm(path):
    segs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) >= 8 and p[0] == "SPEAKER":
                s = float(p[3])
                segs.append((s, s + float(p[4]), p[7]))
    return segs


def wav_seconds(path):
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate()


def activity(segs, n):
    cnt = np.zeros(n, dtype=np.int16)
    for s, e, _ in segs:
        a = max(0, int(s * 10))
        b = min(n, int(math.ceil(e * 10)))
        if b > a:
            cnt[a:b] += 1
    return cnt


def load_test_windows(corpus):
    path = corpus / "test_set" / "windows.csv"
    res = {}
    if path.exists():
        with open(path, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                res.setdefault(r["video_id"], []).append(
                    (float(r["start"]), float(r["end"]))
                )
    return res


def plan_chunks(corpus, hours, seed):
    rng = random.Random(seed)
    tests = load_test_windows(corpus)
    per_group = {g: [] for g in GROUPS}
    for vid, grp in load_videos(corpus):
        rttm = corpus / "machine_rttm" / f"{vid}.rttm"
        wav = corpus / "audio_wav16k" / f"{vid}.wav"
        if not rttm.exists() or not wav.exists():
            continue
        dur = wav_seconds(wav)
        cnt = activity(read_rttm(rttm), int(dur * 10) + 1)
        cands = []
        t = MARGIN
        while t + CHUNK <= dur - MARGIN:
            a, b = int(t * 10), int((t + CHUNK) * 10)
            seg = cnt[a:b]
            sp = int((seg >= 1).sum())
            ov = int((seg >= 2).sum())
            sf = sp / len(seg)
            of = ov / sp if sp else 0.0
            hit = any(t < te and t + CHUNK > ts for ts, te in tests.get(vid, []))
            if sf >= MIN_SPEECH and not hit:
                cands.append(
                    {
                        "video_id": vid,
                        "group": grp,
                        "start": t,
                        "end": t + CHUNK,
                        "speech_frac": sf,
                        "overlap_frac": of,
                    }
                )
            t += CHUNK
        if cands:
            per_group[grp].append((vid, cands))

    chosen = []
    for grp in GROUPS:
        vids = per_group[grp]
        if not vids:
            continue
        q = max(1, round(hours[grp] * 3600 / CHUNK / len(vids)))
        for vid, cands in vids:
            q_v = min(q, len(cands))
            ranked = sorted(cands, key=lambda c: -c["overlap_frac"])
            k_top = math.ceil(TOP_SHARE * q_v)
            top = ranked[:k_top]
            rest = ranked[k_top:]
            rnd = rng.sample(rest, min(q_v - k_top, len(rest))) if q_v > k_top else []
            for rank, c in enumerate(top + rnd):
                c["rank"] = rank
                c["excerpt_id"] = f"{vid}_{int(c['start']):05d}"
                chosen.append(c)
    chosen.sort(
        key=lambda c: (GROUPS.index(c["group"]), c["rank"], c["video_id"], c["start"])
    )
    return chosen


def speaker_for(ws, we, segs):
    best, bo = None, 0.0
    for s, e, k in segs:
        o = min(we, e) - max(ws, s)
        if o > bo:
            bo, best = o, k
    if best:
        return best
    bd = 1.0
    for s, e, k in segs:
        d = s - we if s >= we else (ws - e if e <= ws else 0.0)
        if d < bd:
            bd, best = d, k
    return best or "UNKNOWN"


def read_audio(path, start, end):
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        w.setpos(int(start * sr))
        raw = w.readframes(int((end - start) * sr))
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def load_done(index_path):
    done = set()
    if index_path.exists():
        with open(index_path, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("status") == "ok":
                    done.add(r["excerpt_id"])
    return done


def append_rows(path, fields, rows):
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--triple-h", type=float, default=8.0)
    ap.add_argument("--tamasha-h", type=float, default=12.0)
    ap.add_argument("--other-h", type=float, default=8.0)
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument(
        "--stop-after-min",
        type=float,
        default=0.0,
        help="stop cleanly after this many minutes (0 = no limit)",
    )
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    corpus = Path(args.corpus)
    hours = {"triple": args.triple_h, "tamasha": args.tamasha_h, "other": args.other_h}
    chosen = plan_chunks(corpus, hours, args.seed)
    out_dir = corpus / "auto_transcripts"
    index_path = out_dir / "bulk_index.csv"
    done = load_done(index_path)

    print("\nPlan (5-minute excerpts):")
    total = 0.0
    for g in GROUPS:
        cs = [c for c in chosen if c["group"] == g]
        vids = len({c["video_id"] for c in cs})
        h = len(cs) * CHUNK / 3600
        total += h
        mo = sum(c["overlap_frac"] for c in cs) / len(cs) if cs else 0.0
        print(
            f"  {g:8s} {len(cs):4d} excerpts  {vids:3d} videos  {h:5.1f} h audio  mean overlap {mo:.2f}"
        )
    left = [c for c in chosen if c["excerpt_id"] not in done]
    left_h = len(left) * CHUNK / 3600
    print(f"  total    {len(chosen):4d} excerpts  {total:5.1f} h audio")
    print(
        f"  already done: {len(chosen) - len(left)}   remaining: {len(left)} ({left_h:.1f} h audio, "
        f"about {left_h / 4.3:.1f} GPU hours at 4.3x real time)"
    )
    if args.dry_run:
        return

    # GPU libraries: make the CUDA DLLs inside torch\lib visible to this script
    import torch

    lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    os.environ["PATH"] = lib + os.pathsep + os.environ.get("PATH", "")
    from faster_whisper import WhisperModel

    out_dir.mkdir(parents=True, exist_ok=True)
    print("\nLoading Whisper large-v3 ...")
    model = WhisperModel("large-v3", device="cuda", compute_type="float16")

    t_start = time.time()
    audio_total = run_total = 0.0
    n_done = 0
    for i, c in enumerate(left, 1):
        if args.stop_after_min and (time.time() - t_start) / 60 >= args.stop_after_min:
            print(
                f"\nStopping: reached {args.stop_after_min} minutes. Run the same command to resume."
            )
            break
        vid = c["video_id"]
        segs_all = read_rttm(corpus / "machine_rttm" / f"{vid}.rttm")
        segs = [s for s in segs_all if s[1] > c["start"] - 2 and s[0] < c["end"] + 2]
        audio = read_audio(corpus / "audio_wav16k" / f"{vid}.wav", c["start"], c["end"])
        t0 = time.time()
        rows = []
        probs = []
        seg_iter, _ = model.transcribe(
            audio,
            language="ur",
            word_timestamps=True,
            vad_filter=False,
            condition_on_previous_text=False,
            beam_size=args.beam,
        )
        for seg in seg_iter:
            for w in seg.words or []:
                ws, we = c["start"] + w.start, c["start"] + w.end
                rows.append(
                    {
                        "excerpt_id": c["excerpt_id"],
                        "start": round(ws, 2),
                        "end": round(we, 2),
                        "word": w.word.strip(),
                        "prob": round(w.probability, 3),
                        "speaker": speaker_for(ws, we, segs),
                    }
                )
                probs.append(w.probability)
        dt = time.time() - t0
        append_rows(out_dir / f"{vid}_words.csv", WORD_FIELDS, rows)
        append_rows(
            index_path,
            INDEX_FIELDS,
            [
                {
                    "excerpt_id": c["excerpt_id"],
                    "group": c["group"],
                    "video_id": vid,
                    "start": c["start"],
                    "end": c["end"],
                    "overlap_frac": round(c["overlap_frac"], 3),
                    "speech_frac": round(c["speech_frac"], 3),
                    "words": len(rows),
                    "mean_prob": round(sum(probs) / len(probs), 3) if probs else 0,
                    "audio_sec": CHUNK,
                    "run_sec": round(dt, 1),
                    "status": "ok",
                }
            ],
        )
        audio_total += CHUNK
        run_total += dt
        n_done += 1
        print(
            f"[{i}/{len(left)}] {c['group']:7s} {c['excerpt_id']}  ovl {c['overlap_frac']:.2f}  "
            f"{len(rows)} words  {dt:.0f}s ({CHUNK / dt:.1f}x)"
        )

    if n_done:
        print(
            f"\nThis run: {n_done} excerpts, {audio_total / 3600:.2f} h audio in "
            f"{run_total / 3600:.2f} h ({audio_total / run_total:.1f}x real time)."
        )
        print(f"Still remaining: {len(left) - n_done}")


if __name__ == "__main__":
    main()
