"""
download_audio.py - fetch the audio for this dataset yourself (the release contains no audio).

For each video in videos.csv: download the audio with yt-dlp, convert it to 16 kHz mono 16-bit WAV with
FFmpeg (the format every label was made on), and optionally cut the excerpts and test windows listed in
manifest.jsonl.

Requirements: Python 3.9+, `pip install yt-dlp`, FFmpeg on PATH.
Be polite: one video at a time with a pause between downloads. If YouTube asks you to sign in or to
confirm you are not a bot, stop and try again later; do not work around it.

Usage (from the release folder):
  python tools/download_audio.py --out audio                 full videos -> audio/wav16k/<video_id>.wav
  python tools/download_audio.py --out audio --cut           also cut audio/items/<id>.wav for every manifest item
  python tools/download_audio.py --out audio --only test     only videos needed for the test windows
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

STOP_WORDS = ("sign in to confirm", "not a bot", "429", "too many requests")


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--out", default="audio")
    ap.add_argument("--cut", action="store_true")
    ap.add_argument("--only", choices=["all", "test", "train", "dev"], default="all")
    ap.add_argument("--pause", type=float, default=20.0, help="seconds between downloads")
    a = ap.parse_args()
    rel, out = Path(a.release), Path(a.out)
    raw, wav, items = out / "raw", out / "wav16k", out / "items"
    for d in (raw, wav, items):
        d.mkdir(parents=True, exist_ok=True)
    manifest = [json.loads(line) for line in open(rel / "manifest.jsonl", encoding="utf-8")]
    if a.only != "all":
        keep = {"test": ("test", "test_verified"), "train": ("train",), "dev": ("dev",)}[a.only]
        manifest = [m for m in manifest if m["split"] in keep]
    need = sorted({m["video_id"] for m in manifest})
    with open(rel / "videos.csv", newline="", encoding="utf-8") as f:
        urls = {r["video_id"]: r["url"] for r in csv.DictReader(f)}
    print(f"{len(need)} videos needed")
    for i, vid in enumerate(need, 1):
        target = wav / f"{vid}.wav"
        if target.exists():
            continue
        code, log = run([sys.executable, "-m", "yt_dlp", "-f", "bestaudio", "--no-playlist",
                         "-o", str(raw / f"{vid}.%(ext)s"), urls[vid]])
        if any(s in log.lower() for s in STOP_WORDS):
            print("YouTube asked for verification or rate-limited us. Stopping; try again later.")
            return
        src = next(iter(raw.glob(f"{vid}.*")), None)
        if code != 0 or src is None:
            print(f"[{i}/{len(need)}] {vid}: download failed (video may be removed or private)")
            continue
        code, log = run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-ac", "1", "-ar", "16000",
                         "-sample_fmt", "s16", str(target)])
        print(f"[{i}/{len(need)}] {vid}: {'ok' if code == 0 else 'conversion failed'}")
        time.sleep(a.pause)
    if a.cut:
        n = 0
        for m in manifest:
            src, dst = wav / f"{m['video_id']}.wav", items / f"{m['id']}.wav"
            if src.exists() and not dst.exists():
                run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(m["start"]), "-t", str(m["end"] - m["start"]),
                     "-i", str(src), "-c", "copy", str(dst)])
                n += 1
        print(f"cut {n} items -> {items}")


if __name__ == "__main__":
    main()
