"""
whisper_fill_gaps.py - re-transcribe the blocks Whisper skipped in the bulk excerpts. GPU (lab PC), main .venv.

reports\\whisper_dropped_blocks.csv lists gaps where the bulk run (vad_filter=False) wrote no words although
the machine speaker timeline has speech. This script runs Whisper large-v3 again on each BULK gap, this time
WITH voice-activity filtering (vad_filter=True), on the gap plus a 1 s margin on each side, and keeps only
words whose midpoint lies inside the gap (so words already transcribed next to the gap are not duplicated).
All other settings match whisper_bulk.py (language ur, beam 5, no conditioning on previous text, words
assigned to the machine speaker with the largest time overlap, else nearest within 1 s, else UNKNOWN).

Test-window gaps are NOT re-done: the zero-shot Whisper baseline on the 54 windows keeps its real errors.

NON-DESTRUCTIVE: the original auto_transcripts\\<video>_words.csv files are not touched. Output:
  auto_transcripts_gapfill\\<video_id>_gapfill_words.csv   same columns as the bulk word files
  auto_transcripts_gapfill\\gapfill_index.csv              one row per gap: words found, mean probability
Merging into the main transcripts is a separate, later decision.

Usage (from sourcing, .venv active):  python whisper_fill_gaps.py [--limit N]
Resumable: gaps already in gapfill_index.csv with status ok are skipped.
"""
import argparse
import csv
import os
import time
from pathlib import Path

from whisper_bulk import read_rttm, read_audio, speaker_for

CORPUS = Path(r"D:\Overlap-Urdu FYP - Development\FYP-data\main\corpus")
WORD_FIELDS = ["excerpt_id", "start", "end", "word", "prob", "speaker"]
INDEX_FIELDS = ["excerpt_id", "video_id", "gap_start_s", "gap_end_s", "machine_speech_s", "words", "mean_prob",
                "run_sec", "status"]
MARGIN = 1.0


def append(path, fields, rows):
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--beam", type=int, default=5)
    a = ap.parse_args()
    C = Path(a.corpus)
    out = C / "auto_transcripts_gapfill"
    out.mkdir(exist_ok=True)
    idx = out / "gapfill_index.csv"
    done = set()
    if idx.exists():
        with open(idx, encoding="utf-8-sig") as f:
            done = {(r["excerpt_id"], r["gap_start_s"]) for r in csv.DictReader(f) if r["status"] == "ok"}
    with open(C / "reports" / "whisper_dropped_blocks.csv", encoding="utf-8-sig") as f:
        gaps = [r for r in csv.DictReader(f) if r["kind"] == "bulk"]
    todo = [g for g in gaps if (g["excerpt_or_window"], g["gap_start_s_in_video"]) not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(gaps)} bulk gaps, {len(gaps) - len(todo)} done, {len(todo)} to run "
          f"({sum(float(g['gap_s']) for g in todo) / 60:.1f} min of audio)")
    if not todo:
        return

    import torch
    lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    os.environ["PATH"] = lib + os.pathsep + os.environ.get("PATH", "")
    from faster_whisper import WhisperModel
    print("Loading Whisper large-v3 ...")
    model = WhisperModel("large-v3", device="cuda", compute_type="float16")

    t_all = time.time()
    for i, g in enumerate(todo, 1):
        ex, vid = g["excerpt_or_window"], g["video_id"]
        gs, ge = float(g["gap_start_s_in_video"]), float(g["gap_end_s_in_video"])
        s, e = max(0.0, gs - MARGIN), ge + MARGIN
        segs = [x for x in read_rttm(C / "machine_rttm" / f"{vid}.rttm") if x[1] > s - 2 and x[0] < e + 2]
        audio = read_audio(C / "audio_wav16k" / f"{vid}.wav", s, e)
        t0 = time.time()
        rows = []
        it, _ = model.transcribe(audio, language="ur", word_timestamps=True, vad_filter=True,
                                 condition_on_previous_text=False, beam_size=a.beam)
        for seg in it:
            for w in seg.words or []:
                ws, we = s + w.start, s + w.end
                if gs <= (ws + we) / 2 < ge:
                    rows.append({"excerpt_id": ex, "start": round(ws, 2), "end": round(we, 2), "word": w.word.strip(),
                                 "prob": round(w.probability, 3), "speaker": speaker_for(ws, we, segs)})
        dt = time.time() - t0
        append(out / f"{vid}_gapfill_words.csv", WORD_FIELDS, rows)
        mp = round(sum(r["prob"] for r in rows) / len(rows), 3) if rows else ""
        append(idx, INDEX_FIELDS, [{"excerpt_id": ex, "video_id": vid, "gap_start_s": g["gap_start_s_in_video"],
                                    "gap_end_s": g["gap_end_s_in_video"], "machine_speech_s": g["machine_speech_s_in_gap"],
                                    "words": len(rows), "mean_prob": mp, "run_sec": round(dt, 1), "status": "ok"}])
        print(f"[{i}/{len(todo)}] {ex} {gs:.0f}-{ge:.0f}s: {len(rows)} words, {dt:.1f} s", flush=True)
    print(f"done in {(time.time() - t_all) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
