"""
sortformer_test_windows.py - second diarizer baseline on the 54 verified test windows.

Runs NVIDIA Streaming Sortformer v2.1 (end-to-end, overlap-aware, up to 4 speakers,
licence CC-BY-4.0) on test_set\\clips\\<window_id>.wav and writes one RTTM per window to
test_set\\sortformer_rttm\\<window_id>.rttm, in the same format as test_set\\draft_rttm.
The scoring script then compares pyannote (draft_rttm) and Sortformer against the gold labels.

Runs in its own virtual environment (.venv-nemo), not the main .venv, so NeMo cannot
change the main environment. Does not use common.py.

Usage (from the sourcing folder, .venv-nemo active, lab PC GPU)
  python sortformer_test_windows.py            all windows not done yet (resumable)
  python sortformer_test_windows.py --limit 1  try one window first
"""
import argparse
import csv
import time
from pathlib import Path

CORPUS = Path(r"D:\Overlap-Urdu FYP - Development\FYP-data\main\corpus")
MODEL = "nvidia/diar_streaming_sortformer_4spk-v2.1"


def parse(seg):
    """One Sortformer segment -> (start, end, speaker). Accepts 'start end speaker_N' or a tuple."""
    p = seg.split() if isinstance(seg, str) else list(seg)
    return float(p[0]), float(p[1]), str(p[2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    ts = Path(args.corpus) / "test_set"
    out = ts / "sortformer_rttm"
    out.mkdir(exist_ok=True)
    clips = sorted((ts / "clips").glob("*.wav"))
    todo = [c for c in clips if not (out / f"{c.stem}.rttm").exists()]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(clips)} clips, {len(clips) - len(todo)} already done, {len(todo)} to run")
    if not todo:
        return

    import torch
    from nemo.collections.asr.models import SortformerEncLabelModel
    print("cuda available:", torch.cuda.is_available())
    model = SortformerEncLabelModel.from_pretrained(args.model)
    if torch.cuda.is_available():
        model = model.cuda()
    model.eval()
    # high-accuracy streaming settings from the model card (about 30 s latency; we run offline anyway)
    model.sortformer_modules.chunk_len = 340
    model.sortformer_modules.chunk_right_context = 40
    model.sortformer_modules.fifo_len = 40
    model.sortformer_modules.spkcache_update_period = 300

    log = ts / "sortformer_log.csv"
    new_log = not log.exists()
    t_all = time.time()
    with open(log, "a", newline="", encoding="utf-8") as lf:
        w = csv.writer(lf)
        if new_log:
            w.writerow(["window_id", "model", "segments", "speakers", "run_sec"])
        for i, clip in enumerate(todo, 1):
            t0 = time.time()
            segs = [parse(s) for s in model.diarize(audio=[str(clip)], batch_size=1)[0]]
            names = {k: f"SPEAKER_{j:02d}" for j, k in enumerate(sorted({k for _, _, k in segs}))}
            tmp = out / f"{clip.stem}.rttm.part"
            with open(tmp, "w", encoding="utf-8", newline="\n") as f:
                for a, b, k in sorted(segs):
                    if b > a:
                        f.write(f"SPEAKER {clip.stem} 1 {a:.3f} {b - a:.3f} <NA> <NA> {names[k]} <NA> <NA>\n")
            tmp.replace(out / f"{clip.stem}.rttm")
            dt = time.time() - t0
            w.writerow([clip.stem, args.model, len(segs), len(names), round(dt, 2)])
            lf.flush()
            print(f"[{i}/{len(todo)}] {clip.stem}: {len(segs)} segments, {len(names)} speakers, {dt:.1f} s")
    print(f"done in {(time.time() - t_all) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
