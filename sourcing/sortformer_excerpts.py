"""
sortformer_excerpts.py - second diarizer (NVIDIA Streaming Sortformer v2.1) on all 402 bulk excerpts, so
every excerpt gets an independent speaker timeline to compare with pyannote (an agreement score per excerpt,
not just on the 54 test windows). GPU (lab PC), runs in .venv-nemo like sortformer_test_windows.py.

For each excerpt in auto_transcripts\\bulk_index.csv it cuts the 300 s from audio_wav16k\\<video_id>.wav
into a temporary WAV (tmp_probes\\sortformer_tmp.wav), diarizes it with the same settings as the test windows,
and writes sortformer_excerpts_rttm\\<excerpt_id>.rttm. Times in the RTTM are VIDEO times (excerpt start
added), so they line up with machine_rttm\\<video_id>.rttm. File id in the RTTM = excerpt_id.
Sortformer finds at most 4 speakers: in Tamasha (about 10 machine speakers per excerpt) it must merge
speakers; the agreement score has to be read with that cap in mind.

NON-DESTRUCTIVE: writes only the new folder, a log, and the temporary WAV.

Usage (from sourcing, .venv-nemo active):  python sortformer_excerpts.py [--limit N]
Resumable: excerpts with an RTTM already written are skipped.
"""
import argparse
import csv
import time
import wave
from pathlib import Path

from sortformer_test_windows import CORPUS, MODEL, parse


def cut(src, dst, start, end):
    with wave.open(str(src), "rb") as r:
        sr, ch, sw = r.getframerate(), r.getnchannels(), r.getsampwidth()
        r.setpos(int(start * sr))
        raw = r.readframes(int((end - start) * sr))
    with wave.open(str(dst), "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(sw)
        w.setframerate(sr)
        w.writeframes(raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    C = Path(a.corpus)
    out = C / "sortformer_excerpts_rttm"
    out.mkdir(exist_ok=True)
    with open(C / "auto_transcripts" / "bulk_index.csv", encoding="utf-8-sig") as f:
        ex = [r for r in csv.DictReader(f) if r.get("status", "ok") == "ok"]
    todo = [r for r in ex if not (out / f"{r['excerpt_id']}.rttm").exists()]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(ex)} excerpts, {len(ex) - len(todo)} done, {len(todo)} to run")
    if not todo:
        return

    import torch
    from nemo.collections.asr.models import SortformerEncLabelModel
    print("cuda available:", torch.cuda.is_available())
    model = SortformerEncLabelModel.from_pretrained(a.model)
    if torch.cuda.is_available():
        model = model.cuda()
    model.eval()
    model.sortformer_modules.chunk_len = 340
    model.sortformer_modules.chunk_right_context = 40
    model.sortformer_modules.fifo_len = 40
    model.sortformer_modules.spkcache_update_period = 300

    tmp = C / "tmp_probes" / "sortformer_tmp.wav"
    tmp.parent.mkdir(exist_ok=True)
    log = out / "sortformer_excerpts_log.csv"
    new = not log.exists()
    t_all = time.time()
    with open(log, "a", newline="", encoding="utf-8") as lf:
        w = csv.writer(lf)
        if new:
            w.writerow(["excerpt_id", "video_id", "start", "end", "model", "segments", "speakers", "run_sec"])
        for i, r in enumerate(todo, 1):
            e, vid, s, en = r["excerpt_id"], r["video_id"], float(r["start"]), float(r["end"])
            t0 = time.time()
            cut(C / "audio_wav16k" / f"{vid}.wav", tmp, s, en)
            segs = [parse(x) for x in model.diarize(audio=[str(tmp)], batch_size=1)[0]]
            names = {k: f"SPEAKER_{j:02d}" for j, k in enumerate(sorted({k for _, _, k in segs}))}
            part = out / f"{e}.rttm.part"
            with open(part, "w", encoding="utf-8", newline="\n") as f:
                for x, y, k in sorted(segs):
                    if y > x:
                        f.write(f"SPEAKER {e} 1 {s + x:.3f} {y - x:.3f} <NA> <NA> {names[k]} <NA> <NA>\n")
            part.replace(out / f"{e}.rttm")
            dt = time.time() - t0
            w.writerow([e, vid, s, en, a.model, len(segs), len(names), round(dt, 2)])
            lf.flush()
            print(f"[{i}/{len(todo)}] {e}: {len(segs)} segments, {len(names)} speakers, {dt:.1f} s", flush=True)
    print(f"done in {(time.time() - t_all) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
