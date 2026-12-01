"""Draft transcripts for the test-window clips (resumable).

For each clip in test_set/clips: Whisper large-v3 (Urdu) with word timestamps, each word
matched to the speaker(s) active in the draft RTTM, low-confidence segments flagged.
Outputs go to test_set/drafts. Clips that already have a draft are skipped.
"""

import csv
import os
import pathlib
import time

_lib = r"D:\Overlap-Urdu FYP - Development\overlap-aware-urdu-speaker-diarization\.venv\Lib\site-packages\torch\lib"
os.environ["PATH"] = _lib + os.pathsep + os.environ["PATH"]
from faster_whisper import WhisperModel

ROOT = pathlib.Path(r"D:\Overlap-Urdu FYP - Development\FYP-data\main\corpus\test_set")
CLIPS, RTTM, OUT = ROOT / "clips", ROOT / "draft_rttm", ROOT / "drafts"
OUT.mkdir(exist_ok=True)
GAP = 1.5  # seconds of silence that starts a new turn


def read_rttm(path):
    segs = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            f = line.split()
            if len(f) >= 8 and f[0] == "SPEAKER":
                s, d = float(f[3]), float(f[4])
                segs.append((s, s + d, f[7]))
    return segs


def speakers_for(a, b, segs):
    ov = {}
    for s, e, k in segs:
        d = min(e, b) - max(s, a)
        if d > 0:
            ov[k] = ov.get(k, 0) + d
    if not ov:
        return "UNKNOWN", ""
    order = sorted(ov, key=ov.get, reverse=True)
    return order[0], "+".join(order)


def fmt(t):
    m, s = divmod(t, 60)
    return f"{int(m):02d}:{s:04.1f}"


model = WhisperModel("large-v3", device="cuda", compute_type="float16")
summary_path = OUT / "drafts_summary.csv"
new_summary = not summary_path.exists()
summary = open(summary_path, "a", newline="", encoding="utf-8")
sw = csv.writer(summary)
if new_summary:
    sw.writerow(
        [
            "window_id",
            "group",
            "words",
            "segments",
            "low_conf_segments",
            "mean_logprob",
            "seconds_taken",
        ]
    )

clips = sorted(CLIPS.glob("*.wav"))
t_all = time.time()
done = 0
for i, wav in enumerate(clips, 1):
    wid = wav.stem
    if (OUT / f"{wid}.txt").exists():
        continue
    t0 = time.time()
    segs_rttm = read_rttm(RTTM / f"{wid}.rttm")
    segments, info = model.transcribe(
        str(wav),
        language="ur",
        word_timestamps=True,
        vad_filter=False,
        condition_on_previous_text=False,
        beam_size=5,
    )
    words, nseg, nlow, lps = [], 0, 0, []
    for seg in segments:
        nseg += 1
        low = (
            seg.avg_logprob < -1.0
            or seg.compression_ratio > 2.4
            or seg.no_speech_prob > 0.6
        )
        nlow += int(low)
        lps.append(seg.avg_logprob)
        for w in seg.words or []:
            prim, allsp = speakers_for(w.start, w.end, segs_rttm)
            words.append(
                (w.word.strip(), w.start, w.end, w.probability, prim, allsp, low)
            )

    with open(OUT / f"{wid}_words.csv", "w", newline="", encoding="utf-8-sig") as f:
        cw = csv.writer(f)
        cw.writerow(
            [
                "window_id",
                "word",
                "start",
                "end",
                "prob",
                "speaker",
                "all_speakers",
                "low_conf",
            ]
        )
        for w in words:
            cw.writerow(
                [
                    wid,
                    w[0],
                    round(w[1], 2),
                    round(w[2], 2),
                    round(w[3], 3),
                    w[4],
                    w[5],
                    w[6],
                ]
            )

    turns, cur = [], None
    for w in words:
        if cur and w[4] == cur["spk"] and w[1] - cur["end"] <= GAP:
            cur["words"].append(w)
            cur["end"] = w[2]
        else:
            cur = {"spk": w[4], "start": w[1], "end": w[2], "words": [w]}
            turns.append(cur)
    with open(OUT / f"{wid}.txt", "w", encoding="utf-8") as f:
        f.write(
            f"# {wid}  (draft: Whisper large-v3 + draft speaker timeline; correct text and speakers)\n"
        )
        for t in turns:
            lowshare = sum(x[6] for x in t["words"]) / len(t["words"])
            tag = "  [LOW CONFIDENCE]" if lowshare > 0.5 else ""
            f.write(
                f"[{fmt(t['start'])}-{fmt(t['end'])}] {t['spk']}: {' '.join(x[0] for x in t['words'])}{tag}\n"
            )

    sw.writerow(
        [
            wid,
            wid.split("_")[0],
            len(words),
            nseg,
            nlow,
            round(sum(lps) / len(lps), 3) if lps else "",
            round(time.time() - t0, 1),
        ]
    )
    summary.flush()
    done += 1
    print(
        f"[{i}/{len(clips)}] {wid}: {len(words)} words, {nlow}/{nseg} low-confidence segments, {time.time() - t0:.1f}s"
    )

summary.close()
print(f"done: {done} new drafts in {(time.time() - t_all) / 60:.1f} min -> {OUT}")
