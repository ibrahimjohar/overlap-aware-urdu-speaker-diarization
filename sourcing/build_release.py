"""
build_release.py - builds the Tier C release package (annotations only, NO audio) of the FYP-I dataset.
CPU only. Safe to re-run: the output folder is rebuilt file by file.

Output: corpus\\handoff\\release_v0.1_tierC\\
  README.md                 what is inside, how to get the audio, licences, limits
  manifest.jsonl            one line per item (402 automatic excerpts + 54 verified test windows)
  videos.csv                source videos: id, channel, title, published date, duration, URL, tier
  splits\\                   train.txt, dev.txt, test.txt (+ test_out_of_domain.txt, test_verified_videos.txt)
  excerpts\\rttm\\            machine speaker timeline per excerpt (times relative to excerpt start)
  excerpts\\words\\           word-level transcript per excerpt (relative and absolute times, probability, speaker)
  excerpts\\turns\\           turn-level transcript with [LOW CONFIDENCE] flags
  excerpts\\overlap\\         overlap intervals per excerpt (start, end, number of speakers)
  test_windows\\             windows.csv, assignments.csv, pyannote and Sortformer RTTMs, Whisper drafts,
                            and gold labels / scores if they exist (test_set\\gold, test_set\\scores)
  leakage\\                  split rules, speaker-link summary, listening shortlist
  stats\\                    tables and figures (reports\\stats)
  docs\\                     preprocessing_rules.md, preprocessing.json
  tools\\                    download_audio.py, score.py, urdu_text.py
  SHA256SUMS.txt
Speaker embeddings are NOT included (voice prints; internal use only).

Usage (from sourcing): python build_release.py [--version v0.1]
"""
import argparse
import csv
import hashlib
import json
import shutil
import sqlite3
from collections import defaultdict
from pathlib import Path

CORPUS = Path(r"D:\Overlap-Urdu FYP - Development\FYP-data\main\corpus")
HERE = Path(__file__).resolve().parent


def read_rttm(path):
    segs = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) >= 8 and p[0] == "SPEAKER":
                a = float(p[3])
                segs.append((a, a + float(p[4]), p[7]))
    return segs


def overlap_intervals(segs, step=0.01):
    """Regions where 2 or more speakers talk: list of (start, end, max speakers)."""
    if not segs:
        return []
    n = int(max(b for _, b, _ in segs) / step) + 2
    cnt = [0] * n
    for a, b, _ in segs:
        for i in range(int(round(a / step)), int(round(b / step))):
            cnt[i] += 1
    out, start, peak = [], None, 0
    for i, c in enumerate(cnt):
        if c >= 2 and start is None:
            start, peak = i, c
        elif c >= 2:
            peak = max(peak, c)
        elif start is not None:
            out.append((round(start * step, 2), round(i * step, 2), peak))
            start = None
    return out


def source_of(channel):
    c = (channel or "").strip().lower()
    return "triple_trouble" if "triple trouble" in c else ("tamasha" if c == "tamasha" else "other")


def copy_tree(src, dst, pattern="*"):
    n = 0
    if src.exists():
        dst.mkdir(parents=True, exist_ok=True)
        for f in sorted(src.glob(pattern)):
            if f.is_file():
                shutil.copyfile(f, dst / f.name)
                n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--version", default="v0.1")
    a = ap.parse_args()
    C = Path(a.corpus)
    R = C / "handoff" / f"release_{a.version}_tierC"
    for d in ("splits", "excerpts/rttm", "excerpts/words", "excerpts/turns", "excerpts/overlap",
              "test_windows", "leakage", "stats", "docs", "tools"):
        (R / d).mkdir(parents=True, exist_ok=True)

    con = sqlite3.connect(f"file:{C / 'provenance.sqlite'}?mode=ro", uri=True)
    ex = con.execute("""select e.excerpt_id, e.video_id, e.start_s, e.end_s, e.n_speakers_hyp, e.overlap_ratio_hyp,
                        e.split, e.tier, c.title from excerpts e left join channels c using(channel_id)
                        order by e.excerpt_id""").fetchall()
    with open(C / "auto_transcripts" / "bulk_index.csv", newline="", encoding="utf-8-sig") as f:
        bulk = {r["excerpt_id"]: r for r in csv.DictReader(f)}
    turns_idx = {}
    ti = C / "auto_transcripts" / "turns_index.csv"
    if ti.exists():
        with open(ti, newline="", encoding="utf-8-sig") as f:
            turns_idx = {r["excerpt_id"]: r for r in csv.DictReader(f)}
    with open(C / "test_set" / "windows.csv", newline="", encoding="utf-8-sig") as f:
        windows = list(csv.DictReader(f))
    drops = defaultdict(float)
    dfile = C / "reports" / "whisper_dropped_blocks.csv"
    if dfile.exists():
        with open(dfile, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                drops[r["excerpt_or_window"]] += float(r["machine_speech_s_in_gap"])

    # ---- videos.csv
    vids = sorted({e[1] for e in ex} | {w["video_id"] for w in windows})
    q = ("select v.video_id, c.title, v.title, v.published_at, v.duration_s from videos v "
         "left join channels c using(channel_id) where v.video_id in (%s)" % ",".join("?" * len(vids)))
    with open(R / "videos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "channel", "title", "published_at", "duration_s", "url", "licence_tier"])
        for vid, ch, title, pub, dur in sorted(con.execute(q, vids).fetchall()):
            w.writerow([vid, ch, title, pub, dur, f"https://www.youtube.com/watch?v={vid}", "C"])

    # ---- excerpts: rttm, words, turns, overlap, manifest
    words_by_vid = {}
    manifest, splits = [], defaultdict(list)
    for eid, vid, s0, e0, nspk, ov, split, tier, ch in ex:
        segs = [(max(a, s0) - s0, min(b, e0) - s0, k) for a, b, k in read_rttm(C / "machine_rttm" / f"{vid}.rttm")
                if b > s0 and a < e0]
        with open(R / "excerpts" / "rttm" / f"{eid}.rttm", "w", encoding="utf-8", newline="\n") as f:
            for a, b, k in sorted(segs):
                f.write(f"SPEAKER {eid} 1 {a:.3f} {b - a:.3f} <NA> <NA> {k} <NA> <NA>\n")
        with open(R / "excerpts" / "overlap" / f"{eid}.tsv", "w", encoding="utf-8", newline="\n") as f:
            f.write("start\tend\tmax_speakers\n")
            for a, b, m in overlap_intervals(segs):
                f.write(f"{a:.2f}\t{b:.2f}\t{m}\n")
        if vid not in words_by_vid:
            words_by_vid = {vid: defaultdict(list)}
            wf = C / "auto_transcripts" / f"{vid}_words.csv"
            if wf.exists():
                with open(wf, newline="", encoding="utf-8-sig") as f:
                    for r in csv.DictReader(f):
                        words_by_vid[vid][r["excerpt_id"]].append(r)
        with open(R / "excerpts" / "words" / f"{eid}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["start", "end", "word", "prob", "speaker", "start_in_video", "end_in_video"])
            for r in sorted(words_by_vid[vid].get(eid, []), key=lambda r: float(r["start"])):
                w.writerow([round(float(r["start"]) - s0, 2), round(float(r["end"]) - s0, 2), r["word"], r["prob"],
                            r["speaker"], r["start"], r["end"]])
        tsrc = C / "auto_transcripts" / "turns" / f"{eid}.txt"
        if tsrc.exists():
            shutil.copyfile(tsrc, R / "excerpts" / "turns" / f"{eid}.txt")
        b = bulk.get(eid, {})
        t = turns_idx.get(eid, {})
        manifest.append({
            "id": eid, "kind": "excerpt", "label_quality": "automatic", "video_id": vid, "channel": ch,
            "source_group": source_of(ch), "start": s0, "end": e0, "duration": round(e0 - s0, 2), "split": split,
            "licence_tier": tier, "overlap_frac": ov, "speech_frac": float(b.get("speech_frac") or 0),
            "n_speakers_hyp": nspk, "words": int(b.get("words") or 0), "mean_word_prob": float(b.get("mean_prob") or 0),
            "low_conf_turn_share": float(t.get("low_conf_share") or 0),
            "whisper_dropped_speech_s": round(drops.get(eid, 0.0), 1),
            "rttm": f"excerpts/rttm/{eid}.rttm", "words_file": f"excerpts/words/{eid}.csv",
            "turns_file": f"excerpts/turns/{eid}.txt", "overlap_file": f"excerpts/overlap/{eid}.tsv"})
        splits[split].append(eid)
        if source_of(ch) == "triple_trouble":
            splits["test_out_of_domain"].append(eid)
        elif split == "test":
            splits["test_verified_videos"].append(eid)

    # ---- test windows
    tw = R / "test_windows"
    for name in ("windows.csv", "assignments.csv", "sortformer_log.csv"):
        if (C / "test_set" / name).exists():
            shutil.copyfile(C / "test_set" / name, tw / name)
    n_py = copy_tree(C / "test_set" / "draft_rttm", tw / "pyannote_rttm", "*.rttm")
    n_sf = copy_tree(C / "test_set" / "sortformer_rttm", tw / "sortformer_rttm", "*.rttm")
    n_wh = copy_tree(C / "test_set" / "drafts", tw / "whisper_drafts")
    n_gold = copy_tree(C / "test_set" / "gold" / "rttm", tw / "gold_rttm", "*.rttm")
    n_gt = copy_tree(C / "test_set" / "gold" / "text", tw / "gold_text", "*.txt")
    copy_tree(C / "test_set" / "scores", tw / "scores", "*.csv")
    for w_ in windows:
        wid = w_["window_id"]
        manifest.append({
            "id": wid, "kind": "test_window",
            "label_quality": "verified" if (tw / "gold_rttm" / f"{wid}.rttm").exists() else "verification_pending",
            "video_id": w_["video_id"], "channel": w_["channel"], "source_group": source_of(w_["channel"]),
            "start": float(w_["start"]), "end": float(w_["end"]), "duration": float(w_["end"]) - float(w_["start"]),
            "split": "test_verified", "licence_tier": "C", "overlap_frac": float(w_["overlap_frac"]),
            "speech_frac": float(w_["speech_frac"]), "selection": w_["kind"],
            "whisper_dropped_speech_s": round(drops.get(wid, 0.0), 1),
            "rttm_pyannote": f"test_windows/pyannote_rttm/{wid}.rttm",
            "rttm_sortformer": f"test_windows/sortformer_rttm/{wid}.rttm",
            "whisper_draft": f"test_windows/whisper_drafts/{wid}.txt",
            "gold_rttm": f"test_windows/gold_rttm/{wid}.rttm" if n_gold else None,
            "gold_text": f"test_windows/gold_text/{wid}.txt" if n_gt else None})
    with open(R / "manifest.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for m in manifest:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    for name, ids in splits.items():
        (R / "splits" / f"{name}.txt").write_text("\n".join(sorted(ids)) + "\n", encoding="utf-8")
    (R / "splits" / "test_windows.txt").write_text("\n".join(sorted(w["window_id"] for w in windows)) + "\n",
                                                  encoding="utf-8")

    # ---- leakage, stats, docs, tools
    for src in (C / "reports" / "speaker_link_shortlist.csv", HERE / "speaker_link_review.csv"):
        if src.exists():
            shutil.copyfile(src, R / "leakage" / src.name)
    copy_tree(C / "reports" / "stats", R / "stats")
    shutil.copyfile(C / "reports" / "whisper_dropped_blocks.csv", R / "stats" / "whisper_dropped_blocks.csv") \
        if dfile.exists() else None
    repo = HERE.parent
    for src, dst in ((repo / "docs" / "preprocessing_rules.md", "docs"), (repo / "docs" / "datasheet.md", "docs"), (HERE / "config" / "preprocessing.json", "docs"),
                     (HERE / "score.py", "tools"), (HERE / "urdu_text.py", "tools"),
                     (HERE / "download_audio.py", "tools")):
        if src.exists():
            shutil.copyfile(src, R / dst / src.name)
    if (HERE / "release_README.md").exists():
        shutil.copyfile(HERE / "release_README.md", R / "README.md")

    # ---- checksums
    lines = []
    for f in sorted(p for p in R.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt"):
        lines.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(R).as_posix()}")
    (R / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    size = sum(p.stat().st_size for p in R.rglob("*") if p.is_file())
    print(f"release -> {R}")
    print(f"  {len(ex)} excerpts, {len(windows)} test windows, {len(vids)} source videos; {len(lines)} files, "
          f"{size / 1e6:.1f} MB; no audio")
    print("  splits: " + ", ".join(f"{k} {len(v)}" for k, v in sorted(splits.items())))
    print(f"  test windows: pyannote {n_py}, sortformer {n_sf}, whisper drafts {n_wh // 2 if n_wh > 54 else n_wh}, "
          f"gold rttm {n_gold}, gold text {n_gt}")


if __name__ == "__main__":
    main()
