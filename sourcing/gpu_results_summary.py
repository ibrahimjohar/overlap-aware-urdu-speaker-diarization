"""
gpu_results_summary.py - summary tables for the two GPU jobs of 4 Dec 2026 (run_gpu_jobs.ps1). CPU only.
Reads only. Works on partial results (both jobs are resumable).

  Gap fill:   how many of the skipped Whisper blocks came back with words, how many words, confidence,
              per source.
  Sortformer: per source, Sortformer vs pyannote speaker counts and speech / overlap amounts on the same
              excerpts (descriptive only; Sortformer finds at most 4 speakers). No accuracy claim: neither
              system is gold.

Reads  auto_transcripts_gapfill\\gapfill_index.csv, sortformer_excerpts_rttm\\*.rttm,
       reports\\stats\\excerpt_variables.csv (overlap_types.py), provenance.sqlite (read only)
Writes reports\\stats\\table_gapfill.csv, table_sortformer_excerpts.csv

Usage (from sourcing): python gpu_results_summary.py
"""
import argparse
import csv
import sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from corpus_stats import CORPUS, SOURCES, source_of, write
from overlap_types import read_rttm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(CORPUS))
    a = ap.parse_args()
    C = Path(a.corpus)
    out = C / "reports" / "stats"
    con = sqlite3.connect(f"file:{(C / 'provenance.sqlite').as_posix()}?mode=ro", uri=True)
    chan = dict(con.execute("select v.video_id, c.title from videos v join channels c on v.channel_id=c.channel_id"))

    gi = C / "auto_transcripts_gapfill" / "gapfill_index.csv"
    if gi.exists():
        with open(gi, encoding="utf-8-sig") as f:
            g = [r for r in csv.DictReader(f) if r["status"] == "ok"]
        rows = []
        for s in SOURCES + ("All",):
            q = [r for r in g if s == "All" or source_of(chan.get(r["video_id"], "")) == s]
            if not q:
                continue
            w = sum(int(r["words"]) for r in q)
            probs = [float(r["mean_prob"]) for r in q if r["mean_prob"]]
            rows.append([s, len(q), sum(1 for r in q if int(r["words"]) > 0),
                         round(sum(float(r["gap_end_s"]) - float(r["gap_start_s"]) for r in q) / 60, 1),
                         round(sum(float(r["machine_speech_s"]) for r in q) / 60, 1), w,
                         round(mean(probs), 3) if probs else ""])
        write(out / "table_gapfill.csv", ["source", "gaps_done", "gaps_with_words", "gap_minutes",
                                          "machine_speech_minutes", "words_recovered", "mean_word_prob"], rows)
        for r in rows:
            print("gapfill", r)

    sd = C / "sortformer_excerpts_rttm"
    with open(out / "excerpt_variables.csv", encoding="utf-8-sig") as f:
        ev = {r["excerpt_id"]: r for r in csv.DictReader(f)}
    agg = defaultdict(list)
    for p in sorted(sd.glob("*.rttm")) if sd.exists() else []:
        e = p.stem
        if e not in ev:
            continue
        r = ev[e]
        segs = read_rttm(p)
        s0 = float(e.rsplit("_", 1)[1])
        cnt = np.zeros(30000, np.int16)
        for k in segs:
            for x, y in segs[k]:
                cnt[max(0, int((x - s0) * 100)):max(0, int((y - s0) * 100))] += 1
        sp = (cnt > 0).sum() / 100
        ov = (cnt > 1).sum() / 100
        agg[r["source"]].append((int(r["n_speakers"]), len(segs), float(r["speech_s"]), sp,
                                 float(r["overlap_frac"]), ov / sp if sp else 0.0))
    rows = []
    for s in SOURCES + ("All",):
        q = [x for k, v in agg.items() for x in v if s == "All" or k == s]
        if not q:
            continue
        rows.append([s, len(q), round(mean(x[0] for x in q), 1), round(mean(x[1] for x in q), 1),
                     round(mean(x[2] for x in q), 1), round(mean(x[3] for x in q), 1),
                     round(mean(x[4] for x in q), 3), round(mean(x[5] for x in q), 3)])
    write(out / "table_sortformer_excerpts.csv",
          ["source", "excerpts", "speakers_pyannote", "speakers_sortformer", "speech_s_pyannote", "speech_s_sortformer",
           "overlap_frac_pyannote", "overlap_frac_sortformer"], rows)
    for r in rows:
        print("sortformer", r)


if __name__ == "__main__":
    main()
