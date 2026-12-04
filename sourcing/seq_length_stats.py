"""
seq_length_stats.py - sequence-length facts for the FYP-II attention vs state-space design. CPU only. Reads only.

For context lengths of 30 s, 60 s (verified window), 300 s (excerpt) and the full recording, per source:
  - frames at 10 ms (log-Mel), at 20 ms (WavLM-style) and after 4x subsampling (typical Conformer front end)
  - memory of ONE attention score matrix (one head, one layer, fp16) = L^2 x 2 bytes, at 4x subsampled length
  - how many distinct machine speakers a model must track inside a window of that length
    (windows on a 30 s grid inside every fully screened recording; speaker counted with >= 1 s speech)
Full-recording lengths come from downloads.duration_s.

Reads  provenance.sqlite (read only), machine_rttm\\*.rttm
Writes reports\\stats\\table_sequence_lengths.csv, table_speakers_by_context.csv

Usage (from sourcing): python seq_length_stats.py
"""
import argparse
import sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

from corpus_stats import CORPUS, SOURCES, source_of, write
from overlap_types import read_rttm

CONTEXTS = (30, 60, 300)


def frames(sec):
    l10 = int(sec * 100)
    sub = l10 // 4
    return l10, int(sec * 50), sub, round(sub * sub * 2 / 2**20, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--min-spk-s", type=float, default=1.0)
    a = ap.parse_args()
    C = Path(a.corpus)
    out = C / "reports" / "stats"
    con = sqlite3.connect(f"file:{(C / 'provenance.sqlite').as_posix()}?mode=ro", uri=True)
    rows = con.execute("select d.video_id, d.duration_s, c.title from downloads d join videos v on d.video_id=v.video_id "
                       "join channels c on v.channel_id=c.channel_id where d.status='ok'").fetchall()
    dur = defaultdict(list)
    for v, d, ch in rows:
        dur[source_of(ch)].append((v, d))

    tab = []
    for sec in CONTEXTS:
        tab.append(["fixed", f"{sec} s"] + list(frames(sec)))
    for src in SOURCES:
        ds = sorted(d for _, d in dur[src])
        for name, val in (("median", median(ds)), ("p90", ds[int(0.9 * (len(ds) - 1))]), ("max", ds[-1])):
            tab.append([src, f"full recording {name} ({val / 60:.0f} min)"] + list(frames(val)))
    write(out / "table_sequence_lengths.csv",
          ["source", "context", "frames_10ms", "frames_20ms", "frames_after_4x_subsampling", "attn_matrix_MB_per_head_layer_fp16"],
          tab)

    spk = []
    for src in SOURCES:
        per = defaultdict(list)
        for v, d in dur[src]:
            p = C / "machine_rttm" / f"{v}.rttm"
            if not p.exists():
                continue
            segs = read_rttm(p)
            names = sorted(segs)
            per["full"].append(sum(1 for k in names if sum(y - x for x, y in segs[k]) >= a.min_spk_s))
            for sec in CONTEXTS:
                for s in np.arange(120, max(d - 120 - sec, 120) + 1e-9, 30):
                    e = s + sec
                    n = sum(1 for k in names if sum(max(0, min(y, e) - max(x, s)) for x, y in segs[k]) >= a.min_spk_s)
                    if n:
                        per[sec].append(n)
        for c in CONTEXTS + ("full",):
            xs = per[c]
            spk.append([src, f"{c} s" if c != "full" else "full recording", len(xs), round(mean(xs), 1), median(xs),
                        int(np.percentile(xs, 90)), max(xs)])
    write(out / "table_speakers_by_context.csv",
          ["source", "context", "windows", "speakers_mean", "speakers_median", "speakers_p90", "speakers_max"], spk)
    for r in tab + spk:
        print(r)


if __name__ == "__main__":
    main()
