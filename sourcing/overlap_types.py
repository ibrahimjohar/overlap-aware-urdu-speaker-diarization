"""
overlap_types.py - overlap types, turn-taking and per-excerpt variables from the machine speaker timelines
(pyannote community-1 RTTM). CPU only. Reads only. All results are MACHINE-ESTIMATED until checked on gold.

For every labelled excerpt (auto_transcripts\\bulk_index.csv) it builds a 10 ms activity grid per speaker,
finds overlap sections (2 or more speakers active) and classifies each section. Types (mutually exclusive,
checked in this order; thresholds are arguments and are reported with the results):
  multi_party     3 or more speakers active at some point in the section
  backchannel     the later speaker ("newcomer") stops first and its segment lasts <= --bc-max s
  sustained       the overlap lasts >= --sustained-min s (both keep talking)
  transition      the earlier speaker ("incumbent") stops first and the overlap is shorter than
                  --transition-max s: a smooth hand-over at a turn change (or diarizer boundary jitter)
  takeover        the incumbent stops first after a longer overlap: an interruption that takes the turn
  yielded         the newcomer stops first after a segment longer than --bc-max s: a failed interruption
Turns: a speaker's segments joined across gaps <= --turn-gap s. A speaker change is a turn start by a
different speaker than the previous turn start.

Reads  auto_transcripts\\bulk_index.csv, machine_rttm\\<video_id>.rttm, provenance.sqlite (read only)
Writes reports\\stats\\excerpt_variables.csv     one row per excerpt, measured variables only
       reports\\stats\\table_overlap_types.csv    per source: sections, seconds, shares per type
       reports\\stats\\table_turn_taking.csv      per source: speakers, changes per minute, turn length
       reports\\stats\\fig6_overlap_types.png

Usage (from sourcing): python overlap_types.py
"""
import argparse
import csv
import sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from corpus_stats import CORPUS, SOURCES, COLOR, INK, INK2, source_of, write, style  # noqa: E402

FPS = 100  # 10 ms frames
TYPES = ("backchannel", "transition", "takeover", "yielded", "sustained", "multi_party")
TYPE_COLOR = {"backchannel": "#9bc5f2", "transition": "#c9c9c9", "takeover": "#257de0", "yielded": "#f9b98f",
              "sustained": "#f47230", "multi_party": "#7a3fb0"}


def read_rttm(path):
    segs = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) >= 8 and p[0] == "SPEAKER":
                a = float(p[3])
                segs[p[7]].append((a, a + float(p[4])))
    return segs


def merge(iv, gap):
    out = []
    for a, b in sorted(iv):
        if out and a - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def runs(mask):
    """Start/end frame pairs of True runs."""
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def analyse(segs, s, e, a):
    n = int(round((e - s) * FPS))
    spk = sorted(segs)
    act = np.zeros((len(spk), n), dtype=bool)
    segmap = {}
    for i, k in enumerate(spk):
        m = merge([(max(x, s), min(y, e)) for x, y in segs[k] if y > s and x < e], 0.0)
        segmap[k] = m
        for x, y in m:
            act[i, int((x - s) * FPS):int((y - s) * FPS)] = True
    cnt = act.sum(0)
    speech = (cnt > 0).sum() / FPS
    ov = (cnt > 1).sum() / FPS
    types = {t: [0, 0.0] for t in TYPES}

    def seg_at(k, f):
        t = s + f / FPS
        for x, y in segmap[k]:
            if x - 1e-6 <= t < y + 1e-6:
                return x, y
        return None

    for fa, fb in runs(cnt > 1):
        dur = (fb - fa) / FPS
        idx = np.flatnonzero(act[:, fa:fb].any(1))
        if cnt[fa:fb].max() >= 3:
            t = "multi_party"
        else:
            ks = [spk[i] for i in idx][:2]
            sg = {k: seg_at(k, fa) for k in ks}
            if any(v is None for v in sg.values()):
                t = "sustained" if dur >= a.sustained_min else ("transition" if dur < a.transition_max else "takeover")
            else:
                inc, new = sorted(ks, key=lambda k: (sg[k][0], k))
                new_stops_first = sg[new][1] <= sg[inc][1]
                if new_stops_first and sg[new][1] - sg[new][0] <= a.bc_max:
                    t = "backchannel"
                elif dur >= a.sustained_min:
                    t = "sustained"
                elif not new_stops_first:
                    t = "transition" if dur < a.transition_max else "takeover"
                else:
                    t = "yielded"
        types[t][0] += 1
        types[t][1] += dur
    # turns and speaker changes
    turns = sorted((x, y, k) for k in spk for x, y in merge(segmap[k], a.turn_gap))
    changes = sum(1 for p, c in zip(turns, turns[1:]) if c[2] != p[2])
    n_spk = sum(1 for k in spk if sum(y - x for x, y in segmap[k]) >= a.min_spk_s)
    return {
        "speech_s": round(speech, 2), "overlap_s": round(ov, 2),
        "overlap_frac": round(ov / speech, 4) if speech else 0.0,
        "max_simultaneous": int(cnt.max()) if n else 0, "n_speakers": n_spk,
        "turns": len(turns), "changes_per_min_speech": round(60 * changes / speech, 2) if speech else 0.0,
        "mean_turn_s": round(mean(y - x for x, y, _ in turns), 2) if turns else 0.0,
        "types": types,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--bc-max", type=float, default=1.0, help="max newcomer segment length for a backchannel (s)")
    ap.add_argument("--sustained-min", type=float, default=2.0, help="min overlap length for sustained (s)")
    ap.add_argument("--transition-max", type=float, default=0.5, help="overlap shorter than this at a turn change is a transition (s)")
    ap.add_argument("--turn-gap", type=float, default=0.5, help="join a speaker's segments across gaps up to this (s)")
    ap.add_argument("--min-spk-s", type=float, default=1.0, help="count a speaker only with at least this much speech (s)")
    a = ap.parse_args()
    C = Path(a.corpus)
    out = C / "reports" / "stats"
    out.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(f"file:{(C / 'provenance.sqlite').as_posix()}?mode=ro", uri=True)
    chan = dict(con.execute("select v.video_id, c.title from videos v join channels c on v.channel_id=c.channel_id"))
    split = dict(con.execute("select excerpt_id, split from excerpts"))
    with open(C / "auto_transcripts" / "bulk_index.csv", encoding="utf-8-sig") as f:
        bulk = list(csv.DictReader(f))

    rows, cache = [], {}
    for r in bulk:
        v = r["video_id"]
        if v not in cache:
            p = C / "machine_rttm" / f"{v}.rttm"
            cache = {v: read_rttm(p) if p.exists() else {}}
        m = analyse(cache[v], float(r["start"]), float(r["end"]), a)
        src = source_of(chan.get(v, ""))
        rows.append((r["excerpt_id"], v, src, chan.get(v, ""), split.get(r["excerpt_id"], ""), m))

    head = ["excerpt_id", "video_id", "source", "channel", "split", "speech_s", "overlap_s", "overlap_frac",
            "max_simultaneous", "n_speakers", "turns", "changes_per_min_speech", "mean_turn_s"]
    head += [f"{t}_{x}" for t in TYPES for x in ("n", "s")]
    keys = head[5:13]
    write(out / "excerpt_variables.csv", head,
          [[e, v, s, c, sp] + [m[k] for k in keys] + [x for t in TYPES for x in (m["types"][t][0], round(m["types"][t][1], 2))]
           for e, v, s, c, sp, m in rows])

    typ, turn = [], []
    shares = {}
    for src in SOURCES + ("All",):
        ms = [m for _, _, s, _, _, m in rows if src == "All" or s == src]
        if not ms:
            continue
        tot_n = sum(m["types"][t][0] for m in ms for t in TYPES)
        tot_s = sum(m["types"][t][1] for m in ms for t in TYPES)
        shares[src] = {}
        for t in TYPES:
            n_ = sum(m["types"][t][0] for m in ms)
            s_ = sum(m["types"][t][1] for m in ms)
            shares[src][t] = s_ / tot_s if tot_s else 0
            typ.append([src, t, n_, round(s_ / 60, 1), round(100 * n_ / tot_n, 1) if tot_n else 0,
                        round(100 * s_ / tot_s, 1) if tot_s else 0, round(s_ / len(ms), 1)])
        turn.append([src, len(ms), round(mean(m["n_speakers"] for m in ms), 1), median(m["n_speakers"] for m in ms),
                     max(m["n_speakers"] for m in ms), round(mean(m["changes_per_min_speech"] for m in ms), 1),
                     round(median(m["changes_per_min_speech"] for m in ms), 1), round(mean(m["mean_turn_s"] for m in ms), 2),
                     round(sum(m["overlap_s"] for m in ms) / 3600, 2), round(mean(m["max_simultaneous"] for m in ms), 2)])
    write(out / "table_overlap_types.csv",
          ["source", "type", "sections", "minutes", "pct_of_sections", "pct_of_overlap_time", "seconds_per_excerpt"], typ)
    write(out / "table_turn_taking.csv",
          ["source", "excerpts", "speakers_mean", "speakers_median", "speakers_max", "changes_per_min_mean",
           "changes_per_min_median", "turn_s_mean", "overlap_h", "max_simultaneous_mean"], turn)

    fig, ax = plt.subplots(figsize=(8, 2.8), dpi=200)
    srcs = [s for s in SOURCES if s in shares]
    left = np.zeros(len(srcs))
    for t in TYPES:
        w = np.array([100 * shares[s][t] for s in srcs])
        ax.barh(srcs, w, left=left, color=TYPE_COLOR[t], label=t.replace("_", " "), height=0.55)
        for i, (l, x) in enumerate(zip(left, w)):
            if x >= 6:
                ax.text(l + x / 2, i, f"{x:.0f}%", ha="center", va="center", fontsize=8, color=INK)
        left += w
    style(ax)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of machine-estimated overlap time (%)", color=INK2, fontsize=9)
    ax.legend(ncol=6, fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.text(0.01, 0.01, f"Thresholds: backchannel <= {a.bc_max}s, transition < {a.transition_max}s, sustained >= {a.sustained_min}s. "
             "Machine labels (pyannote community-1), not human-verified.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "fig6_overlap_types.png")
    for r in typ:
        print(r)
    for r in turn:
        print(r)


if __name__ == "__main__":
    main()
