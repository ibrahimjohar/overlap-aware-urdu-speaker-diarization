"""
assign_splits_v2.py - split version 2: Tamasha split by SEASON, Triple Trouble episodes without verified
windows moved to train. CPU only. Does NOT change provenance.sqlite or release v0.1: it writes new files
next to them, so v1 and v2 can be compared and v2 can be dropped.

Rules (in order; the first that applies wins):
  1. Every video that supplies a human-verified test window -> test           (unchanged from v1)
  2. Tamasha Season 1 -> test. Tamasha Seasons 2 and 3 -> train, except about --dev-share of their hours
     as whole episodes -> dev (seed --seed). Reason: voices recur within a season, rarely across seasons
     (speaker check below), so a season split is close to speaker-disjoint; Season 1 also holds 13 of the
     19 Tamasha window episodes.
  3. Triple Trouble episodes without a verified window -> train (v1 had all of Triple Trouble in test).
  4. Other channels -> keep the v1 channel-level assignment.
Leakage checks written with the result:
  - verified-window videos outside test (must be 0)
  - voice matches between Tamasha seasons and across splits, from speaker_embeddings (cosine >= thresholds)
    NOTE: the embedding thresholds are not calibrated by listening yet; treat as indicative.

Reads  reports\\stats\\excerpt_variables.csv (run overlap_types.py first), provenance.sqlite (read only),
       test_set\\windows.csv, speaker_embeddings\\*.npz
Writes splits_v2\\splits_v2.csv, splits_v2\\{train,dev,test}.txt, splits_v2\\table_splits_v2.csv,
       splits_v2\\leakage_v2.csv, splits_v2\\README.txt

Usage (from sourcing): python assign_splits_v2.py
"""
import argparse
import csv
import random
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np

from corpus_stats import CORPUS, SOURCES, write

THRESHOLDS = (0.6, 0.7, 0.8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--dev-share", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--test-season", default="1")
    a = ap.parse_args()
    C = Path(a.corpus)
    out = C / "splits_v2"
    out.mkdir(exist_ok=True)
    con = sqlite3.connect(f"file:{(C / 'provenance.sqlite').as_posix()}?mode=ro", uri=True)
    title = dict(con.execute("select video_id, title from videos"))
    with open(C / "reports" / "stats" / "excerpt_variables.csv", encoding="utf-8-sig") as f:
        ex = list(csv.DictReader(f))
    with open(C / "test_set" / "windows.csv", encoding="utf-8-sig") as f:
        win = {r["video_id"] for r in csv.DictReader(f)}

    def season(v):
        m = re.search(r"Season\s*(\d+)", title.get(v, ""), re.I)
        return m.group(1) if m else ""

    split, reason = {}, {}
    for r in ex:
        e, v, s = r["excerpt_id"], r["video_id"], r["source"]
        if v in win:
            split[e], reason[e] = "test", "verified-window video"
        elif s == "Tamasha" and season(v) == a.test_season:
            split[e], reason[e] = "test", f"Tamasha season {a.test_season}"
        elif s == "Tamasha":
            split[e], reason[e] = "pool", f"Tamasha season {season(v) or '?'}"
        elif s == "Triple Trouble":
            split[e], reason[e] = "train", "Triple Trouble episode without verified window"
        else:
            split[e], reason[e] = r["split"], "other channel: v1 channel-level assignment"
    pool_h = defaultdict(float)
    for r in ex:
        if split[r["excerpt_id"]] == "pool":
            pool_h[r["video_id"]] += 300 / 3600
    eps = sorted(pool_h)
    random.Random(a.seed).shuffle(eps)
    dev, acc = set(), 0.0
    for v in eps:
        if acc >= a.dev_share * sum(pool_h.values()):
            break
        dev.add(v)
        acc += pool_h[v]
    for r in ex:
        e = r["excerpt_id"]
        if split[e] == "pool":
            split[e] = "dev" if r["video_id"] in dev else "train"
            reason[e] += ", dev episode" if split[e] == "dev" else ""

    write(out / "splits_v2.csv", ["excerpt_id", "video_id", "source", "channel", "season", "split_v1", "split_v2", "reason"],
          [[r["excerpt_id"], r["video_id"], r["source"], r["channel"], season(r["video_id"]) if r["source"] == "Tamasha" else "",
            r["split"], split[r["excerpt_id"]], reason[r["excerpt_id"]]] for r in ex])
    for sp in ("train", "dev", "test"):
        (out / f"{sp}.txt").write_text("\n".join(sorted(r["excerpt_id"] for r in ex if split[r["excerpt_id"]] == sp)) + "\n",
                                       encoding="utf-8")

    tab = []
    for sp in ("train", "dev", "test"):
        rs = [r for r in ex if split[r["excerpt_id"]] == sp]
        O = sum(float(r["overlap_s"]) for r in rs) / 3600
        for s in SOURCES + ("All",):
            q = [r for r in rs if s == "All" or r["source"] == s]
            if not q:
                continue
            o = sum(float(r["overlap_s"]) for r in q) / 3600
            tab.append([sp, s, len(q), round(len(q) * 300 / 3600, 2), round(o, 2), round(100 * o / O, 1) if O else 0,
                        len({r["video_id"] for r in q}), len({r["channel"] for r in q})])
    write(out / "table_splits_v2.csv",
          ["split", "source", "excerpts", "hours", "overlap_h_machine", "pct_of_split_overlap", "videos", "channels"], tab)

    # leakage checks
    leak = [["verified-window videos outside test", "", sum(1 for r in ex if r["video_id"] in win and split[r["excerpt_id"]] != "test")]]
    E, S, SP, V = [], [], [], []
    for r in ex:
        p = C / "speaker_embeddings" / f"{r['excerpt_id']}.npz"
        if r["source"] != "Tamasha" or not p.exists():
            continue
        z = np.load(p)
        for k in z.files:
            x = z[k].astype(np.float64)
            E.append(x / np.linalg.norm(x))
            S.append(season(r["video_id"]))
            SP.append(split[r["excerpt_id"]])
            V.append(r["video_id"])
    if E:
        E, S, SP, V = np.array(E), np.array(S), np.array(SP), np.array(V)
        sim = E @ E.T
        for th in THRESHOLDS:
            for s in sorted(set(S)):
                idx = np.flatnonzero(S == s)
                same = np.mean([(sim[i][(S == s) & (V != V[i])] >= th).any() for i in idx])
                cross = np.mean([(sim[i][S != s] >= th).any() for i in idx])
                leak.append([f"Tamasha season {s}: share of speakers with a match in another episode of the SAME season", th, round(same, 3)])
                leak.append([f"Tamasha season {s}: share of speakers with a match in ANOTHER season", th, round(cross, 3)])
            for sp in ("dev", "test"):
                idx = np.flatnonzero(SP == sp)
                if len(idx):
                    leak.append([f"Tamasha {sp} speakers with a match in Tamasha train", th,
                                 round(np.mean([(sim[i][SP == "train"] >= th).any() for i in idx]), 3)])
    write(out / "leakage_v2.csv", ["check", "cosine_threshold", "value"], leak)
    (out / "README.txt").write_text(
        "Split version 2 (made by sourcing/assign_splits_v2.py). Version 1 stays in provenance.sqlite and release v0.1.\n"
        "Rules and leakage checks: see the script docstring, table_splits_v2.csv and leakage_v2.csv.\n"
        "Overlap is machine-estimated (pyannote community-1). Voice-match thresholds are not calibrated by listening.\n",
        encoding="utf-8")
    for r in tab + leak:
        print(r)


if __name__ == "__main__":
    main()
