"""
import_bulk_excerpts.py - register the bulk-transcribed 5-minute chunks as rows in the
`excerpts` table of provenance.sqlite, so that s09 (splits), s10 (speaker link) and
s11 (package) work on exactly the excerpts that have machine speaker labels and transcripts.

Usage (from the sourcing folder, venv active)
  python import_bulk_excerpts.py --dry-run     show what would be inserted, change nothing
  python import_bulk_excerpts.py               back up the database, then insert

Notes
  - Source of truth: auto_transcripts\\bulk_index.csv (status ok) plus machine_rttm\\<video>.rttm.
  - tier is set to 'C' (reference only) for every row, because the triage table is empty and no
    licence has been verified yet. Raise a tier later only after licence evidence is checked.
  - split is left empty (NULL); s09 fills it.
  - Safe to run twice: excerpts that already exist are skipped.
"""

import argparse
import csv
import shutil
from datetime import UTC, datetime
from pathlib import Path

from common import db

CORPUS = Path(r"D:\Overlap-Urdu FYP - Development\FYP-data\main\corpus")


def read_rttm(path):
    segs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) >= 8 and p[0] == "SPEAKER":
                s = float(p[3])
                segs.append((s, s + float(p[4]), p[7]))
    return segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    corpus = Path(args.corpus)

    with open(
        corpus / "auto_transcripts" / "bulk_index.csv", newline="", encoding="utf-8-sig"
    ) as f:
        rows = [r for r in csv.DictReader(f) if r.get("status") == "ok"]
    print(f"bulk_index.csv: {len(rows)} finished excerpts")

    con = db()
    existing = {r[0] for r in con.execute("select excerpt_id from excerpts")}
    chan = {r[0]: r[1] for r in con.execute("select video_id, channel_id from videos")}
    titles = {r[0]: r[1] for r in con.execute("select channel_id, title from channels")}
    rttm_cache = {}
    new, missing = [], []
    for r in rows:
        eid, vid = r["excerpt_id"], r["video_id"]
        if eid in existing:
            continue
        if vid not in chan:
            missing.append(eid)
            continue
        if vid not in rttm_cache:
            rttm_cache[vid] = read_rttm(corpus / "machine_rttm" / f"{vid}.rttm")
        s0, e0 = float(r["start"]), float(r["end"])
        spk = {k for a, b, k in rttm_cache[vid] if b > s0 and a < e0}
        new.append(
            (
                eid,
                vid,
                chan[vid],
                s0,
                e0,
                len(spk),
                float(r["overlap_frac"]),
                float(r["overlap_frac"]),
                "C",
            )
        )

    print(
        f"already in table: {len(rows) - len(new) - len(missing)}   to insert: {len(new)}   "
        f"video not in database: {len(missing)}"
    )
    per = {}
    for t in new:
        h = per.setdefault(titles.get(t[2], t[2]), [0, 0.0])
        h[0] += 1
        h[1] += (t[4] - t[3]) / 3600
    for name, (n, h) in sorted(per.items(), key=lambda x: -x[1][1])[:15]:
        print(f"  {name[:34]:34s} {n:4d} excerpts {h:6.2f} h")
    if args.dry_run or not new:
        return

    dbfile = con.execute("pragma database_list").fetchone()[2]
    backup = dbfile + ".bak_before_bulk_import"
    if not Path(backup).exists():
        shutil.copyfile(dbfile, backup)
        print("backup written:", backup)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    con.executemany(
        "insert into excerpts (excerpt_id, video_id, channel_id, start_s, end_s, n_speakers_hyp, "
        "overlap_ratio_hyp, score, tier, split, created_at) values (?,?,?,?,?,?,?,?,?,NULL,?)",
        [t + (now,) for t in new],
    )
    con.execute(
        "insert into events (ts, actor, entity, entity_id, action, detail) values (?,?,?,?,?,?)",
        (
            now,
            "import_bulk_excerpts",
            "excerpts",
            "bulk",
            "insert",
            f"{len(new)} excerpts, tier C",
        ),
    )
    con.commit()
    n = con.execute(
        "select count(*), round(sum(end_s-start_s)/3600.0,1) from excerpts"
    ).fetchone()
    print(f"inserted {len(new)}. excerpts table now: {n[0]} rows, {n[1]} h")


if __name__ == "__main__":
    main()
