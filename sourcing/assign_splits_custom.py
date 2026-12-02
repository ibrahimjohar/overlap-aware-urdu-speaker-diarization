"""
assign_splits_custom.py - train / dev / test assignment for the FYP-I dataset.

Rules (in this order)
  1. Triple Trouble Podcast: every excerpt -> test (out-of-domain test set).
  2. Any video that supplies a human-verified window (test_set\\windows.csv) -> test.
  3. Remaining Tamasha episodes: whole episodes, about 10% of Tamasha hours -> dev, rest -> train.
  4. Remaining channels: whole channels, about 10% of their hours -> dev, rest -> train.
     (A channel that has a verified video keeps its other videos out of dev.)
Limits to state in the report
  - Inside Tamasha the split is episode-disjoint, not speaker-disjoint (recurring cast).
  - A channel with a verified video can have excerpts in test and train. s10 checks voices.

Usage (from the sourcing folder, venv active)
  python assign_splits_custom.py --dry-run
  python assign_splits_custom.py            (backs up the database, then writes splits)
  python assign_splits_custom.py --force    (only to redo; overwrites existing splits)
"""
import argparse
import csv
import random
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from common import db

CORPUS = Path(r"D:\Overlap-Urdu FYP - Development\FYP-data\main\corpus")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--dev", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    con = db()
    rows = [dict(r) for r in con.execute(
        "select e.excerpt_id, e.video_id, e.channel_id, e.start_s, e.end_s, e.overlap_ratio_hyp, "
        "e.split, c.title as channel from excerpts e left join channels c using(channel_id)")]
    if not rows:
        raise SystemExit("excerpts table is empty: run import_bulk_excerpts.py first")
    if any(r["split"] for r in rows) and not args.force:
        raise SystemExit("some excerpts already have a split. Use --force to overwrite.")

    verified = set()
    wfile = Path(args.corpus) / "test_set" / "windows.csv"
    with open(wfile, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            verified.add(r["video_id"])

    rng = random.Random(args.seed)
    hrs = lambda rs: sum(r["end_s"] - r["start_s"] for r in rs) / 3600
    for r in rows:
        r["new"] = None
        name = (r["channel"] or "").lower()
        r["kind"] = "triple" if "triple trouble" in name else ("tamasha" if name.strip() == "tamasha" else "other")

    for r in rows:                                   # rules 1 and 2
        if r["kind"] == "triple" or r["video_id"] in verified:
            r["new"] = "test"

    def pick_dev(units, target):                     # units: list of (key, hours); whole units only
        units = units[:]
        rng.shuffle(units)
        got, chosen = 0.0, set()
        for key, h in units:
            if got >= target:
                break
            if got + h <= target * 1.5 or not chosen:
                chosen.add(key)
                got += h
        return chosen

    tam = [r for r in rows if r["kind"] == "tamasha" and r["new"] is None]      # rule 3
    byvid = defaultdict(list)
    for r in tam:
        byvid[r["video_id"]].append(r)
    dev_v = pick_dev([(v, hrs(rs)) for v, rs in byvid.items()], args.dev * hrs(tam))
    for r in tam:
        r["new"] = "dev" if r["video_id"] in dev_v else "train"

    oth = [r for r in rows if r["kind"] == "other" and r["new"] is None]        # rule 4
    test_ch = {r["channel_id"] for r in rows if r["new"] == "test"}
    bych = defaultdict(list)
    for r in oth:
        bych[r["channel_id"]].append(r)
    cand = [(c, hrs(rs)) for c, rs in bych.items() if c not in test_ch]
    dev_c = pick_dev(cand, args.dev * hrs(oth))
    for r in oth:
        r["new"] = "dev" if r["channel_id"] in dev_c else "train"

    print(f"{'split':6s} {'excerpts':>8s} {'hours':>7s} {'videos':>7s} {'channels':>9s} {'mean overlap':>13s}")
    for s in ("train", "dev", "test"):
        rs = [r for r in rows if r["new"] == s]
        mo = sum(r["overlap_ratio_hyp"] or 0 for r in rs) / len(rs) if rs else 0
        print(f"{s:6s} {len(rs):8d} {hrs(rs):7.2f} {len({r['video_id'] for r in rs}):7d} "
              f"{len({r['channel_id'] for r in rs}):9d} {mo:13.2f}")
    print("\nBy source and split (hours):")
    for k in ("triple", "tamasha", "other"):
        print(f"  {k:8s} " + "  ".join(f"{s} {hrs([r for r in rows if r['kind'] == k and r['new'] == s]):5.2f}"
                                         for s in ("train", "dev", "test")))
    span = defaultdict(set)
    for r in rows:
        span[r["channel_id"]].add(r["new"])
    multi = [c for c, s in span.items() if len(s) > 1]
    print(f"\nchannels with excerpts in more than one split: {len(multi)} "
          f"(expected: Tamasha, plus channels that supplied a verified video)")
    bad = [r["excerpt_id"] for r in rows if r["video_id"] in verified and r["new"] != "test"]
    print("verified-window videos outside test:", len(bad), "(must be 0)")
    if args.dry_run:
        return
    if bad:
        raise SystemExit("leakage check failed; nothing written")

    dbfile = con.execute("pragma database_list").fetchone()[2]
    backup = dbfile + ".bak_before_splits"
    if not Path(backup).exists():
        shutil.copyfile(dbfile, backup)
        print("backup written:", backup)
    con.executemany("update excerpts set split=? where excerpt_id=?", [(r["new"], r["excerpt_id"]) for r in rows])
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    con.execute("insert into events (ts, actor, entity, entity_id, action, detail) values (?,?,?,?,?,?)",
                (now, "assign_splits_custom", "excerpts", "all", "split", f"{len(rows)} excerpts, seed {args.seed}"))
    con.commit()
    print("splits written.")


if __name__ == "__main__":
    main()
