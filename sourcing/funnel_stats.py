"""
funnel_stats.py - the sourcing funnel for the report and slides: how many videos survived each stage,
and why videos were rejected. CPU only. Reads the database read-only; writes nothing else.

Reads  provenance.sqlite (read only), auto_transcripts\\bulk_index.csv, test_set\\windows.csv
Writes reports\\stats\\table_funnel.csv, table_rejection_reasons.csv, fig4_funnel.png

Usage (from sourcing): python funnel_stats.py
"""
import argparse
import csv
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from corpus_stats import CORPUS, INK, INK2, write, style  # noqa: E402

BAR = "#257de0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(CORPUS))
    a = ap.parse_args()
    C = Path(a.corpus)
    out = C / "reports" / "stats"
    out.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(f"file:{(C / 'provenance.sqlite').as_posix()}?mode=ro", uri=True)
    q = lambda s: con.execute(s).fetchall()  # noqa: E731

    discovered = q("select count(*) from videos")[0][0]
    meta = dict(q("select meta_status, count(*) from videos group by meta_status"))
    passed_h = q("select round(sum(duration_s)/3600.0, 1) from videos where meta_status='pass'")[0][0]
    dl = dict(q("select status, count(*) from downloads group by status"))
    dl_h = q("select round(sum(duration_s)/3600.0, 1) from downloads where status='ok'")[0][0]
    full = q("select count(distinct video_id) from screening where stage='full'")[0][0]

    with open(C / "auto_transcripts" / "bulk_index.csv", encoding="utf-8-sig") as f:
        bulk = list(csv.DictReader(f))
    ex_h = round(sum(float(r["audio_sec"]) for r in bulk) / 3600, 1)
    ex_v = len({r["video_id"] for r in bulk})
    with open(C / "test_set" / "windows.csv", encoding="utf-8-sig") as f:
        win = list(csv.DictReader(f))

    stages = [
        ("Discovered (search + channel uploads)", discovered, None, "all candidate videos in the database"),
        ("Passed metadata screen", meta.get("pass", 0), passed_h,
         f"rejected {meta.get('reject', 0)}, deferred {meta.get('defer', 0)}, gone {meta.get('gone', 0)}"),
        ("Downloaded", dl.get("ok", 0), dl_h,
         f"failed {dl.get('failed', 0)}, blocked {dl.get('blocked', 0)}; chosen from the passed set by "
         "s05 priority (Creative Commons first, then longest, per-channel caps)"),
        ("Fully screened (speech, language, diarization)", full, None, "probe stage on all downloads, full stage on these"),
        ("Labelled 5-minute excerpts", len(bulk), ex_h, f"from {ex_v} videos; Whisper + pyannote labels"),
        ("Human-verified 1-minute test windows", len(win), round(len(win) / 60, 1),
         f"from {len({r['video_id'] for r in win})} videos"),
    ]
    write(out / "table_funnel.csv", ["stage", "count", "hours", "note"], stages)

    reasons = q("select meta_status, coalesce(meta_reason,''), count(*) from videos "
                "where meta_status in ('reject','defer','gone') group by 1, 2 order by 1, 3 desc")
    write(out / "table_rejection_reasons.csv", ["status", "reason", "videos"], reasons)

    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=200)
    labels = [s[0] for s in stages][::-1]
    vals = [s[1] for s in stages][::-1]
    ax.barh(labels, vals, color=BAR, height=0.6)
    ax.set_xscale("log")
    for i, (v, s) in enumerate(zip(vals, stages[::-1])):
        txt = f"{v:,}" + (f"  ({s[2]:,} h)" if s[2] is not None else "")
        ax.text(v * 1.08, i, txt, va="center", fontsize=8.5, color=INK)
    style(ax)
    ax.set_xlabel("videos / items (log scale)", color=INK2, fontsize=9)
    ax.set_xlim(1, discovered * 12)
    ax.set_title("Sourcing funnel: from YouTube candidates to verified test windows", color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(out / "fig4_funnel.png")
    for s in stages:
        print(s)
    print(reasons)


if __name__ == "__main__":
    main()
