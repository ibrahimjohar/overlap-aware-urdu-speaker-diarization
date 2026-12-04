"""
balance_report.py - the Tamasha imbalance at three stages: collected corpus, labelled excerpts, train split.
CPU only. Reads only. Run overlap_types.py first (it writes excerpt_variables.csv).

Overlap is MACHINE-ESTIMATED and measured from the RTTM at every stage:
  collected corpus  overlap_h_rttm column of the newest reports\\categories_*.csv (whole videos)
  excerpts, train   overlap_s column of reports\\stats\\excerpt_variables.csv (inside each 5-minute excerpt)

Reads  reports\\categories_<newest>.csv, reports\\stats\\excerpt_variables.csv
Writes reports\\stats\\table_balance_stages.csv, fig5_tamasha_stages.png

Usage (from sourcing): python balance_report.py
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from corpus_stats import CORPUS, SOURCES, COLOR, INK, INK2, source_of, write, style, fnum  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(CORPUS))
    a = ap.parse_args()
    C = Path(a.corpus)
    out = C / "reports" / "stats"
    cat = sorted((C / "reports").glob("categories_*.csv"))[-1]
    with open(cat, encoding="utf-8-sig") as f:
        vids = list(csv.DictReader(f))
    with open(out / "excerpt_variables.csv", encoding="utf-8-sig") as f:
        exs = list(csv.DictReader(f))

    stages = {}
    agg = defaultdict(lambda: [0.0, 0.0, set(), set()])
    for r in vids:
        g = agg[source_of(r["channel"])]
        g[0] += fnum(r["hours"])
        g[1] += fnum(r["overlap_h_rttm"])
        g[2].add(r["video_id"])
        g[3].add(r["channel"])
    stages["1 collected corpus"] = agg
    for name, keep in (("2 labelled excerpts", lambda r: True), ("3 train split", lambda r: r["split"] == "train")):
        agg = defaultdict(lambda: [0.0, 0.0, set(), set()])
        for r in exs:
            if keep(r):
                g = agg[r["source"]]
                g[0] += 300 / 3600
                g[1] += fnum(r["overlap_s"]) / 3600
                g[2].add(r["video_id"])
                g[3].add(r["channel"])
        stages[name] = agg

    rows = []
    for st, agg in stages.items():
        H = sum(g[0] for g in agg.values())
        O = sum(g[1] for g in agg.values())
        for s in SOURCES:
            g = agg.get(s, [0, 0, set(), set()])
            rows.append([st, s, round(g[0], 2), round(100 * g[0] / H, 1), round(g[1], 2), round(100 * g[1] / O, 1),
                         len(g[2]), len(g[3])])
        rows.append([st, "All", round(H, 2), 100.0, round(O, 2), 100.0, sum(len(g[2]) for g in agg.values()),
                     len(set().union(*[g[3] for g in agg.values()]))])
    write(out / "table_balance_stages.csv",
          ["stage", "source", "hours", "pct_hours", "overlap_h_machine", "pct_overlap", "videos", "channels"], rows)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), dpi=200, sharey=True)
    names = list(stages)
    for ax, col, title in ((axes[0], 3, "share of hours"), (axes[1], 5, "share of machine-estimated overlap")):
        left = [0.0] * len(names)
        for s in SOURCES:
            w = [next(r[col] for r in rows if r[0] == n and r[1] == s) for n in names]
            ax.barh([n[2:] for n in names], w, left=left, color=COLOR[s], label=s, height=0.55)
            for i, (l, x) in enumerate(zip(left, w)):
                if x >= 7:
                    ax.text(l + x / 2, i, f"{x:.0f}%", ha="center", va="center", fontsize=8,
                            color="white" if s != "Triple Trouble" else INK)
            left = [l + x for l, x in zip(left, w)]
        style(ax)
        ax.set_xlim(0, 100)
        ax.set_title(title, fontsize=9, color=INK2, loc="left")
    axes[0].invert_yaxis()
    axes[0].legend(ncol=3, fontsize=8, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.1))
    fig.suptitle("Tamasha share at each stage", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig5_tamasha_stages.png")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
