"""
corpus_stats.py - statistics tables and figures for the report, datasheet and slides. CPU only.

Reads  reports\\categories_<newest>.csv, auto_transcripts\\bulk_index.csv, provenance.sqlite (read only),
       screening speaker counts, reports\\whisper_dropped_blocks.csv (if present)
Writes reports\\stats\\*.csv and reports\\stats\\fig*.png

Usage (from sourcing): python corpus_stats.py
"""
import argparse
import csv
import sqlite3
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CORPUS = Path(r"D:\Overlap-Urdu FYP - Development\FYP-data\main\corpus")
SOURCES = ("Tamasha", "Triple Trouble", "Other")
COLOR = {"Tamasha": "#257de0", "Triple Trouble": "#f47230", "Other": "#00b894"}  # validated categorical slots 1-3
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BINS = ((0.0, 0.10, "0-10%"), (0.10, 0.30, "10-30%"), (0.30, 0.60, "30-60%"), (0.60, 1.01, ">60%"))


def source_of(channel):
    c = (channel or "").strip().lower()
    return "Triple Trouble" if "triple trouble" in c else ("Tamasha" if c == "tamasha" else "Other")


def fnum(x, default=0.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def write(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(CORPUS))
    a = ap.parse_args()
    C = Path(a.corpus)
    out = C / "reports" / "stats"
    out.mkdir(parents=True, exist_ok=True)

    cat_file = sorted((C / "reports").glob("categories_*.csv"))[-1]
    with open(cat_file, newline="", encoding="utf-8-sig") as f:
        cats = list(csv.DictReader(f))
    with open(C / "auto_transcripts" / "bulk_index.csv", newline="", encoding="utf-8-sig") as f:
        bulk = {r["excerpt_id"]: r for r in csv.DictReader(f) if r.get("status") == "ok"}
    con = sqlite3.connect(f"file:{C / 'provenance.sqlite'}?mode=ro", uri=True)
    ex = con.execute("select e.excerpt_id, e.video_id, e.start_s, e.end_s, e.overlap_ratio_hyp, e.split, "
                     "c.title from excerpts e left join channels c using(channel_id)").fetchall()
    nspk = dict(con.execute("select video_id, n_speakers from screening where stage='full'").fetchall())

    # ---- table 1: per channel (whole corpus + labelled excerpts + splits)
    ch = defaultdict(lambda: {"videos": 0, "hours": 0.0, "ov_h": 0.0, "ex": 0, "ex_h": 0.0,
                              "train": 0.0, "dev": 0.0, "test": 0.0})
    for r in cats:
        d = ch[r["channel"]]
        d["videos"] += 1
        d["hours"] += fnum(r["hours"])
        d["ov_h"] += fnum(r["overlap_h_rttm"])
    for eid, vid, s, e, ov, split, title in ex:
        d = ch[title]
        d["ex"] += 1
        d["ex_h"] += (e - s) / 3600
        if split:
            d[split] += (e - s) / 3600
    tot_ov = sum(d["ov_h"] for d in ch.values())
    rows = sorted(ch.items(), key=lambda kv: -kv[1]["hours"])
    write(out / "table_channels.csv",
          ["channel", "source", "videos", "hours", "machine_overlap_h", "share_of_all_overlap_h",
           "labelled_excerpts", "labelled_h", "train_h", "dev_h", "test_h"],
          [[k, source_of(k), d["videos"], round(d["hours"], 2), round(d["ov_h"], 2),
            round(d["ov_h"] / tot_ov, 3) if tot_ov else 0, d["ex"], round(d["ex_h"], 2),
            round(d["train"], 2), round(d["dev"], 2), round(d["test"], 2)] for k, d in rows])

    # ---- table 2: per source group
    src = defaultdict(lambda: defaultdict(float))
    for k, d in ch.items():
        g = src[source_of(k)]
        for f in ("videos", "hours", "ov_h", "ex", "ex_h", "train", "dev", "test"):
            g[f] += d[f]
        g["channels"] += 1 if d["videos"] else 0
    write(out / "table_sources.csv",
          ["source", "channels", "videos", "hours", "share_of_hours", "machine_overlap_h", "share_of_overlap_h",
           "labelled_excerpts", "labelled_h", "train_h", "dev_h", "test_h"],
          [[s, int(src[s]["channels"]), int(src[s]["videos"]), round(src[s]["hours"], 1),
            round(src[s]["hours"] / sum(g["hours"] for g in src.values()), 3), round(src[s]["ov_h"], 1),
            round(src[s]["ov_h"] / tot_ov, 3), int(src[s]["ex"]), round(src[s]["ex_h"], 2),
            round(src[s]["train"], 2), round(src[s]["dev"], 2), round(src[s]["test"], 2)] for s in SOURCES])

    # ---- table 3: categories
    cg = defaultdict(lambda: [0, 0.0, 0.0])
    for r in cats:
        cg[r["category"]][0] += 1
        cg[r["category"]][1] += fnum(r["hours"])
        cg[r["category"]][2] += fnum(r["overlap_h_rttm"])
    write(out / "table_categories.csv", ["category", "videos", "hours", "machine_overlap_h"],
          [[k, v[0], round(v[1], 1), round(v[2], 1)] for k, v in sorted(cg.items(), key=lambda kv: -kv[1][1])])

    # ---- table 4: splits x source
    sp = defaultdict(lambda: {"ex": 0, "h": 0.0, "vids": set(), "chs": set(), "ov": 0.0})
    for eid, vid, s, e, ov, split, title in ex:
        for key in ((split, "all"), (split, source_of(title))):
            d = sp[key]
            d["ex"] += 1
            d["h"] += (e - s) / 3600
            d["vids"].add(vid)
            d["chs"].add(title)
            d["ov"] += ov or 0
    write(out / "table_splits.csv", ["split", "source", "excerpts", "hours", "videos", "channels", "mean_machine_overlap"],
          [[k[0], k[1], d["ex"], round(d["h"], 2), len(d["vids"]), len(d["chs"]), round(d["ov"] / d["ex"], 3)]
           for k, d in sorted(sp.items(), key=lambda kv: (("train", "dev", "test").index(kv[0][0]), kv[0][1] != "all", kv[0][1]))])

    # ---- table 5: overlap bins of labelled excerpts
    ob = defaultdict(lambda: [0, 0.0])
    for eid, vid, s, e, ov, split, title in ex:
        b = next(n for lo, hi, n in BINS if lo <= (ov or 0) < hi)
        for key in ((source_of(title), b), ("All", b)):
            ob[key][0] += 1
            ob[key][1] += (e - s) / 3600
    write(out / "table_overlap_bins.csv", ["source", "overlap_bin", "excerpts", "hours"],
          [[s, n, ob[(s, n)][0], round(ob[(s, n)][1], 2)] for s in SOURCES + ("All",) for *_, n in BINS])

    # ---- table 6: machine speakers per recording (full-stage screening)
    spk = defaultdict(list)
    for r in cats:
        if r["video_id"] in nspk and nspk[r["video_id"]]:
            spk[source_of(r["channel"])].append(nspk[r["video_id"]])
    write(out / "table_speakers_per_recording.csv", ["source", "recordings", "mean", "median", "min", "max"],
          [[s, len(v), round(sum(v) / len(v), 1), sorted(v)[len(v) // 2], min(v), max(v)] for s, v in spk.items() if v])

    # ---- table 7: Whisper dropped blocks summary
    drop = C / "reports" / "whisper_dropped_blocks.csv"
    if drop.exists():
        with open(drop, newline="", encoding="utf-8-sig") as f:
            dr = list(csv.DictReader(f))
        dd = defaultdict(lambda: [set(), 0, 0.0])
        for r in dr:
            d = dd[(r["kind"], r["group"])]
            d[0].add(r["excerpt_or_window"])
            d[1] += 1
            d[2] += fnum(r["machine_speech_s_in_gap"])
        write(out / "table_whisper_dropped.csv", ["kind", "group", "items_affected", "gaps", "machine_speech_min_in_gaps"],
              [[k[0], k[1], len(v[0]), v[1], round(v[2] / 60, 1)] for k, v in sorted(dd.items())])

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                         "font.family": "DejaVu Sans"})

    # ---- figure 1: hours and machine-overlap hours per source
    fig, ax = plt.subplots(figsize=(7.2, 2.8), dpi=200)
    style(ax)
    ys = range(len(SOURCES))
    for i, s in enumerate(SOURCES):
        h, o = src[s]["hours"], src[s]["ov_h"]
        ax.barh(i + 0.18, h, height=0.32, color=COLOR[s], alpha=0.35, edgecolor="white", linewidth=2)
        ax.barh(i - 0.18, o, height=0.32, color=COLOR[s], edgecolor="white", linewidth=2)
        ax.text(h + 2, i + 0.18, f"{h:.0f} h audio", va="center", fontsize=9, color=INK2)
        ax.text(o + 2, i - 0.18, f"{o:.1f} h overlap ({100 * o / tot_ov:.0f}% of all overlap)", va="center",
                fontsize=9, color=INK)
    ax.set_yticks(list(ys), SOURCES)
    ax.invert_yaxis()
    ax.set_xlabel("hours")
    ax.set_xlim(0, max(src[s]["hours"] for s in SOURCES) * 1.45)
    ax.set_title("Corpus hours and machine-estimated overlap hours by source", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig1_hours_and_overlap_by_source.png")
    plt.close(fig)

    # ---- figure 2: overlap fraction of labelled excerpts, small multiples
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 4.6), dpi=200, sharex=True)
    edges = [i / 20 for i in range(21)]
    for ax, s in zip(axes, SOURCES):
        vals = [ov or 0 for _, _, _, _, ov, _, t in ex if source_of(t) == s]
        ax.hist(vals, bins=edges, color=COLOR[s], edgecolor="white", linewidth=2)
        style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.grid(axis="x", visible=False)
        mean = sum(vals) / len(vals) if vals else 0
        ax.text(0.99, 0.85, f"{s}: {len(vals)} excerpts, mean {mean:.2f}", transform=ax.transAxes,
                ha="right", fontsize=9, color=INK)
        ax.set_ylabel("excerpts", fontsize=9)
    axes[-1].set_xlabel("machine-estimated overlap fraction of speech (5-minute excerpts)")
    axes[0].set_title("Overlap distribution of the labelled excerpts", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig2_overlap_distribution.png")
    plt.close(fig)

    # ---- figure 3: split composition
    fig, ax = plt.subplots(figsize=(7.2, 2.6), dpi=200)
    style(ax)
    splits = ("train", "dev", "test")
    for i, spl in enumerate(splits):
        left = 0.0
        for s in SOURCES:
            h = sp[(spl, s)]["h"] if (spl, s) in sp else 0.0
            if h > 0:
                ax.barh(i, h, left=left, height=0.55, color=COLOR[s], edgecolor="white", linewidth=2,
                        label=s if i == 0 else None)
                if h >= 1.2:
                    ax.text(left + h / 2, i, f"{h:.1f}", ha="center", va="center", fontsize=8.5, color="white")
                left += h
        ax.text(left + 0.3, i, f"{left:.1f} h", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(3), splits)
    ax.invert_yaxis()
    ax.set_xlabel("hours of labelled excerpts")
    ax.set_xlim(0, sp[("train", "all")]["h"] * 1.15)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[s]) for s in SOURCES]
    ax.legend(handles, SOURCES, ncol=3, frameon=False, loc="lower right", bbox_to_anchor=(1, 1.02), fontsize=9)
    ax.set_title("Split composition by source", loc="left", fontsize=11, color=INK, pad=22)
    fig.tight_layout()
    fig.savefig(out / "fig3_split_composition.png")
    plt.close(fig)

    print(f"tables and figures -> {out}")
    for s in SOURCES:
        g = src[s]
        print(f"  {s:15s} {g['hours']:6.1f} h  overlap {g['ov_h']:5.1f} h  labelled {g['ex_h']:5.2f} h  "
              f"train {g['train']:5.2f} dev {g['dev']:4.2f} test {g['test']:5.2f}")


if __name__ == "__main__":
    main()
