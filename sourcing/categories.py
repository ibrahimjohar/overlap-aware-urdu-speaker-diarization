"""categories.py - per-video category report and per-category totals.

    python categories.py

Writes <corpus>/reports/categories_<date>.csv. The category rule lives in category_rules.py.

Two overlap-hour columns are printed:
  overlap_h_ratio  duration x overlap_ratio. overlap_ratio is overlap / diarized SPEECH, so this
                   overstates overlap time (kept only for comparison with earlier reports).
  overlap_h_rttm   overlapped seconds measured directly in the machine RTTM (use this one).
"""

import csv
import datetime
import os

from category_rules import category
from common import ROOT, db, read_rttm, speech_stats

con = db()
rows = con.execute("""SELECT c.title ch, v.video_id, v.title, d.duration_s/3600.0 h,
  s.overlap_ratio ov, s.music_ratio mu, s.urdu_hindi_frac ur, v.tier_prelim tier, s.rttm_path
  FROM downloads d JOIN videos v USING(video_id) JOIN channels c USING(channel_id)
  LEFT JOIN screening s ON s.video_id=d.video_id AND s.stage='full'
  WHERE d.status='ok'""").fetchall()


def cat(r):
    return category(r["ch"], r["ov"], r["mu"], r["ur"])


def rttm_overlap_h(r):
    if not r["rttm_path"] or not os.path.exists(r["rttm_path"]):
        return 0.0
    return speech_stats(read_rttm(r["rttm_path"]))[1] / 3600


out = ROOT / "reports" / f"categories_{datetime.date.today()}.csv"
agg = {}
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["category", "channel", "video_id", "hours", "overlap", "music", "urdu", "title",
                "overlap_h_rttm"])
    for r in rows:
        k = cat(r)
        ov_rttm = rttm_overlap_h(r)
        a = agg.setdefault(k, [0, 0.0, 0.0, 0.0])
        a[0] += 1
        a[1] += r["h"]
        a[2] += r["h"] * (r["ov"] or 0)
        a[3] += ov_rttm
        w.writerow([k, r["ch"], r["video_id"], round(r["h"], 2), r["ov"], r["mu"], r["ur"], r["title"],
                    round(ov_rttm, 4)])
print("category | videos | hours | overlap_h_ratio | overlap_h_rttm")
for k, (n, h, o, o2) in sorted(agg.items(), key=lambda x: -x[1][3]):
    print(f"{k} | {n} | {h:.1f} | {o:.1f} | {o2:.2f}")
print("per-video list ->", out)
