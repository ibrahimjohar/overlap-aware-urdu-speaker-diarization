"""
score.py - scoring for the 54 verified test windows (CPU only; runs on a laptop or the lab PC).

Builds the merged gold set, scores diarization and transcripts against it, and measures
agreement between annotators on the shared windows.

Commands (from the sourcing folder, venv active)
  python score.py gold                      merge corrected files into test_set\\gold\\ (rttm + text)
  python score.py diar --hyp pyannote       diarization scores vs gold (also: --hyp sortformer)
  python score.py text --hyp whisper        word error rate and cpWER vs gold
  python score.py agree                     agreement between the two annotators of each shared window
  python score.py all                       gold + diar (pyannote, sortformer) + text (whisper) + agree

  --ref / --hyp accept: gold, pyannote, sortformer, whisper, an annotator name (ibrahim, areeba,
  ukkashah) or a folder (relative to test_set). Example sanity check before gold exists:
  python score.py diar --ref pyannote --hyp sortformer

Before 'gold': run audacity_to_rttm.py for each annotator, so test_set\\gold_rttm\\<name>\\ exists,
and put each annotator's corrected .txt files in test_set\\corrected\\<name>\\.
Adjudicated versions of shared windows, if any, go in gold_rttm\\adjudicated and
corrected\\adjudicated and win over individual annotators.

Metrics
  Diarization (pyannote.metrics, collar 0, overlap scored): diarization error rate with missed
  speech / false alarm / speaker confusion; the same restricted to reference overlap regions
  (overlap-only) and to non-overlap regions; Jaccard error rate (mean per window);
  speaker-count error. ref_speaker_min = reference speaking time summed over speakers
  (overlap counted once per speaker), the DER denominator. Text: word error rate (all turns joined in time order) and
  concatenated minimum-permutation word error rate (cpWER, speaker-attributed), after the
  normalization in urdu_text.py. <unclear> words are dropped on both sides.
Every result is reported pooled, by source group, and by reference overlap bin
(0-10%, 10-30%, 30-60%, over 60% of speech overlapped).
Outputs: test_set\\scores\\<command>_<ref>_vs_<hyp>_per_window.csv and ..._summary.csv
"""
import argparse
import csv
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from pyannote.core import Annotation, Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate, JaccardErrorRate
from scipy.optimize import linear_sum_assignment

from urdu_text import read_turns, words

CORPUS = Path(r"D:\Overlap-Urdu FYP - Development\FYP-data\main\corpus")
NAMES = ("ibrahim", "areeba", "ukkashah")
BINS = ((0.0, 0.10, "ov 0-10%"), (0.10, 0.30, "ov 10-30%"), (0.30, 0.60, "ov 30-60%"), (0.60, 1.01, "ov >60%"))


# ------------------------------------------------------------------ inputs
def read_rttm(path):
    segs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) >= 8 and p[0] == "SPEAKER" and float(p[4]) > 0:
                a = float(p[3])
                segs.append((a, a + float(p[4]), p[7]))
    return segs


def to_annotation(segs, uri):
    ann = Annotation(uri=uri)
    for i, (a, b, k) in enumerate(segs):
        ann[Segment(a, b), i] = k
    return ann


def overlap_frac(segs, step=0.01):
    if not segs:
        return 0.0
    n = int(max(b for _, b, _ in segs) / step) + 1
    cnt = np.zeros(n, dtype=np.int16)
    for a, b, _ in segs:
        cnt[int(a / step):int(b / step)] += 1
    sp = (cnt >= 1).sum()
    return float((cnt >= 2).sum() / sp) if sp else 0.0


def ov_bin(f):
    for lo, hi, name in BINS:
        if lo <= f < hi:
            return name
    return BINS[-1][2]


class Paths:
    def __init__(self, corpus):
        self.ts = Path(corpus) / "test_set"
        with open(self.ts / "windows.csv", newline="", encoding="utf-8-sig") as f:
            self.win = {r["window_id"]: r for r in csv.DictReader(f)}

    def rttm_dir(self, name):
        fixed = {"gold": "gold/rttm", "pyannote": "draft_rttm", "sortformer": "sortformer_rttm"}
        if name in fixed:
            return self.ts / fixed[name]
        if name in NAMES or name == "adjudicated":
            return self.ts / "gold_rttm" / name
        return self._folder(name)

    def text_dir(self, name):
        fixed = {"gold": "gold/text", "whisper": "drafts"}
        if name in fixed:
            return self.ts / fixed[name]
        if name in NAMES or name == "adjudicated":
            return self.ts / "corrected" / name
        return self._folder(name)

    def _folder(self, name):
        p = Path(name)
        return p if p.is_absolute() else self.ts / p

    def dur(self, wid):
        r = self.win[wid]
        return float(r["end"]) - float(r["start"])

    def group(self, wid):
        return self.win[wid]["group"]


# ------------------------------------------------------------------ gold
def cmd_gold(P):
    out_r, out_t = P.ts / "gold" / "rttm", P.ts / "gold" / "text"
    out_r.mkdir(parents=True, exist_ok=True)
    out_t.mkdir(parents=True, exist_ok=True)
    who = defaultdict(list)
    with open(P.ts / "assignments.csv", newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            who[r["window_id"]].append(r["annotator"])
    rows, n_r, n_t = [], 0, 0
    for wid in sorted(P.win):
        order = ["adjudicated"] + sorted(who.get(wid, []))
        src_r = next((n for n in order if (P.rttm_dir(n) / f"{wid}.rttm").exists()), None)
        src_t = next((n for n in order if (P.text_dir(n) / f"{wid}.txt").exists()), None)
        if src_r:
            shutil.copyfile(P.rttm_dir(src_r) / f"{wid}.rttm", out_r / f"{wid}.rttm")
            n_r += 1
        if src_t:
            shutil.copyfile(P.text_dir(src_t) / f"{wid}.txt", out_t / f"{wid}.txt")
            n_t += 1
        rows.append([wid, P.group(wid), "+".join(who.get(wid, [])), src_r or "", src_t or ""])
    with open(P.ts / "gold" / "gold_sources.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["window_id", "group", "assigned_to", "rttm_from", "text_from"])
        w.writerows(rows)
    print(f"gold: {n_r} of {len(P.win)} windows have speaker labels, {n_t} have transcripts "
          f"-> {P.ts / 'gold'}")
    missing = [r[0] for r in rows if not r[3]]
    if missing:
        print(f"  windows without corrected labels ({len(missing)}): " + ", ".join(missing[:8])
              + (" ..." if len(missing) > 8 else ""))


# ------------------------------------------------------------------ diarization
def diar_window(ref, hyp, dur, uri):
    R, H = to_annotation(ref, uri), to_annotation(hyp, uri)
    full = Timeline([Segment(0, dur)])
    der = DiarizationErrorRate(collar=0.0, skip_overlap=False)
    res = {"full": der(R, H, uem=full, detailed=True)}
    ov = R.get_overlap().crop(full)
    res["overlap"] = der(R, H, uem=ov, detailed=True) if ov.duration() > 0 else None
    nonov = full.extrude(ov) if ov.duration() > 0 else full
    res["nonoverlap"] = der(R, H, uem=nonov, detailed=True) if nonov.duration() > 0 else None
    res["jer"] = JaccardErrorRate(collar=0.0, skip_overlap=False)(R, H, uem=full) if ref else None
    return res


def cmd_diar(P, ref_name, hyp_name, quiet=False):
    rd, hd = P.rttm_dir(ref_name), P.rttm_dir(hyp_name)
    rows = []
    for wid in sorted(P.win):
        rf, hf = rd / f"{wid}.rttm", hd / f"{wid}.rttm"
        if not rf.exists() or not hf.exists():
            continue
        ref, hyp = read_rttm(rf), read_rttm(hf)
        r = diar_window(ref, hyp, P.dur(wid), wid)
        f, o, n = r["full"], r["overlap"], r["nonoverlap"]
        rows.append({
            "window_id": wid, "group": P.group(wid), "ref_overlap": round(overlap_frac(ref), 3),
            "bin": ov_bin(overlap_frac(ref)),
            "total": f["total"], "missed": f["missed detection"], "false_alarm": f["false alarm"],
            "confusion": f["confusion"],
            "ov_total": o["total"] if o else 0.0,
            "ov_error": (o["missed detection"] + o["false alarm"] + o["confusion"]) if o else 0.0,
            "nonov_total": n["total"] if n else 0.0,
            "nonov_error": (n["missed detection"] + n["false alarm"] + n["confusion"]) if n else 0.0,
            "jer": r["jer"] if r["jer"] is not None else float("nan"),
            "ref_speakers": len({k for *_, k in ref}), "hyp_speakers": len({k for *_, k in hyp}),
        })
    if not rows:
        raise SystemExit(f"no windows have both {rd} and {hd}")

    def summ(rs):
        t = sum(r["total"] for r in rs)
        e = sum(r["missed"] + r["false_alarm"] + r["confusion"] for r in rs)
        ot, oe = sum(r["ov_total"] for r in rs), sum(r["ov_error"] for r in rs)
        nt, ne = sum(r["nonov_total"] for r in rs), sum(r["nonov_error"] for r in rs)
        j = [r["jer"] for r in rs if r["jer"] == r["jer"]]
        return {"windows": len(rs), "ref_speaker_min": round(t / 60, 2),
                "DER": round(100 * e / t, 1) if t else None,
                "missed": round(100 * sum(r["missed"] for r in rs) / t, 1) if t else None,
                "false_alarm": round(100 * sum(r["false_alarm"] for r in rs) / t, 1) if t else None,
                "confusion": round(100 * sum(r["confusion"] for r in rs) / t, 1) if t else None,
                "DER_overlap_only": round(100 * oe / ot, 1) if ot else None,
                "DER_non_overlap": round(100 * ne / nt, 1) if nt else None,
                "JER_mean": round(100 * float(np.mean(j)), 1) if j else None,
                "spk_count_abs_err": round(float(np.mean([abs(r["ref_speakers"] - r["hyp_speakers"]) for r in rs])), 2)}

    return finish(P, "diar", ref_name, hyp_name, rows, summ, quiet)


# ------------------------------------------------------------------ text
def edits(r, h):
    """Word-level Levenshtein distance (substitutions + deletions + insertions)."""
    if not r:
        return len(h)
    if not h:
        return len(r)
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hw in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw))
        prev = cur
    return prev[-1]


def by_speaker(turns):
    d = defaultdict(list)
    for a, b, k, t in sorted(turns):
        d[k] += words(t)
    return d


def cpwer_errors(ref_turns, hyp_turns):
    R, H = by_speaker(ref_turns), by_speaker(hyp_turns)
    rk, hk = list(R), list(H)
    n = max(len(rk), len(hk), 1)
    cost = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            rw = R[rk[i]] if i < len(rk) else []
            hw = H[hk[j]] if j < len(hk) else []
            cost[i, j] = edits(rw, hw)
    ii, jj = linear_sum_assignment(cost)
    return int(cost[ii, jj].sum())


def cmd_text(P, ref_name, hyp_name, quiet=False):
    rd, hd = P.text_dir(ref_name), P.text_dir(hyp_name)
    rrd = P.rttm_dir(ref_name) if ref_name in ("gold",) + NAMES + ("adjudicated", "pyannote", "sortformer") else None
    rows, bad_files = [], []
    for wid in sorted(P.win):
        rf, hf = rd / f"{wid}.txt", hd / f"{wid}.txt"
        if not rf.exists() or not hf.exists():
            continue
        rt, rbad = read_turns(rf)
        ht, hbad = read_turns(hf)
        if rbad or hbad:
            bad_files.append(f"{wid} (unreadable lines: ref {rbad[:5]}, hyp {hbad[:5]})")
        rw = [w for *_, t in sorted(rt) for w in words(t)]
        hw = [w for *_, t in sorted(ht) for w in words(t)]
        ov = 0.0
        if rrd and (rrd / f"{wid}.rttm").exists():
            ov = overlap_frac(read_rttm(rrd / f"{wid}.rttm"))
        rows.append({"window_id": wid, "group": P.group(wid), "ref_overlap": round(ov, 3), "bin": ov_bin(ov),
                     "ref_words": len(rw), "hyp_words": len(hw), "wer_errors": edits(rw, hw),
                     "cpwer_errors": cpwer_errors(rt, ht),
                     "ref_speakers": len({k for *_, k, _ in rt}), "hyp_speakers": len({k for *_, k, _ in ht})})
    if not rows:
        raise SystemExit(f"no windows have both {rd} and {hd}")
    if bad_files:
        print("warning: some lines did not match '[mm:ss.s-mm:ss.s] SPEAKER_NN: text' and were skipped:")
        for b in bad_files[:10]:
            print("  ", b)

    def summ(rs):
        n = sum(r["ref_words"] for r in rs)
        return {"windows": len(rs), "ref_words": n, "hyp_words": sum(r["hyp_words"] for r in rs),
                "WER": round(100 * sum(r["wer_errors"] for r in rs) / n, 1) if n else None,
                "cpWER": round(100 * sum(r["cpwer_errors"] for r in rs) / n, 1) if n else None}

    return finish(P, "text", ref_name, hyp_name, rows, summ, quiet)


# ------------------------------------------------------------------ agreement
def cmd_agree(P):
    pairs = set()
    with open(P.ts / "assignments.csv", newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["shared"].strip().lower() in ("yes", "true", "1") and r["partner"]:
                a, b = sorted([r["annotator"], r["partner"]])
                pairs.add((r["window_id"], a, b))
    if not pairs:
        raise SystemExit("no shared windows in assignments.csv")
    diar_rows, text_rows = [], []
    for wid, a, b in sorted(pairs):
        ra, rb = P.rttm_dir(a) / f"{wid}.rttm", P.rttm_dir(b) / f"{wid}.rttm"
        if ra.exists() and rb.exists():
            A, B = read_rttm(ra), read_rttm(rb)
            r = diar_window(A, B, P.dur(wid), wid)["full"]
            diar_rows.append((wid, a, b, r["total"], r["missed detection"] + r["false alarm"] + r["confusion"]))
        ta, tb = P.text_dir(a) / f"{wid}.txt", P.text_dir(b) / f"{wid}.txt"
        if ta.exists() and tb.exists():
            TA, TB = read_turns(ta)[0], read_turns(tb)[0]
            wa = [w for *_, t in sorted(TA) for w in words(t)]
            wb = [w for *_, t in sorted(TB) for w in words(t)]
            text_rows.append((wid, a, b, len(wa), edits(wa, wb), cpwer_errors(TA, TB)))
    out = P.ts / "scores"
    out.mkdir(exist_ok=True)
    with open(out / "agreement_per_window.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["window_id", "annotator_a", "annotator_b", "kind", "a_total_or_words", "errors", "cp_errors"])
        for r in diar_rows:
            w.writerow([*r[:3], "diarization", round(r[3], 2), round(r[4], 2), ""])
        for r in text_rows:
            w.writerow([*r[:3], "text", r[3], r[4], r[5]])
    print(f"agreement on {len(pairs)} shared windows "
          f"({len(diar_rows)} with both speaker labels, {len(text_rows)} with both transcripts)")
    if diar_rows:
        t, e = sum(r[3] for r in diar_rows), sum(r[4] for r in diar_rows)
        print(f"  speaker labels: DER between annotators {100 * e / t:.1f}% (alphabetically first annotator as reference)")
    if text_rows:
        n = sum(r[3] for r in text_rows)
        print(f"  transcripts:    WER between annotators {100 * sum(r[4] for r in text_rows) / n:.1f}%, "
              f"cpWER {100 * sum(r[5] for r in text_rows) / n:.1f}%")
    print("  ->", out / "agreement_per_window.csv")


# ------------------------------------------------------------------ output
def finish(P, kind, ref_name, hyp_name, rows, summ, quiet):
    out = P.ts / "scores"
    out.mkdir(exist_ok=True)
    tag = f"{kind}_{Path(ref_name).name}_vs_{Path(hyp_name).name}"
    with open(out / f"{tag}_per_window.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    table = [("all", summ(rows))]
    for g in sorted({r["group"] for r in rows}):
        table.append((g, summ([r for r in rows if r["group"] == g])))
    for *_, b in BINS:
        rs = [r for r in rows if r["bin"] == b]
        if rs:
            table.append((b, summ(rs)))
    keys = list(table[0][1])
    with open(out / f"{tag}_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["subset"] + keys)
        for name, s in table:
            w.writerow([name] + [s[k] for k in keys])
    if not quiet:
        print(f"\n{kind}: reference = {ref_name}, hypothesis = {hyp_name}  (numbers in %)")
        print(f"{'subset':11s} " + " ".join(f"{k[:16]:>16s}" for k in keys))
        for name, s in table:
            print(f"{name:11s} " + " ".join(f"{str(s[k]):>16s}" for k in keys))
        print("  ->", out / f"{tag}_summary.csv")
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["gold", "diar", "text", "agree", "all"])
    ap.add_argument("--ref", default="gold")
    ap.add_argument("--hyp")
    ap.add_argument("--corpus", default=str(CORPUS))
    a = ap.parse_args()
    P = Paths(a.corpus)
    if a.command == "gold":
        cmd_gold(P)
    elif a.command == "diar":
        cmd_diar(P, a.ref, a.hyp or "pyannote")
    elif a.command == "text":
        cmd_text(P, a.ref, a.hyp or "whisper")
    elif a.command == "agree":
        cmd_agree(P)
    else:
        cmd_gold(P)
        for h in ("pyannote", "sortformer"):
            cmd_diar(P, "gold", h)
        cmd_text(P, "gold", "whisper")
        cmd_agree(P)


if __name__ == "__main__":
    main()
