"""
transcript_audit.py - character- and word-level audit of the automatic (Whisper) transcripts. CPU only.
Reads only; never changes a transcript.

Checks per word: Unicode NFC, zero-width characters, Arabic letter forms (k/y/h/ta marbuta), Latin
letters (English written in English script), digits, do-chashmi he and gol he. Also lists every
occurrence of the words in --watch (pronunciation spellings to review, default: shorat) with context.

Reads  auto_transcripts\\*_words.csv, provenance.sqlite (read only, for channel names)
Writes reports\\stats\\table_transcript_audit.csv          (pooled and per source)
       reports\\stats\\transcript_watch_examples.csv        (context of every watched word)

Usage (from sourcing): python transcript_audit.py [--watch شورت کھا]
"""
import argparse
import csv
import re
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from corpus_stats import CORPUS, SOURCES, source_of, write

ARABIC = re.compile("[كيىهة]")  # ك ي ى ه ة
ZW = re.compile("[​-‍﻿]")
LATIN = re.compile("[A-Za-z]")
DIGIT = re.compile("[0-9۰-۹٠-٩]")
CHECKS = ("not_nfc", "zero_width", "arabic_forms", "latin_script", "digits", "has_do_chashmi_he", "has_gol_he")


def flags(w):
    return {
        "not_nfc": unicodedata.normalize("NFC", w) != w,
        "zero_width": bool(ZW.search(w)),
        "arabic_forms": bool(ARABIC.search(w)),
        "latin_script": bool(LATIN.search(w)),
        "digits": bool(DIGIT.search(w)),
        "has_do_chashmi_he": "ھ" in w,
        "has_gol_he": "ہ" in w,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--watch", nargs="*", default=["شورت"])
    ap.add_argument("--context", type=int, default=5, help="words of context on each side")
    a = ap.parse_args()
    C = Path(a.corpus)
    out = C / "reports" / "stats"
    out.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(f"file:{(C / 'provenance.sqlite').as_posix()}?mode=ro", uri=True)
    chan = dict(con.execute("select v.video_id, c.title from videos v join channels c on v.channel_id=c.channel_id"))

    total = Counter()
    cnt = defaultdict(Counter)
    examples = []
    watch = set(a.watch)
    files = sorted((C / "auto_transcripts").glob("*_words.csv"))
    for p in files:
        vid = p.name[: -len("_words.csv")]
        src = source_of(chan.get(vid, ""))
        with open(p, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        ws = [r["word"].strip() for r in rows]
        for i, w in enumerate(ws):
            if not w:
                continue
            total[src] += 1
            for k, v in flags(w).items():
                if v:
                    cnt[src][k] += 1
            if w in watch:
                lo, hi = max(0, i - a.context), i + a.context + 1
                examples.append([w, src, chan.get(vid, ""), rows[i].get("excerpt_id", vid), vid,
                                 rows[i]["start"], rows[i].get("prob", ""), " ".join(ws[lo:hi]),
                                 f"https://www.youtube.com/watch?v={vid}&t={int(float(rows[i]['start']))}s"])

    table = []
    for src in SOURCES + ("All",):
        n = sum(total.values()) if src == "All" else total[src]
        c = sum(cnt.values(), Counter()) if src == "All" else cnt[src]
        table.append([src, n] + [x for k in CHECKS for x in (c[k], round(100 * c[k] / n, 3) if n else 0)])
    write(out / "table_transcript_audit.csv",
          ["source", "words"] + [x for k in CHECKS for x in (k, k + "_pct")], table)
    write(out / "transcript_watch_examples.csv",
          ["word", "source", "channel", "excerpt_id", "video_id", "start_s", "word_prob", "context", "youtube_link"],
          examples)
    print(f"{len(files)} word files")
    for r in table:
        print(r)
    print(f"{len(examples)} watched-word occurrences")


if __name__ == "__main__":
    main()
