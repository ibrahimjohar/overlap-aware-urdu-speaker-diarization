"""
urdu_text.py - shared text rules for the FYP dataset: reading transcript files and
normalizing Urdu text before word error rate scoring.

The rules are documented in docs/preprocessing_rules.md and listed in
sourcing/config/preprocessing.json. Change them in all three places together.

Normalization (applied to reference AND hypothesis before scoring, never to stored data)
  1. Unicode NFC.
  2. Remove tags: [LOW CONFIDENCE], <unclear>, and any other [...] or <...> tag.
  3. Arabic letter forms to Urdu: ك->ک, ي/ى->ی, ه->ہ, ة->ۃ.
  4. Remove diacritics (zabar, zer, pesh, tanween, shadda, sukun, superscript alef),
     tatweel, and zero-width characters (ZWNJ, ZWJ, ZWSP, BOM).
  5. Digits: Urdu and Arabic-Indic digits -> ASCII digits (numbers should be written as words
     by annotators; this only makes leftover digits comparable).
  6. Punctuation (Urdu and Latin) -> space. Latin letters -> lower case.
  7. Collapse spaces.
"""
import re
import unicodedata

LETTERS = str.maketrans({"ك": "ک", "ي": "ی", "ى": "ی", "ه": "ہ", "ة": "ۃ"})
DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
DIACRITICS = re.compile("[ً-ْٰٖ-ٟـ​-‍﻿]")
TAGS = re.compile(r"\[[^\]]*\]|<[^>]*>")
PUNCT = re.compile(r"[،؛؟۔٪-٬۝۞"
                   r"!\"#$%&'()*+,\-./:;=?@\\^_`{|}~‘’“”…–—]")
SPACES = re.compile(r"\s+")

TURN = re.compile(r"^\[(\d+):(\d+(?:\.\d+)?)\s*-\s*(\d+):(\d+(?:\.\d+)?)\]\s*([^:]+?)\s*:\s*(.*)$")


def normalize(text):
    """Normalize one string for scoring. Returns a plain string of space-separated words."""
    t = unicodedata.normalize("NFC", text)
    t = TAGS.sub(" ", t)
    t = t.translate(LETTERS).translate(DIGITS)
    t = DIACRITICS.sub("", t)
    t = PUNCT.sub(" ", t)
    t = t.lower()
    return SPACES.sub(" ", t).strip()


def words(text):
    n = normalize(text)
    return n.split() if n else []


def read_turns(path):
    """Read a draft or corrected transcript file.
    Lines: [mm:ss.s-mm:ss.s] SPEAKER_NN: text   (lines starting with # are comments).
    Returns (turns, bad_lines): turns = list of (start_s, end_s, speaker, raw_text)."""
    turns, bad = [], []
    with open(path, encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            m = TURN.match(line)
            if not m:
                bad.append(i)
                continue
            a = int(m.group(1)) * 60 + float(m.group(2))
            b = int(m.group(3)) * 60 + float(m.group(4))
            turns.append((a, b, m.group(5).strip().replace(" ", "_"), m.group(6)))
    return turns, bad
