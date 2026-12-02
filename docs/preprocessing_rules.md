# Preprocessing and text normalization rules (FYP-I dataset v0.1)

Status: December 2026. Machine-readable copy of every setting: `sourcing/config/preprocessing.json`. Normalization code: `sourcing/urdu_text.py`. If a rule changes, change all three.

## 1. Audio

- The original download is kept untouched in `audio_raw`. Every model reads a working copy in `audio_wav16k`: WAV, 16 kHz, mono, 16-bit PCM.
- **Excerpts** (automatic data): 5-minute chunks (300 s) cut from each video. The first and last 120 s of each video are skipped (intros, credits). A chunk needs at least 60% speech according to the machine speaker labels. Chunks that touch a test window are excluded, so test audio never appears in training data.
- **Test windows** (verified data): 60 s windows on a 30 s grid. The 120 s margins also apply. Each window has at least 70% speech and at most 75% machine-estimated overlap.
- No audio is changed in any other way: no denoising, loudness normalization, music removal or speed change.

## 2. Machine labels

| Label | How it is made |
|---|---|
| Speaker timeline ("who spoke when") | `pyannote/speaker-diarization-community-1` on the full video. Overlap fraction = overlapped speech time / speech time, on 100 ms frames. |
| Transcript | Whisper large-v3 (faster-whisper, float16): language `ur`, beam size 5, no voice-activity filter, no conditioning on previous text, word timestamps. |
| Speaker of each word | The machine speaker with the largest time overlap with the word; else the nearest speaker within 1.0 s; else `UNKNOWN`. |
| Turns | Consecutive words of the same speaker with gaps of at most 1.5 s. |
| `[LOW CONFIDENCE]` flag | A turn whose mean word probability is below 0.7. |
| Second speaker timeline (test windows only) | `nvidia/diar_streaming_sortformer_4spk-v2.1` (NeMo 3.0.0). It finds at most 4 speakers. Settings: chunk_len 340, right context 40, fifo_len 40, cache update period 300, default postprocessing. |

Known limits: Whisper produces a single stream of text, so in overlapping speech the quieter speaker's words are mostly missing. Each word is given only one speaker. Overlap amounts are machine estimates.

## 3. Human labels (test windows)

The full conventions are in the annotation guide. The rules that matter for scoring:
- Write English words in Urdu script and numbers as words. Use no punctuation.
- Write `<unclear>` for words that can't be understood. These are excluded from scoring.
- Put overlapping speech on separate lines, one per speaker, with overlapping time labels.
- Label backchannels (short responses like "haan"). Leave laughter, music and noise unlabelled.
- Speaker boundaries within ±0.2 s count as correct. Split a turn at pauses of 0.5 s or more.

## 4. Text normalization before scoring

This is applied to both the reference and the hypothesis text, only when scoring. Stored transcripts are never changed.

1. Unicode NFC.
2. Remove tags: `[LOW CONFIDENCE]`, `<unclear>`, and any other `[...]` or `<...>` tag.
3. Map Arabic letter forms to Urdu: ك→ک, ي and ى→ی, ه→ہ, ة→ۃ.
4. Remove diacritics (zabar, zer, pesh, tanween, shadda, sukun, superscript alef), tatweel, and zero-width characters (ZWNJ, ZWJ, ZWSP, BOM).
5. Convert Urdu and Arabic-Indic digits to ASCII digits. Annotators write numbers as words, so this only makes leftover digits comparable.
6. Replace Urdu and Latin punctuation with a space. Lower-case Latin letters.
7. Collapse spaces, then split into words on spaces.

## 5. Scoring protocol (`sourcing/score.py`)

- **Diarization:** diarization error rate (DER) with missed speech, false alarm and speaker confusion. It uses no collar and scores overlapped speech. It is reported for the whole window, for reference overlap regions only, and for non-overlap regions only. Also reported: the Jaccard error rate (mean per window) and the error in the number of speakers.
- **Transcripts:** word error rate (WER) on all turns joined in time order, and speaker-attributed cpWER (concatenated minimum-permutation WER).
- **Breakdown:** everything is reported pooled, by source (Tamasha, Triple Trouble, other) and by reference overlap bin (0–10%, 10–30%, 30–60%, over 60% of speech overlapped).
- **Agreement:** the same metrics on the 15 windows labelled by two annotators, with the alphabetically first annotator as reference.

## 6. Splits

1. Triple Trouble Podcast goes entirely to test, as an out-of-domain set.
2. Every video that supplies a test window goes to test.
3. Tamasha: about 10% of its hours go to dev as whole episodes; the rest go to train.
4. Other channels: about 10% of their hours go to dev as whole channels; the rest go to train. A channel with a verified video never goes to dev.

The random seed is 2026 (`assign_splits_custom.py`).

As a voice-level leakage check, `s10_speaker_link.py` compares speakers across splits. It uses `pyannote/wespeaker-voxceleb-resnet34-LM` embeddings from up to 30 s of clean turns per speaker, compared by cosine similarity. Pairs above 0.55 are listed, and pairs at 0.70 or more are reviewed by listening.
