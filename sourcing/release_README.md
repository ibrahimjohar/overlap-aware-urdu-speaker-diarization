# Overlap-aware conversational Urdu dataset — release v0.1 (Tier C: annotations only)

This is a final year project at FAST-NUCES (BS Artificial Intelligence), by Ibrahim Johar Farooqi, Areeba Hasnain and Syed Ukkashah Ahmed. The supervisors are Dr. Muhammad Yaseen Khan and Dr. Muhammad Rafi.

The dataset supports research on speaker diarization, speaker-attributed transcription and machine unlearning in Urdu conversation with overlapping speech. **The release contains no audio.** It holds annotations, video identifiers and timestamps; you download the audio yourself with `tools/download_audio.py`.

## Contents

| Path | What |
|---|---|
| `manifest.jsonl` | One line per item: 402 automatic 5-minute excerpts and 54 one-minute test windows, with video, channel, source group, start and end, split, overlap fraction, label quality and file paths. |
| `videos.csv` | Source videos: id, channel, title, publication date, duration, URL. |
| `splits/` | `train.txt`, `dev.txt`, `test.txt`. Also `test_out_of_domain.txt` (Triple Trouble Podcast), `test_verified_videos.txt` (excerpts from videos that supply test windows) and `test_windows.txt`. |
| `excerpts/rttm/` | Machine speaker timeline per excerpt (RTTM, times relative to the excerpt start). |
| `excerpts/words/` | Word-level automatic transcript: relative and absolute times, word probability, speaker. |
| `excerpts/turns/` | Turn-level transcript, with `[LOW CONFIDENCE]` on turns whose mean word probability is below 0.7. |
| `excerpts/overlap/` | Overlapping-speech intervals per excerpt (start, end, maximum number of simultaneous speakers). |
| `test_windows/` | The 54 test windows: selection table, annotator assignments, pyannote and Sortformer speaker timelines, and Whisper drafts. Once annotation is complete, it also holds the human-corrected gold labels and scores. |
| `leakage/` | Speaker-similarity pairs across splits (`speaker_link_review.csv`) and the listening shortlist. |
| `stats/` | Tables and figures: hours, overlap, splits, speakers per recording, and Whisper dropped blocks. |
| `docs/` | `preprocessing_rules.md` (every processing and normalization rule) and `preprocessing.json`. |
| `tools/` | `download_audio.py`, `score.py` and `urdu_text.py` (the evaluation protocol). |
| `SHA256SUMS.txt` | Checksums of every file. |

## Labels and their quality

- **Automatic** (all excerpts):
  - Speaker timelines come from `pyannote/speaker-diarization-community-1`.
  - Transcripts come from Whisper large-v3 (`language=ur`, beam 5, no voice-activity filter), with each word given to the machine speaker it overlaps most.
  - These labels are for training and analysis only. Do not use them as ground truth.
- **Verified** (test windows):
  - The pyannote, Sortformer and Whisper outputs on the test windows are baselines.
  - Gold labels are corrected by human annotators. 15 windows are labelled independently by two annotators to measure agreement.
- **Overlap** outside the verified windows is **machine-estimated**.

## Splits

1. Triple Trouble Podcast goes entirely to test, as an out-of-domain set.
2. Every video that supplies a test window goes to test.
3. Tamasha: about 10% of its hours go to dev as whole episodes; the rest go to train.
4. Other channels: about 10% of their hours go to dev as whole channels; the rest go to train.

The result is train 19.50 h, dev 2.33 h, and test 11.67 h plus the 54 test windows. See `docs/preprocessing_rules.md`.

## Known limitations

- **Single text stream:** Whisper outputs one stream of text. In overlapping speech the quieter speaker's words are mostly missing, and each word has exactly one speaker.
- **Dropped blocks:** Whisper sometimes dropped whole 30-second blocks. The manifest field `whisper_dropped_speech_s` gives the machine-detected speech inside such gaps, and `stats/whisper_dropped_blocks.csv` lists them.
- **Source and overlap are confounded:** Tamasha, a reality show, holds about 68% of all machine-estimated overlap hours.
- **Speaker leakage:** inside Tamasha, splits are episode-disjoint but not speaker-disjoint, because the cast recurs.
- **Selection bias:** test windows were selected using pyannote's own overlap estimate, so benchmarking pyannote on them is biased. 30% of the windows were picked at random to reduce this.
- **Sortformer cap:** Sortformer (`nvidia/diar_streaming_sortformer_4spk-v2.1`) finds at most 4 speakers.

## Licence and use

The source audio belongs to its YouTube creators and is not redistributed. These annotations are released for research. Get the audio from YouTube yourself, following YouTube's terms. If you are a rights holder and want a video removed from the list, contact the authors.

## Evaluation

```
python tools/score.py diar --ref gold --hyp pyannote --corpus <folder containing test_set>
```

`score.py` reports DER (collar 0, overlap scored), DER on overlap and non-overlap regions, JER, WER and cpWER. Results are broken down pooled, by source and by overlap bin.
