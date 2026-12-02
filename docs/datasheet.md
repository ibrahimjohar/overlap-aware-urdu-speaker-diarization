# Datasheet: Overlap-aware conversational Urdu dataset (v0.1, December 2026)

Written in the "Datasheets for Datasets" format. Every number below was computed by `sourcing/corpus_stats.py` and `sourcing/build_release.py` on 2 December 2026. Anything marked *pending* depends on the human annotation due 3 December.

## 1. Motivation

- **Why it was built.** Public Urdu speech data has little natural conversation and almost no overlapping speech: several people talking at once, as on talk shows, reality TV and podcasts. Speaker diarization and transcription systems fail most in exactly that situation. After auditing CONVURL (an audit by Ukkashah and Areeba, with findings in the FYP-I report), the team decided to build a new, overlap-rich corpus from YouTube instead of extending CONVURL.
- **Intended research.** Speaker diarization with overlap, speaker-attributed transcription, and, in FYP-II, comparing attention-based and state-space model architectures and machine unlearning of overlapped regions.
- **Creators.** Ibrahim Johar Farooqi, Areeba Hasnain and Syed Ukkashah Ahmed, with supervisors Dr. Muhammad Yaseen Khan and Dr. Muhammad Rafi. Final year project, BS Artificial Intelligence, FAST-NUCES Karachi. There is no external funding.

## 2. Composition

**Collected corpus (audio held locally, not released):** 258 YouTube videos totalling 304.8 h, published between February 2017 and November 2026. Machine-estimated overlapping speech is **27.4 h**, measured directly in the pyannote speaker timelines.

| Source | Channels | Videos | Hours | Share of hours | Machine overlap h | Share of overlap |
|---|---|---|---|---|---|---|
| Tamasha (reality TV) | 1 | 87 | 106.3 | 35% | 18.7 | 68% |
| Triple Trouble Podcast | 1 | 13 | 31.2 | 10% | 3.8 | 14% |
| Other (news, talk shows, podcasts, PTV archive, events) | 19 | 158 | 167.2 | 55% | 4.9 | 18% |

The largest "other" channels are Raftar (26.7 h), Junaid Akram (24.9 h), PTV Home (21.8 h), GNN (14.4 h), PTV News (11.7 h), 92 News HD (11.2 h) and The Pakistan Experience (10.1 h).

Machine-estimated speakers per recording: Tamasha mean 16 (range 8 to 29), Triple Trouble 4.6 (4 to 5), other 6.1 (2 to 38).

**Released items (annotations only):**
- **402 automatic excerpts** of 5 minutes each, **33.5 h** in total: Tamasha 164 (13.67 h), Triple Trouble 91 (7.58 h), other 147 (12.25 h).
  - Each has a speaker timeline (RTTM), word-level and turn-level transcripts, and overlap intervals.
  - By machine overlap fraction: 0–10%: 8.42 h; 10–30%: 13.33 h; 30–60%: 10.42 h; over 60%: 1.33 h.
- **54 test windows** of 1 minute each, verified by humans (*pending*): Tamasha 22, Triple Trouble 16, other 16.
  - Each has pyannote and Sortformer speaker timelines and a Whisper draft; corrected gold labels are *pending*.
  - 15 windows are labelled by two annotators independently.

**Splits:**

| Split | Excerpts | Hours | Videos | Channels | Mean machine overlap |
|---|---|---|---|---|---|
| train | 234 | 19.50 | 178 | 16 | 0.23 |
| dev | 28 | 2.33 | 19 | 4 | 0.27 |
| test | 140 | 11.67 | 43 | 10 | 0.28 |
| test windows (verified) | 54 | 0.90 | — | — | — |

Within test, the Triple Trouble Podcast (7.58 h) is held out whole as an out-of-domain set. The other 4.09 h of test are excerpts from the videos that supply test windows.

**Language:** Urdu, with code-switching into English (not measured). Script: Urdu (Perso-Arabic).

**Personal information:** speakers are public figures, TV participants and podcast hosts appearing in publicly posted videos. The release holds no audio and no speaker names. Speaker labels are anonymous machine IDs (`SPEAKER_NN`) scoped to one recording. Speaker embeddings (voice prints) are kept internal and not released.

## 3. Collection process

- **Finding and screening videos.** Videos were found through keyword and channel searches with the YouTube Data API (`s00`–`s03`). Licence evidence was recorded (`s04`). Audio was downloaded with yt-dlp at a polite rate, never bypassing YouTube's sign-in or bot checks (`s05`).
- **Automatic screening (`s06`).** This checked speech, music and language share, then ran pyannote diarization on each video. Each video was then put in a category by machine overlap: main_overlap 76 videos, secondary_overlap 48, diversity 118, review 9, release_anchor 1, unscreened 6.
- **Overlap-rich sources were chosen on purpose:** Tamasha for heavy overlap, Triple Trouble for natural podcast overlap. News, talk shows and archive programmes were added for diversity.
- **Time frame.** Collection ran from October to November 2026. Processing ended 2 December 2026.

## 4. Preprocessing and labelling

The full rules are in `docs/preprocessing_rules.md` and `docs/preprocessing.json`. In short:

- **Audio:** 16 kHz mono 16-bit WAV. Excerpts are 5 minutes long and skip the first and last 120 s of each video. Test windows are 60 s. Nothing else is changed in the audio.
- **Speaker timelines:** `pyannote/speaker-diarization-community-1`.
- **Transcripts:** Whisper large-v3, with language Urdu, beam 5, no voice-activity filter and no conditioning on previous text. Each word goes to the speaker it overlaps most. Turns split at gaps over 1.5 s. A turn gets `[LOW CONFIDENCE]` if its mean word probability is below 0.7. This flags 6% of turns in other sources, 14% in Triple Trouble and 19% in Tamasha.
- **Second diarizer (test windows):** NVIDIA Streaming Sortformer v2.1, which finds at most 4 speakers.
- **Human verification (test windows):** three annotators correct the speaker boundaries and transcripts in Audacity, following the annotation guide. Overlapping speech gets one line per speaker, and unclear words are marked `<unclear>`.
- **Test window selection:** 70% of windows have the highest machine overlap (capped at 75% overlap) and 30% are random.

## 5. Quality and known errors

- **Automatic labels are not ground truth.** All overlap figures outside the test windows are machine estimates.
- **Whisper limits:**
  - Whisper outputs one stream of text, so in overlap the quieter speaker's words are mostly lost.
  - Whisper also dropped whole ~30-second blocks of speech. Across the 402 excerpts this is 117 gaps, about 0.96 h of machine-detected speech (50.7 min of it in Tamasha, in 75 excerpts). In the test windows, 8 of 54 drafts are affected.
  - The manifest field `whisper_dropped_speech_s` flags each affected item.
- **Diarizer disagreement:** pyannote and Sortformer disagree substantially on the test windows. Taking pyannote as the reference, Sortformer's DER is 35%, and 42% on Tamasha. Speech and overlap amounts agree closely; the speaker count differs, mostly because Sortformer is capped at 4 speakers.
- **Measured accuracy against human labels** (DER, WER, cpWER, inter-annotator agreement): *pending*, reported in `test_windows/scores/`.
- **Selection bias:** test windows were chosen with pyannote's own overlap estimate, which biases a benchmark of pyannote on them. The random 30% and the Sortformer comparison reduce this.

## 6. Leakage and splits

- **Split design:** splits are disjoint by episode for Tamasha and by whole channel for the other sources. Every video that supplies a test window is in test, and the check confirms none are outside it.
- **Voice-level check:** speaker embeddings (`pyannote/wespeaker-voxceleb-resnet34-LM`) were compared across splits.
  - Out of 1,286 speaker embeddings, 368 cross-split pairs reach a cosine similarity of 0.70 or more, and most of those are Tamasha cast and hosts.
  - 26 pairs at that level come from different channels; listening checks are *pending*.
- **Known leak:** inside Tamasha, splits are episode-disjoint but not speaker-disjoint.

## 7. Uses

- **Intended uses:**
  - training and fine-tuning diarization and speaker-attributed ASR models on the automatic labels;
  - evaluating them only on the verified test windows and the out-of-domain set;
  - unlearning experiments that use the overlap intervals.
- **Not intended for:**
  - identifying real people, or building voice prints of named individuals;
  - judging how well any system works on Urdu in general, since domains are limited to broadcast, reality TV and podcasts, and telephone, meetings, far-field speech and children are absent;
  - treating automatic labels as ground truth.
- **Balance:** source and overlap are confounded, because high overlap comes almost entirely from Tamasha. Sample training data by source and overlap bin, and report results per source and per overlap bin.

## 8. Distribution and licence

- **Tier C release:** annotations, video IDs, timestamps, the evaluation code and a download script. No audio is redistributed; the audio belongs to its YouTube creators. Users download it themselves under YouTube's terms with `tools/download_audio.py`.
- **Takedown:** creators can ask for a video to be removed from the list.
- **Format:** JSON Lines, CSV, RTTM, TSV and UTF-8 text. Checksums are in `SHA256SUMS.txt`.

## 9. Maintenance

- **Maintainers:** the project team (FAST-NUCES, 2026–2027).
- **Takedowns:** handled through `takedowns` in the provenance database (`s12_maintenance.py`).
- **Planned for FYP-II:**
  - 5 to 10 hours of verified data;
  - consistent speaker IDs across episodes;
  - re-transcribing the blocks Whisper dropped;
  - more non-reality overlap sources, such as TPR Pod and other podcasts.
