"""category_rules.py - the corpus category rule, importable without side effects.

Used by categories.py (weekly report) and annotation/weekend_review/frame.py (sampling frame),
so both always assign the same category to a recording.

Inputs are the full-stage screening values of one recording:
    channel_title   channels.title
    overlap_ratio   screening.overlap_ratio  (overlap seconds / diarized SPEECH seconds, not / duration)
    music_ratio     screening.music_ratio
    urdu_frac       screening.urdu_hindi_frac
"""

CATEGORIES = ("main_overlap", "secondary_overlap", "diversity", "review", "release_anchor", "unscreened")

MUSIC_REVIEW = 0.20  # more music than this -> review
URDU_REVIEW = 0.80  # less Urdu(+Hindi) than this -> review
MAIN_OVERLAP = 0.15  # overlap / speech
SECONDARY_OVERLAP = 0.05


def category(channel_title, overlap_ratio, music_ratio, urdu_frac):
    if overlap_ratio is None:
        return "unscreened"
    if (music_ratio or 0) > MUSIC_REVIEW or (urdu_frac or 0) < URDU_REVIEW:
        return "review"
    if "VOA" in (channel_title or ""):
        return "release_anchor"
    if overlap_ratio >= MAIN_OVERLAP:
        return "main_overlap"
    if overlap_ratio >= SECONDARY_OVERLAP:
        return "secondary_overlap"
    return "diversity"
