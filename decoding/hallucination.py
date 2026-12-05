"""Post-decode filters for Whisper prompt echoes that look like Skykings.

Whisper used to write its initial_prompt ("Skyking, Skyking, do not answer.")
back over noise, often at conf 0.0 with no codeword/time/authentication. A
false Skyking alert is the worst failure. ``Decoder.decode`` and
``hfgcs.keyword_alerts.find_matches`` both call these helpers (0.3.4+).
"""

from __future__ import annotations

import re
from typing import Optional, Sequence

# A real Skyking codeword is one or two spoken words (e.g. "BRAVO FORCE"), not a
# phonetic body. Longer "codewords" are almost always misparsed EAM characters.
MAX_CODEWORD_WORDS = 3

ROUTINE_PATTERNS = (
    re.compile(r"\bstanding by for traffic\b", re.I),
    re.compile(r"\bstand by for traffic\b", re.I),
    re.compile(r"\bget in by the traffic\b", re.I),  # ASR garble of "standing by"
    re.compile(r"\bradio check\b", re.I),
    re.compile(r"\btest count\b", re.I),
    re.compile(r"\bhow copy\b", re.I),
    re.compile(r"\bhow do you read\b", re.I),
)


# Caption phrases Whisper learned from video subtitles and writes over noise, often glued onto
# real traffic ("Bon Appetit! This is Sandburg, Sandburg, standing by for traffic"). In the
# decodes of 2026-10-26 to 11-08: "subs by www.zeoranger.co.uk" in 12 recordings, "thank you
# for watching" in 9, "bon appetit(e)" in 8, "bonjour" in 7. Not "thank you (very much)":
# operators do say it ("lima charlie as well, thank you very much").
STOCK_PHRASES = (
    "thank you for watching",
    "thank you so much for watching",
    "thanks for watching",
    "please subscribe and share",
    "please subscribe",
    "like and subscribe",
    "subs by www zeoranger co uk",
    "www zeoranger co uk",
    "bon appetit",
    "bon appetite",
    "bonjour",
)
_STOCK_KEYS = frozenset(re.sub(r"[^a-z0-9]", "", p) for p in STOCK_PHRASES)
_STOCK_MAX_WORDS = max(len(p.split()) for p in STOCK_PHRASES) + 2  # Whisper may split ".co.uk"


def _norm_word(word) -> str:
    return re.sub(r"[^a-z0-9]", "", str(word or "").lower())


def strip_stock_phrases(result: dict) -> dict:
    """Remove the words of :data:`STOCK_PHRASES` from an ASR result and keep everything else.

    Matching ignores case, spaces and punctuation, so "Thank You For Watching!" and
    "www .zeoranger .co .uk" match. Segments lose those words (and their text is rebuilt);
    a segment left empty is dropped. Pure: returns ``result`` itself when nothing matches,
    else a copy with ``stock_phrases_removed`` (the number of words taken out)."""
    words = list(result.get("words") or [])
    norm = [_norm_word(w.get("word")) for w in words]
    drop: set[int] = set()
    i = 0
    while i < len(words):
        longest, acc = 0, ""
        if norm[i]:
            for j in range(i, min(len(words), i + _STOCK_MAX_WORDS)):
                acc += norm[j]
                if acc in _STOCK_KEYS:
                    longest = j - i + 1
        if longest:
            drop.update(range(i, i + longest))
            i += longest
        else:
            i += 1
    return _drop_words(result, drop, "stock_phrases_removed")


def _drop_words(result: dict, drop: set[int], note: str) -> dict:
    """``result`` without the words at ``drop`` (segments re-spanned, empty ones removed, texts
    rebuilt), with ``note`` = how many went. ``result`` itself when ``drop`` is empty."""
    if not drop:
        return result
    words = list(result.get("words") or [])
    old_to_new, kept = {}, []
    for k, w in enumerate(words):
        if k not in drop:
            old_to_new[k] = len(kept)
            kept.append(w)
    segments = []
    for seg in result.get("segments") or []:
        span = seg.get("word_span")
        if not span:
            segments.append(seg)
            continue
        idx = [old_to_new[k] for k in range(span[0], span[1] + 1) if k in old_to_new]
        if not idx:
            continue
        if len(idx) == span[1] - span[0] + 1:
            segments.append({**seg, "word_span": [idx[0], idx[-1]]})
        else:
            text = " ".join(str(kept[k].get("word", "")).strip() for k in idx)
            segments.append({**seg, "word_span": [idx[0], idx[-1]], "text": text})
    out = dict(result)
    out["words"] = kept
    out["segments"] = segments
    out["text"] = " ".join(str(w.get("word", "")).strip() for w in kept)
    out[note] = len(drop)
    return out


# Whisper recites its hotwords over noise: small.en the head of the list ("Mainsail Alpha"),
# large-v3-turbo the tail ("X-ray Yankee Zulu"), after "out", before "All stations", and in
# place of the audio a clip no longer has. The first recited word came at probability 0.002 or
# less; the lowest spoken "X" of an "X-ray" in the same 16 decodes was 0.07.
RECITAL_MAX_PROB = 0.05
RECITAL_TAIL = 3  # a recital starts at the first hotword or at one of the last three
RECITAL_ALONE_GAP_S = 5.0  # one recited word alone counts only this long after the word before
# The phonetic list Whisper recites over silence. Station and voice names may
# sit after this block in the full hotword list; recital matching still anchors
# at Mainsail and at the NATO tail so "Mainsail Alpha" and "X-ray Yankee Zulu"
# keep being stripped.
_NATO_RECITAL = (
    "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima "
    "mike november oscar papa quebec romeo sierra tango uniform victor whiskey "
    "x-ray yankee zulu"
).split()


def _nothing_speaking(words: Sequence[dict], norm: Sequence[str], prev: Optional[int], i: int) -> bool:
    """Word ``i`` stands where no one can be speaking: first of all, right after "out", or
    ``RECITAL_ALONE_GAP_S`` after the word before it (``prev``)."""
    if prev is None or norm[prev] == "out":
        return True
    start, end = words[i].get("start"), words[prev].get("end")
    return start is not None and end is not None and float(start) - float(end) >= RECITAL_ALONE_GAP_S



def _recital_start_indices(hot: list[str]) -> tuple[set[int], set[int]]:
    """Return (run-start indices, one-word-eligible start indices) for ``hot``.

    Starts always include index 0 and the last ``RECITAL_TAIL`` of the full
    list. They also include "mainsail" and the last ``RECITAL_TAIL`` of any
    contiguous NATO run, so a longer station/voice suffix does not hide the
    phonetic recitals 0.4 already strips.
    """
    starts = {0, *range(max(0, len(hot) - RECITAL_TAIL), len(hot))}
    one_word = set(range(max(0, len(hot) - RECITAL_TAIL), len(hot)))
    nato = {_norm_word(w) for w in _NATO_RECITAL}
    i = 0
    while i < len(hot):
        if hot[i] == _norm_word("mainsail"):
            starts.add(i)
        if hot[i] in nato:
            j = i
            while j < len(hot) and hot[j] in nato:
                j += 1
            tail = set(range(max(i, j - RECITAL_TAIL), j))
            starts |= tail
            one_word |= tail
            i = j
            continue
        i += 1
    return starts, one_word


def strip_hotword_recital(result: dict, hotwords: Sequence[str]) -> dict:
    """Remove the hotwords Whisper recited from an ASR result (``hotwords``: the list the decode
    was given, in order; ``asr.hotword_list``).

    A recital is a run of words that follows the hotword list in order, starts at its first
    word or at one of its last ``RECITAL_TAIL``, and whose first word has a probability under
    ``RECITAL_MAX_PROB``. When the list also has station or voice names after the NATO
    alphabet, a run may also start at "Mainsail" or at the last ``RECITAL_TAIL`` NATO
    words, so "Mainsail Alpha" and "X-ray Yankee Zulu" are still stripped. Two words or
    more always count ("X-ray Yankee", "Mainsail Alpha"). One alone ("X-ray") counts only
    where nothing can be speaking: at the very start, right after "out", or
    ``RECITAL_ALONE_GAP_S`` after the word before. Runs may repeat. Segments are
    rebuilt as in ``strip_stock_phrases``; the output records ``hotword_recital_removed``.
    Pure: returns ``result`` itself when nothing matches."""
    hot = [_norm_word(h) for h in hotwords]
    hot = [h for h in hot if h]
    words = list(result.get("words") or [])
    if len(hot) < 2 or not words:
        return result
    norm = [_norm_word(w.get("word")) for w in words]
    starts, one_word_starts = _recital_start_indices(hot)

    def match(i: int, k: int) -> int:
        """Words used at ``i`` for hotword ``k`` (0 = no match). "X-ray" comes as "X", "-ray";
        "Yankees" passes for Yankee."""
        if i >= len(words):
            return 0
        if norm[i] == hot[k] or (norm[i] == hot[k] + "s"):
            return 1
        if i + 1 < len(words) and norm[i] and norm[i] + norm[i + 1] == hot[k]:
            return 2
        return 0

    drop: set[int] = set()
    i = 0
    while i < len(words):
        run = 0
        if norm[i] and float(words[i].get("probability") or 0.0) < RECITAL_MAX_PROB:
            for k in sorted(starts):
                j, items = i, 0
                while k + items < len(hot) and (used := match(j, k + items)):
                    j += used
                    items += 1
                if items >= 2:
                    run = j - i
                elif items == 1:
                    prev = next((p for p in range(i - 1, -1, -1) if p not in drop), None)
                    if k in one_word_starts and _nothing_speaking(words, norm, prev, i):
                        run = j - i
                if run:
                    break
        if run:
            drop.update(range(i, i + run))
            i += run
        else:
            i += 1
    return _drop_words(result, drop, "hotword_recital_removed")


def codeword_value(rec: dict) -> str:
    cw = rec.get("codeword")
    if isinstance(cw, dict):
        return str(cw.get("value") or "")
    return str(cw or "")


def is_routine_traffic(rec: dict) -> bool:
    """Callsign + standing-by / radio-check phrasing: log, do not alert."""
    text = rec.get("transcript") or rec.get("text") or ""
    return any(p.search(text) for p in ROUTINE_PATTERNS)


def suppress_weak_skyking(rec: dict) -> dict:
    """Downgrade a Skyking that cannot be a real read to ``other``.

    Rules (any one is enough):
    - no codeword value;
    - missing both time and authentication;
    - codeword longer than MAX_CODEWORD_WORDS (misparsed EAM body);
    - confidence below 0.2 with no codeword characters that look like a name.
    """
    if rec.get("type") != "skyking":
        return rec
    flags = set(rec.get("flags") or [])
    cw = codeword_value(rec)
    conf = float(rec.get("confidence") or 0)
    # "no codeword key at all" is not weak: keyword-alert fixtures and older
    # documents omit it. Weak = parser said missing_codeword, empty value,
    # missing time+auth, or a codeword that is clearly an EAM body.
    no_cw = "missing_codeword" in flags or ("codeword" in rec and not cw)
    weak = (
        no_cw
        or {"missing_time", "missing_authentication"} <= flags
        or (cw and len(cw.split()) > MAX_CODEWORD_WORDS)
        or (conf < 0.2 and no_cw)
    )
    if not weak:
        return rec
    out = dict(rec)
    out["type"] = "other"
    out["flags"] = list(flags | {"suppressed_hallucination", "suppressed_skyking"})
    out["suppressed_from"] = "skyking"
    return out


def suppress_empty_eam(rec: dict) -> dict:
    """An EAM with no preamble, no body and no EAM procedure words is noise."""
    if rec.get("type") != "eam":
        return rec
    text = (rec.get("transcript") or rec.get("text") or "").lower()
    has_proc = "all stations" in text or "message" in text
    if rec.get("body") or rec.get("preamble") or has_proc:
        return rec
    out = dict(rec)
    out["type"] = "other"
    out["flags"] = list(set(rec.get("flags") or []) | {"suppressed_hallucination", "suppressed_eam"})
    out["suppressed_from"] = "eam"
    return out


def filter_records(records: Sequence[dict], *, suppress: bool = True) -> list[dict]:
    out = []
    for r in records:
        if suppress:
            r = suppress_weak_skyking(r)
            r = suppress_empty_eam(r)
        out.append(r)
    return out


def filter_asr_segments(
    result: dict,
    *,
    max_no_speech: Optional[float] = 0.75,
    min_logprob: Optional[float] = -0.3,
    min_word_prob: Optional[float] = None,
) -> dict:
    """Drop ASR segments that look like prompt echoes (high no_speech_prob,
    low avg_logprob). Words belonging to dropped segments are removed and
    word_span indices are rebuilt. Pure; does not need silero."""
    if max_no_speech is None and min_logprob is None and min_word_prob is None:
        return result
    segs = list(result.get("segments") or [])
    words = list(result.get("words") or [])
    keep_idx: set[int] = set()
    new_segs = []
    for s in segs:
        nsp = float(s.get("no_speech_prob") or 0)
        lp = float(s.get("avg_logprob") or 0)
        span = s.get("word_span")
        drop = False
        if max_no_speech is not None and min_logprob is not None:
            drop = nsp >= max_no_speech and lp < min_logprob
        if not drop and min_word_prob is not None and span:
            chunk = words[span[0] : span[1] + 1]
            if chunk and max(float(w.get("probability") or 0) for w in chunk) < min_word_prob:
                drop = True
        if drop:
            continue
        if span:
            keep_idx.update(range(span[0], span[1] + 1))
        new_segs.append(s)
    if len(new_segs) == len(segs):
        return result
    # rebuild words + spans
    old_to_new = {}
    new_words = []
    for i, w in enumerate(words):
        if i in keep_idx:
            old_to_new[i] = len(new_words)
            new_words.append(w)
    rebuilt = []
    for s in new_segs:
        span = s.get("word_span")
        if not span:
            rebuilt.append(s)
            continue
        mapped = [old_to_new[i] for i in range(span[0], span[1] + 1) if i in old_to_new]
        ns = dict(s)
        ns["word_span"] = [mapped[0], mapped[-1]] if mapped else None
        rebuilt.append(ns)
    out = dict(result)
    out["segments"] = rebuilt
    out["words"] = new_words
    out["text"] = " ".join(w.get("word", "") for w in new_words)
    out["dropped_by_filter"] = len(segs) - len(new_segs)
    return out


def skyking_alert_ok(
    rec: dict,
    *,
    min_confidence: float = 0.25,
    require_codeword: bool = True,
    require_time_or_auth: bool = True,
    vote_agreed: Optional[bool] = None,
    cross_channel: Optional[bool] = None,
) -> tuple[bool, str]:
    """Proposed alert gate. Returns (alert?, reason).

    Alert only when type is skyking, a short codeword is present, confidence is
    at least ``min_confidence``, and either the vote passes agreed on the
    codeword or another frequency saw the same message (``cross_channel``).
    Single-channel + low confidence -> unconfirmed (log, no alert).
    """
    if rec.get("type") != "skyking":
        return False, "not_skyking"
    if is_routine_traffic(rec):
        return False, "routine_traffic"
    flags = set(rec.get("flags") or [])
    if "suppressed_hallucination" in flags:
        return False, "suppressed"
    cw = codeword_value(rec)
    if require_codeword:
        if cw and len(cw.split()) > MAX_CODEWORD_WORDS:
            return False, "no_or_long_codeword"
        if "missing_codeword" in flags or ("codeword" in rec and not cw):
            return False, "no_or_long_codeword"
        if not cw:
            # No parser codeword field: require non-preamble content in the transcript.
            text = (rec.get("transcript") or "").lower()
            stripped = re.sub(
                r"\b(skyking|sky|king|do|not|answer|,|\.)\b", " ", text
            )
            if len(re.findall(r"[a-z0-9]+", stripped)) < 2:
                return False, "no_or_long_codeword"
    conf = float(rec.get("confidence") or 0)
    if require_time_or_auth and {"missing_time", "missing_authentication"} <= flags:
        return False, "missing_time_and_auth"
    if conf < min_confidence:
        if vote_agreed or cross_channel:
            return True, "boosted_by_agreement"
        return False, "unconfirmed_low_conf"
    if vote_agreed is False and cross_channel is False:
        return False, "disagreed_single_channel"
    if vote_agreed or cross_channel or conf >= min_confidence:
        return True, "ok"
    return False, "unconfirmed"
