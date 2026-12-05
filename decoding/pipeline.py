"""Audio clip -> broadcast records, with the default decoding policy.

Default (``DecodeConfig()``), decoding 0.4.1 (docs/decoding.md "Two-pass transcription" and
"Careful pass on a larger model"):
  1. fast pass on every clip (``decoding.two_pass``), on ``FAST_MODEL`` (small.en): the careful
     config with ``fast_overrides()`` (that model, no hotwords, temperature 0 only), then
     ``snap_words`` and the parser. Its coverage repair runs only where its copy is kept
     (``defer_fast_repair``): the windows are decoded without it and repaired only when
     they do not call the careful pass, which gives the copy a repair in one go would;
  2. careful pass, only when the fast copy has a Skyking record, an EAM record with a body or
     a long run of spelled characters (``two_pass.careful_trigger``): ``careful_asr()``, which
     is ``AsrConfig`` on ``CAREFUL_MODEL`` (large-v3-turbo, int8; VAD off, no previous-text
     conditioning, no initial prompt, hotwords without Skyking, the temperature fallback,
     bp_norm, twice the wall-time budget). A decode unloads any other model first, so one
     model is in memory at a time. Where the careful pass runs, its copy replaces the fast
     one. Hotwords the model recited over noise are taken out of every pass that has them
     (``strip_hotword_recital``);
  3. second pass, off by default while the careful pass runs the larger model
     (``DecodeConfig.vote``; on with ``second_pass=True`` or a small.en careful pass): when the
     kept copy's EAM has ``reads_agree_ratio < 0.3`` (``vote.needs_second_pass``), decode again
     with the two ``vote.SECOND_PASS_PASSES`` (on top of the careful config) and replace the
     body with the 3-way character vote (flag ``second_pass_vote``);
  4. hallucination suppress (weak Skykings / empty EAMs);
  5. preamble fusion stays off (neutral on the eval).
``fast_pass=False`` is the careful pass on every clip. ``careful_asr("small.en", "float32")``
as ``asr`` with ``fast_overrides()`` is the 0.3.5 policy (one model).
The ASR stack is imported lazily, so this module imports without faster-whisper installed.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Optional, Sequence

from .asr import AsrConfig, Transcriber, hotword_list, same_model
from .eam_parser import parse_transcript
from .hallucination import filter_records, strip_hotword_recital, strip_stock_phrases
from .preamble import fuse_preamble
from .snap import snap_words
from .two_pass import FAST_OVERRIDES, careful_trigger, copy_kinds, copy_score, spelled_run
from .vote import AGREE_THRESHOLD, SECOND_PASS_PASSES, apply_vote, needs_second_pass

# Models (docs/decoding.md "Careful pass on a larger model", decoding 0.4). The fast pass looks
# at every clip and only has to notice a message, so it stays on the small model. The careful
# pass, and the vote passes built on it, read the message: they run a larger model.
FAST_MODEL = "small.en"
FAST_COMPUTE_TYPE = "float32"
CAREFUL_MODEL = "large-v3-turbo"
# int8: the float32 weights of large-v3-turbo take over 5 GB, more than the decode unit's limit.
CAREFUL_COMPUTE_TYPE = "int8"
# Wall-time budget of a pass on the larger model, x the clip length (``AsrConfig.max_rtf``; 2 for
# small.en). On weak audio it decodes windows several times over and took 1.4-3.8x the clip on
# hilltop, and at 2x it ran out before the coverage repair (recording 4173: four word-free
# stretches left as they were). Fast pass 2x + careful pass 4x stays inside the worker's 10x kill.
CAREFUL_MAX_RTF = 4.0


def careful_asr(
    model: str = CAREFUL_MODEL, compute_type: str = CAREFUL_COMPUTE_TYPE, **overrides
) -> AsrConfig:
    """The careful pass's config: ``AsrConfig`` on the larger model, with ``CAREFUL_MAX_RTF``.
    Hotwords stay on: without them large-v3-turbo wrote weak reads as digits and English (16
    clips: body CER 0.15 against 0.07). ``careful_asr("small.en", "float32")`` is the 0.3.5
    careful pass."""
    base = {"model": model, "compute_type": compute_type}
    if model != FAST_MODEL:
        base["max_rtf"] = CAREFUL_MAX_RTF
    return AsrConfig(**{**base, **overrides})


def fast_overrides(model: str = FAST_MODEL, compute_type: str = FAST_COMPUTE_TYPE) -> dict:
    """What the fast pass changes on the careful config: ``two_pass.FAST_OVERRIDES``, its model
    and the usual wall-time budget (the 0.3.5 fast pass, same ASR cache key)."""
    return {**FAST_OVERRIDES, "model": model, "compute_type": compute_type, "max_rtf": AsrConfig().max_rtf}


@dataclass
class DecodeConfig:
    # The careful pass, and the base the vote passes override.
    asr: AsrConfig = field(default_factory=careful_asr)
    snap: bool = True
    # Two-pass transcription: a fast literal pass (asr + fast_overrides) on every clip, the
    # careful ``asr`` pass only where it shows a message (two_pass.careful_trigger).
    fast_pass: bool = True
    fast_overrides: dict = field(default_factory=fast_overrides)
    # Coverage repair of the fast copy only where that copy is kept (False: inside the fast pass).
    defer_fast_repair: bool = True
    # The vote second pass. None = on when the careful pass runs ``FAST_MODEL`` (small.en, which
    # it was measured on), off on a larger model: its two extra passes there are not measured,
    # and at ``CAREFUL_MAX_RTF`` each they do not fit the worker's wall-time cap (recording 4176:
    # 1756 s for a 123 s clip with the vote, 14x). True / False force it.
    second_pass: Optional[bool] = None
    second_pass_threshold: float = AGREE_THRESHOLD
    second_pass_passes: tuple = SECOND_PASS_PASSES
    preamble_fusion: bool = False

    def vote(self) -> bool:
        """Whether the vote second pass runs (``second_pass``, or its default for this model)."""
        if self.second_pass is not None:
            return self.second_pass
        return self.asr.model == FAST_MODEL

    def fast_asr(self) -> AsrConfig:
        """The fast pass's config, coverage repair included: a kept fast copy is this decode."""
        return replace(self.asr, **self.fast_overrides)

    def fast_repair(self) -> str:
        """``deferred`` (repair only a fast copy that is kept), ``inline`` (repair inside the fast
        pass) or ``off`` (the fast config has no coverage repair, or decodes in chunks)."""
        f = self.fast_asr()
        if not f.gap_repair_s or f.chunk_s:
            return "off"
        return "deferred" if self.defer_fast_repair else "inline"


def main_eam(records: Sequence[dict]) -> Optional[dict]:
    """The EAM record the second pass works on: the one with the longest body."""
    eams = [r for r in records if r.get("type") == "eam" and r.get("body")]
    return max(eams, key=lambda r: len(r["body"])) if eams else None


def _words(words: list, snap: bool) -> list:
    return snap_words(words) if snap else words


def _parse(words: list, snap: bool) -> list[dict]:
    return parse_transcript(_words(words, snap))


class Decoder:
    """``transcribe`` may be injected (tests, caching); it is called as
    ``transcribe(asr_config, audio, day_callsigns) -> {"words": [...], ...}``. So may ``repair``,
    called as ``repair(asr_config, audio, day_callsigns, first)`` for the deferred coverage repair
    of the fast copy: ``first`` is ``transcribe``'s output for ``asr_config`` without repair, and
    the result is what ``transcribe(asr_config, ...)`` returns (``asr.Transcriber.repair``). With
    ``transcribe`` injected and no ``repair``, ``transcribe(asr_config, ...)`` is called instead."""

    def __init__(
        self,
        cfg: Optional[DecodeConfig] = None,
        transcribe: Optional[Callable] = None,
        repair: Optional[Callable] = None,
    ):
        self.cfg = cfg or DecodeConfig()
        self._transcribers: dict[str, Transcriber] = {}
        self._raw = transcribe or self._asr
        if repair is None and transcribe is not None:
            repair = lambda cfg, audio, day, first: transcribe(cfg, audio, day)  # noqa: E731
        self._raw_repair = repair or self._asr_repair

    def _transcribe(self, cfg: AsrConfig, audio: Path, day_callsigns: Sequence[str]) -> dict:
        # Whisper's caption phrases ("Thank you for watching!") and its recital of the hotwords
        # ("X-ray Yankee Zulu" over noise) go before anything parses them.
        out = strip_stock_phrases(self._raw(cfg, audio, day_callsigns))
        return strip_hotword_recital(out, hotword_list(cfg, day_callsigns))

    def _transcriber(self, cfg: AsrConfig) -> Transcriber:
        key = cfg.key()
        if key not in self._transcribers:
            # Share a loaded model with any transcriber of the same model and compute type.
            other = next((t for t in self._transcribers.values() if same_model(t.cfg, cfg)), None)
            self._transcribers[key] = Transcriber(cfg, share_with=other)
        return self._transcribers[key]

    def _one_model(self, cfg: AsrConfig) -> None:
        """Unload every model but ``cfg``'s, before a decode with ``cfg``. The careful pass runs a
        larger model than the fast pass, and hilltop has no room for both (the fast copy is not
        needed again once the careful pass starts). Over a list of clips each switch loads its
        model again: a few seconds for small.en, about 20 s for large-v3-turbo."""
        dropped = False
        for t in self._transcribers.values():
            if not same_model(t.cfg, cfg) and t.unload():
                dropped = True
        if dropped:
            import gc

            gc.collect()

    def _asr(self, cfg: AsrConfig, audio: Path, day_callsigns: Sequence[str]) -> dict:
        self._one_model(cfg)
        return self._transcriber(cfg).transcribe(Path(audio), day_callsigns)

    def _asr_repair(self, cfg: AsrConfig, audio: Path, day_callsigns: Sequence[str], first: dict) -> dict:
        self._one_model(cfg)
        return self._transcriber(cfg).repair(Path(audio), first, day_callsigns)

    def _read_fast(self, raw: dict) -> tuple:
        """A fast copy as the trigger sees it: ``(asr output, records, spelled_run, trigger)``."""
        out = strip_stock_phrases(raw)
        words = _words(out["words"], self.cfg.snap)
        recs = parse_transcript(words)
        spelled = spelled_run(words)
        return out, recs, spelled, careful_trigger(recs, spelled)

    def _first_copy(self, audio: Path, day_callsigns: Sequence[str]) -> tuple:
        """Steps 1-2: ``(asr output, records, its AsrConfig, fast_pass info, passes run)``."""
        c = self.cfg
        info = fast_pass_info(c)
        if not c.fast_pass:
            careful = self._transcribe(c.asr, audio, day_callsigns)
            return careful, _parse(careful["words"], c.snap), c.asr, info, 1
        fast_cfg = c.fast_asr()
        repair = info["repair"]
        if repair == "deferred":
            # The windows without coverage repair; repair only a copy that does not call the
            # careful pass (repair runs after the windows, so the result is the same).
            raw = self._raw(replace(fast_cfg, gap_repair_s=None), audio, day_callsigns)
            fast, fast_recs, spelled, trigger = self._read_fast(raw)
            info.update(repaired=trigger is None, asr_seconds=raw.get("asr_seconds"))
            if trigger is None:
                raw = self._raw_repair(fast_cfg, audio, day_callsigns, raw)
                fast, fast_recs, spelled, trigger = self._read_fast(raw)
                info.update(repair_asr_seconds=raw.get("asr_seconds"))
        else:
            fast, fast_recs, spelled, trigger = self._read_fast(self._raw(fast_cfg, audio, day_callsigns))
            info.update(repaired=repair == "inline", asr_seconds=fast.get("asr_seconds"))
        info.update(
            kinds=sorted(copy_kinds(fast_recs)),
            score=copy_score(fast_recs),
            spelled_run=spelled,
            trigger=trigger,
            careful_ran=False,
            kept="fast",
        )
        if trigger is None:
            return fast, fast_recs, fast_cfg, info, 1
        careful = self._transcribe(c.asr, audio, day_callsigns)
        careful_recs = _parse(careful["words"], c.snap)
        # The careful copy is kept even when skywatch's score prefers the fast one (two_pass).
        info.update(
            careful_ran=True,
            careful_kinds=sorted(copy_kinds(careful_recs)),
            careful_score=copy_score(careful_recs),
            careful_asr_seconds=careful.get("asr_seconds"),
            kept="careful",
        )
        return careful, careful_recs, c.asr, info, 2

    def decode(self, audio: Path, day_callsigns: Sequence[str] = ()) -> dict:
        """Returns ``{records, fast_pass, second_pass, duration_s, asr, decoder_version}``;
        ``asr`` is the raw output of the kept pass (the words the records'
        ``segment.word_start/word_end`` index)."""
        c = self.cfg
        first, records, first_cfg, fast_info, passes = self._first_copy(audio, day_callsigns)
        info = second_pass_info(c)
        info.update(fired=False, passes=passes, asr_seconds=first.get("asr_seconds"))
        rec = main_eam(records)
        if c.vote() and needs_second_pass(rec, c.second_pass_threshold):
            others = []
            extra_s = []
            for overrides, snap in c.second_pass_passes:
                out = self._transcribe(replace(c.asr, **overrides), audio, day_callsigns)
                extra_s.append(out.get("asr_seconds"))
                others.append(main_eam(_parse(out["words"], snap)))
            voted = apply_vote(rec, others)
            records = [voted if r is rec else r for r in records]
            info.update(fired=True, passes=passes + len(others), second_pass_asr_seconds=extra_s)
        if c.preamble_fusion:
            records = [fuse_preamble(r) for r in records]
        # Downgrade prompt-echo Skykings / empty EAMs before the document is written
        # so keyword alerts and the DB never see them as type=skyking / empty eam.
        records = filter_records(records, suppress=True)
        return {
            "records": records,
            "fast_pass": fast_info,
            "second_pass": info,
            "duration_s": first.get("duration_s"),
            "asr": {**first, "config_key": first_cfg.key(), "day_callsigns": list(day_callsigns)},
            "decoder_version": decoder_version(c),
        }


def fast_pass_info(cfg: DecodeConfig) -> dict:
    """Static description of the fast pass (``Decoder`` adds what happened on the clip)."""
    if not cfg.fast_pass:
        return {"enabled": False}
    info = {
        "enabled": True,
        "config_key": cfg.fast_asr().key(),
        "overrides": {k: list(v) if isinstance(v, tuple) else v for k, v in cfg.fast_overrides.items()},
        "careful_config_key": cfg.asr.key(),
        "repair": cfg.fast_repair(),
    }
    if info["repair"] == "deferred":
        info["windows_config_key"] = replace(cfg.fast_asr(), gap_repair_s=None).key()
    return info


def second_pass_tag(cfg: DecodeConfig) -> str:
    """``vote3@0.3`` (n-way character vote at that agreement threshold) or ``off``."""
    if not cfg.vote():
        return "off"
    return f"vote{1 + len(cfg.second_pass_passes)}@{cfg.second_pass_threshold:g}"


def second_pass_info(cfg: DecodeConfig) -> dict:
    """Static description of the second pass (what would run, not whether it did)."""
    return {
        "mode": second_pass_tag(cfg),
        "enabled": cfg.vote(),
        "threshold": cfg.second_pass_threshold,
        "configs": [
            {"config_key": replace(cfg.asr, **o).key(), "overrides": dict(o), "snap": snap}
            for o, snap in cfg.second_pass_passes
        ]
        if cfg.vote()
        else [],
    }


def decoder_version(cfg: DecodeConfig) -> str:
    """``decoding/<pkg>;parser=<schema>;asr=<key>[;fast=<key>[;fast_repair=deferred]];``
    ``second_pass=<vote3@0.3|off>``: ``asr`` is the careful pass's ``AsrConfig.key()``, ``fast``
    the fast pass's (left out when the fast pass is off), ``fast_repair=deferred`` when its
    coverage repair runs only where its copy is kept."""
    from . import __version__
    from .eam_parser import SCHEMA_VERSION

    fast = ""
    if cfg.fast_pass:
        fast = f";fast={cfg.fast_asr().key()}"
        if cfg.fast_repair() == "deferred":
            fast += ";fast_repair=deferred"
    return (
        f"decoding/{__version__};parser={SCHEMA_VERSION};asr={cfg.asr.key()}{fast};"
        f"second_pass={second_pass_tag(cfg)}"
    )
