# Decoding & Transcription design

Status: draft v0.1, 2026-10-26 (PDT). Owner: Decoding & Transcription.

This doc covers (1) ASR, (2) the EAM/Skyking grammar parser and its JSON schema, (3) the labelled evaluation set, and (4) ALE decoding.

Full details, A/B results, and production defaults live in the private development history. The public copy focuses on the runnable decoder.

## Speech-to-text for HF USB voice

Pipeline: WAV/Opus → ffmpeg bandpass (300–3000 Hz) + dynaudnorm → faster-whisper (word timestamps) → grammar parser.

- Fast pass: `small.en` float32 on every clip.
- Careful pass: `large-v3-turbo` int8 only on clips that trigger (Skyking, EAM with body, or long spelled-character run).
- VAD off by default (it dropped weak HF character groups).
- Hallucination filters strip stock caption phrases and hotword recitals.
- Coverage repair and optional 3-way character vote on low-agreement bodies.

See `decoding/pipeline.py` and `decoding/asr.py` for the exact configuration.

## Parser

`decoding/eam_parser.py` turns the word list into structured records (EAM body, Skyking codeword/time/authentication, check-ins, test counts, etc.).

Output schema is documented in the decode sidecar JSON.

## Evaluation

Gold-set CER and field metrics live under `decoding/`. The design goal is structured, low-hallucination records rather than raw Whisper text.
