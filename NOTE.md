# Public copy status

This repository is a sanitized public subset of the private HFGCS monitoring project.

Currently included:
- Cleaned README
- LICENSE (MIT)
- config.example.toml
- THIRD_PARTY.md
- docs/decoding.md (summary)
- decoding/__init__.py
- decoding/pipeline.py (two-pass orchestrator)
- decoding/hallucination.py (filters)

Still to be copied from the private repo (when bandwidth allows):
- decoding/asr.py (faster-whisper front end)
- decoding/eam_parser.py (grammar parser)
- decoding/two_pass.py, vote.py, snap.py, coverage.py, and supporting modules
- tests/
- remaining docs

The private repo remains the source of truth for the full system and live configs.
