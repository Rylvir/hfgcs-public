# HFGCS Voice Scanner & Decoder

Receiver, archive, and decoder for the public voice channels of the U.S. Air Force High Frequency Global Communications System (HFGCS).

It records the six published voice frequencies, runs a specialized speech-to-text pipeline tuned for phonetic Emergency Action Messages and Skyking traffic, and produces structured records that are easier to search and contribute than raw Whisper output.

## What it does

- Listens on 4724, 6739, 8992, 11175, 13200, and 15016 kHz USB.
- Supports local Airspy HF+ Discovery (via SoapySDR) and remote KiwiSDR / OpenWebRX sources.
- Two-pass transcription:
  - Fast pass (`small.en`) on every clip.
  - Careful pass (`large-v3-turbo`) only when the fast pass detects a Skyking, an EAM with a body, or a long run of spelled characters.
- Grammar-driven parser that turns the transcript into structured EAM and Skyking records (preamble, body, codeword, time, authentication, etc.).
- Hallucination filters that strip Whisper’s stock caption phrases and hotword recitals before they become false alerts.
- Coverage repair, optional character-level voting on low-agreement bodies, and a gold-set evaluation harness.
- Optional side-channel logging of 8992 kHz STANAG 4481F FSK (activity only, no content).
- Keyword alerts and a simple archive/review UI.

The decoder is designed so other monitors can drop a WAV in and get a consistent structured record back. That is the main contribution surface.

## Quick start (decoder only)

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
# optional: install faster-whisper and ffmpeg for the ASR path

.venv/bin/python -m decoding.run path/to/clip.wav
```

See `docs/decoding.md` for the full pipeline, model choices, and evaluation notes.

## Configuration

Copy `config.example.toml` to `config.toml` and adjust receiver ID, source (Soapy / Kiwi / OpenWebRX / file), and squelch settings. All keys are optional; the defaults are the six HFGCS voice channels.

## Contributing recordings and transcripts

The decode output is a JSON document per recording (schema in `docs/decode.schema.json`). Structured EAM/Skyking records, word-level timestamps, and confidence scores are included so they can be ingested by other archives.

If you run a KiwiSDR or similar and want to share clips or gold labels, open an issue or PR. The evaluation set and CER metrics live under `decoding/`.

## License

MIT. See [LICENSE](LICENSE).

Third-party attributions (missileer.watch CC0 feed samples, skywatch design references, etc.) are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
