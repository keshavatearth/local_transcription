# Voice Studio (local)

Local **speech-to-text** (NVIDIA [Parakeet-TDT 0.6B v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2)) and **text-to-speech** (macOS `say`) in one polished Gradio UI.

- 🎙 **Voice → Text** — record or upload audio, get a bold subtitle-style transcript, optionally translated.
- 🔊 **Text → Voice** — type anything, pick a system voice, generate spoken audio.

Everything runs on your machine. The ASR model downloads from HuggingFace on first run (~2.5 GB, cached in `~/.cache/huggingface`); translation uses Google Translate via `deep-translator` (online, optional).

## Setup

Requires Python 3.11 (NeMo isn't reliable on 3.12+ yet). Using [uv](https://github.com/astral-sh/uv):

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -U "nemo_toolkit[asr]" gradio soundfile huggingface_hub torch deep-translator
```

Or with plain pip:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -U "nemo_toolkit[asr]" gradio soundfile huggingface_hub torch deep-translator
```

## Run

```bash
python transcribe.py
```

A browser tab opens at <http://127.0.0.1:7860> with two tabs:

- **Voice → Text** — record / upload, optionally pick a target language for translated subtitles, hit **Transcribe**.
- **Text → Voice** — type text, choose a system voice and rate, hit **Speak** to generate audio.

## Notes

- First run downloads the ASR model — subsequent runs are instant.
- On Apple Silicon, inference runs on CPU (no CUDA). Expect a few seconds for a short clip.
- TTS uses macOS `say`. Add more voices in **System Settings → Accessibility → Spoken Content → System Voice → Manage Voices**.
- Translation needs internet (Google Translate via `deep-translator`). Leave the dropdown on "None" to stay fully offline.
- If `python` is aliased to a global env, call the venv's interpreter directly: `.venv/bin/python transcribe.py`.
