# local_transcription

Local speech-to-text using NVIDIA's [Parakeet-TDT 0.6B v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) model, with a one-click Gradio UI.

Everything runs on your machine — the model is downloaded from HuggingFace on first run (~2.5 GB, cached in `~/.cache/huggingface`) and stays local thereafter.

## Setup

Requires Python 3.11 (NeMo isn't reliable on 3.12+ yet). Using [uv](https://github.com/astral-sh/uv):

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -U "nemo_toolkit[asr]" gradio soundfile huggingface_hub torch
```

Or with plain pip:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -U "nemo_toolkit[asr]" gradio soundfile huggingface_hub torch
```

## Run

```bash
python transcribe.py
```

A browser tab opens at <http://127.0.0.1:7860>. Record from your mic, click **Transcribe**, get text.

## Notes

- First run downloads the model — subsequent runs are instant.
- On Apple Silicon, inference runs on CPU (no CUDA). Expect a few seconds for a short clip.
- If `python` is aliased to a global env, call the venv's interpreter directly: `.venv/bin/python transcribe.py`.
