"""
Local transcription with NVIDIA Parakeet-TDT 0.6B v2.

Setup (run once):
    python -m venv .venv
    source .venv/bin/activate
    pip install -U "nemo_toolkit[asr]" gradio soundfile huggingface_hub torch

Run:
    python transcribe.py

The first run downloads the model (~2.5 GB) from HuggingFace to ~/.cache/huggingface.
A browser tab opens at http://127.0.0.1:7860 with a mic + Transcribe button.
"""

import os
import tempfile

import gradio as gr
import soundfile as sf
from huggingface_hub import snapshot_download
import nemo.collections.asr as nemo_asr

MODEL_ID = "nvidia/parakeet-tdt-0.6b-v2"

print(f"Downloading / locating model {MODEL_ID} ...")
local_dir = snapshot_download(repo_id=MODEL_ID)
nemo_file = next(
    (os.path.join(local_dir, f) for f in os.listdir(local_dir) if f.endswith(".nemo")),
    None,
)
if nemo_file is None:
    raise RuntimeError(f"No .nemo checkpoint found in {local_dir}")

print(f"Loading model from {nemo_file} ...")
model = nemo_asr.models.ASRModel.restore_from(restore_path=nemo_file)
model.eval()
print("Model ready.")


def transcribe(audio):
    if audio is None:
        return "No audio recorded."
    sample_rate, data = audio
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        wav_path = f.name
    try:
        sf.write(wav_path, data, sample_rate)
        result = model.transcribe([wav_path])
        text = result[0].text if hasattr(result[0], "text") else str(result[0])
        return text.strip() or "(no speech detected)"
    finally:
        os.unlink(wav_path)


with gr.Blocks(title="Local Parakeet Transcription") as demo:
    gr.Markdown("# Local transcription — NVIDIA Parakeet 0.6B")
    gr.Markdown("Record from your mic, then click **Transcribe**.")
    mic = gr.Audio(sources=["microphone"], type="numpy", label="Mic")
    btn = gr.Button("Transcribe", variant="primary")
    out = gr.Textbox(label="Transcript", lines=6)
    btn.click(fn=transcribe, inputs=mic, outputs=out)

if __name__ == "__main__":
    demo.launch()
