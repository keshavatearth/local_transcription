"""
Local Voice <-> Text studio.

Voice -> Text: NVIDIA Parakeet-TDT 0.6B v2 (local, English).
Text -> Voice: macOS `say` command (local, many voices/languages).
Optional translation of the transcript via deep-translator (Google).

Setup (run once):
    python -m venv .venv
    source .venv/bin/activate
    pip install -U "nemo_toolkit[asr]" gradio soundfile huggingface_hub torch deep-translator

Run:
    python transcribe.py
"""

import html
import os
import shutil
import subprocess
import tempfile

import gradio as gr
import soundfile as sf
from huggingface_hub import snapshot_download
import nemo.collections.asr as nemo_asr

try:
    from deep_translator import GoogleTranslator
    TRANSLATOR_AVAILABLE = True
except ImportError:
    TRANSLATOR_AVAILABLE = False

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

LANGUAGES = {
    "None (English only)": None,
    "Spanish": "es",
    "French": "fr",
    "German": "de",
    "Italian": "it",
    "Portuguese": "pt",
    "Hindi": "hi",
    "Chinese (Simplified)": "zh-CN",
    "Japanese": "ja",
    "Korean": "ko",
    "Arabic": "ar",
    "Russian": "ru",
}


def _list_say_voices():
    """Return list of (label, voice_name, locale) tuples from macOS `say -v ?`."""
    if not shutil.which("say"):
        return []
    try:
        out = subprocess.check_output(["say", "-v", "?"], text=True)
    except subprocess.CalledProcessError:
        return []
    voices = []
    for line in out.splitlines():
        # Format: "Name           locale    # sample sentence"
        parts = line.split("#", 1)
        head = parts[0].rstrip()
        if not head:
            continue
        tokens = head.split()
        if len(tokens) < 2:
            continue
        locale = tokens[-1]
        name = " ".join(tokens[:-1])
        voices.append((f"{name} ({locale})", name, locale))
    return voices


SAY_VOICES = _list_say_voices()
SAY_AVAILABLE = bool(SAY_VOICES)
VOICE_LABELS = [v[0] for v in SAY_VOICES] or ["(say not available — install macOS or use pyttsx3)"]
DEFAULT_VOICE = next(
    (v[0] for v in SAY_VOICES if v[1].lower() in ("samantha", "alex", "victoria")),
    VOICE_LABELS[0],
)


def transcribe(audio, translate_to_label):
    if audio is None:
        return "_No audio recorded._", ""
    sample_rate, data = audio
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        wav_path = f.name
    try:
        sf.write(wav_path, data, sample_rate)
        result = model.transcribe([wav_path])
        text = result[0].text if hasattr(result[0], "text") else str(result[0])
        text = text.strip() or "(no speech detected)"
    finally:
        os.unlink(wav_path)

    target_code = LANGUAGES.get(translate_to_label)
    translated = ""
    if target_code and TRANSLATOR_AVAILABLE and text != "(no speech detected)":
        try:
            translated = GoogleTranslator(source="auto", target=target_code).translate(text)
        except Exception as e:
            translated = f"(translation failed: {e})"
    elif target_code and not TRANSLATOR_AVAILABLE:
        translated = "(install `deep-translator` to enable translation)"

    primary_html = f'<div class="subtitle-card subtitle-primary">{html.escape(text)}</div>'
    translated_html = (
        f'<div class="subtitle-card subtitle-translated">{html.escape(translated)}</div>'
        if translated
        else ""
    )
    return primary_html + translated_html, text


def synthesize(text, voice_label, rate):
    if not text or not text.strip():
        return None, "Type something first."
    if not SAY_AVAILABLE:
        return None, "macOS `say` not available on this system."

    voice_name = next((v[1] for v in SAY_VOICES if v[0] == voice_label), None)
    if voice_name is None:
        return None, "Pick a voice."

    aiff_path = tempfile.NamedTemporaryFile(suffix=".aiff", delete=False).name
    wav_path = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    try:
        subprocess.run(
            ["say", "-v", voice_name, "-r", str(int(rate)), "-o", aiff_path, text],
            check=True,
        )
        data, sr = sf.read(aiff_path)
        sf.write(wav_path, data, sr, subtype="PCM_16")
        return wav_path, f"Synthesized with {voice_label} at {int(rate)} wpm."
    except subprocess.CalledProcessError as e:
        return None, f"say failed: {e}"
    finally:
        if os.path.exists(aiff_path):
            os.unlink(aiff_path)


CUSTOM_CSS = """
:root {
    --bg-primary: #0f1419;
    --bg-card: #1a1f2e;
    --accent: #6366f1;
    --accent-soft: #818cf8;
    --text-primary: #f1f5f9;
    --text-muted: #94a3b8;
    --border: #2a3142;
}

.gradio-container {
    max-width: 1100px !important;
    margin: 0 auto !important;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif !important;
}

#app-header {
    text-align: center;
    padding: 28px 20px 8px;
}
#app-header h1 {
    font-size: 2.2rem;
    font-weight: 800;
    margin: 0;
    background: linear-gradient(135deg, #6366f1 0%, #ec4899 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -0.02em;
}
#app-header p {
    color: var(--text-muted);
    margin: 6px 0 0;
    font-size: 0.95rem;
}

.tab-nav button {
    font-weight: 600 !important;
    font-size: 1rem !important;
    padding: 12px 24px !important;
}

.subtitle-card {
    border-radius: 14px;
    padding: 22px 26px;
    margin: 12px 0;
    line-height: 1.45;
    border: 1px solid var(--border);
    box-shadow: 0 4px 18px rgba(0,0,0,0.18);
}
.subtitle-primary {
    background: linear-gradient(135deg, rgba(99,102,241,0.15), rgba(99,102,241,0.05));
    border-color: rgba(99,102,241,0.35);
    font-size: 1.9rem;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: -0.01em;
}
.subtitle-translated {
    background: linear-gradient(135deg, rgba(236,72,153,0.12), rgba(236,72,153,0.04));
    border-color: rgba(236,72,153,0.35);
    font-size: 1.55rem;
    font-weight: 700;
    color: #fce7f3;
    font-style: italic;
}

button.primary, .primary button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    border: none !important;
    font-weight: 700 !important;
    letter-spacing: 0.01em !important;
}

.gr-box, .gr-form, .gr-panel {
    border-radius: 12px !important;
}

footer { display: none !important; }
"""


with gr.Blocks(
    title="Voice Studio — Local",
    theme=gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="pink",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    ),
    css=CUSTOM_CSS,
) as demo:
    gr.HTML(
        """
        <div id="app-header">
            <h1>Voice Studio</h1>
            <p>Local speech-to-text & text-to-speech — runs on your machine.</p>
        </div>
        """
    )

    with gr.Tabs():
        with gr.Tab("🎙  Voice → Text"):
            with gr.Row():
                with gr.Column(scale=1):
                    mic = gr.Audio(
                        sources=["microphone", "upload"],
                        type="numpy",
                        label="Record or upload audio",
                    )
                    translate_dd = gr.Dropdown(
                        choices=list(LANGUAGES.keys()),
                        value="None (English only)",
                        label="Translate to",
                        info="Adds a translated subtitle line below the transcript.",
                    )
                    transcribe_btn = gr.Button("Transcribe", variant="primary", size="lg")
                with gr.Column(scale=1):
                    subtitle_view = gr.HTML(label="Subtitles")
                    raw_text = gr.Textbox(
                        label="Plain transcript",
                        lines=3,
                    )

            transcribe_btn.click(
                fn=transcribe,
                inputs=[mic, translate_dd],
                outputs=[subtitle_view, raw_text],
            )

        with gr.Tab("🔊  Text → Voice"):
            with gr.Row():
                with gr.Column(scale=1):
                    tts_text = gr.Textbox(
                        label="Text to speak",
                        placeholder="Type or paste text here...",
                        lines=8,
                    )
                    voice_dd = gr.Dropdown(
                        choices=VOICE_LABELS,
                        value=DEFAULT_VOICE,
                        label="Voice",
                        info="Voices come from your macOS system. Add more in System Settings → Accessibility → Spoken Content.",
                    )
                    rate_slider = gr.Slider(
                        minimum=120,
                        maximum=320,
                        value=200,
                        step=10,
                        label="Rate (words / min)",
                    )
                    speak_btn = gr.Button("Speak", variant="primary", size="lg")
                with gr.Column(scale=1):
                    audio_out = gr.Audio(label="Generated speech", type="filepath")
                    status = gr.Markdown()

            speak_btn.click(
                fn=synthesize,
                inputs=[tts_text, voice_dd, rate_slider],
                outputs=[audio_out, status],
            )

if __name__ == "__main__":
    demo.launch(inbrowser=True)
