import time
import secrets
from pathlib import Path
import gradio as gr
import torch

from TTS.api import TTS

# ---------------------------------------------------------
# CONFIG
# ---------------------------------------------------------

TEMP_AUDIO_DIR = Path("./temp_gradio_audio")
TEMP_AUDIO_DIR.mkdir(parents=True, exist_ok=True)

# Urdu-capable voice cloning model
urdu_tts = TTS(
    "tts_models/multilingual/multi-dataset/your_tts",
    gpu=torch.cuda.is_available()
)

# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------

def make_stem(prefix: str):
    ts = int(time.time() * 1000)
    rand = secrets.token_hex(4)
    return f"{prefix}_{ts}_{rand}"

def is_urdu_text(text: str) -> bool:
    for ch in text:
        o = ord(ch)
        if ch in " \n\t\r.,!?؛،:()[]-—'\"":
            continue
        if (
            0x0600 <= o <= 0x06FF or
            0x0750 <= o <= 0x077F or
            0x08A0 <= o <= 0x08FF
        ):
            continue
        return False
    return True

# ---------------------------------------------------------
# GENERATE AUDIO (URDU BACKEND)
# ---------------------------------------------------------

def generate_audio(
    text_prompt,
    speaker_audio_path,
    *args
):

    if not text_prompt or not text_prompt.strip():
        return None, "❌ Urdu text required."

    if not is_urdu_text(text_prompt):
        return None, "❌ Please write Urdu only."

    if not speaker_audio_path:
        return None, "❌ Upload a reference voice."

    output_path = TEMP_AUDIO_DIR / f"{make_stem('urdu_voice')}.wav"

    try:
        urdu_tts.tts_to_file(
            text=text_prompt.strip(),
            speaker_wav=speaker_audio_path,
            language="ur",
            file_path=str(output_path)
        )
    except Exception as e:
        return None, f"❌ Error: {str(e)}"

    return str(output_path), "✅ Audio generated successfully."

# ---------------------------------------------------------
# UI
# ---------------------------------------------------------

with gr.Blocks(title="Urdu Voice Cloning") as demo:

    gr.Markdown("# 🎙️ Urdu Voice Cloning Studio")
    gr.Markdown("Upload a voice sample and generate Urdu speech in the same voice.")

    speaker_audio = gr.Audio(
        sources=["upload", "microphone"],
        type="filepath",
        label="Reference Voice (5–10 seconds recommended)"
    )

    text_prompt = gr.Textbox(
        label="Urdu Text",
        placeholder="کچھ لوگ خاموش رہتے ہیں\nمگر اندر سے بہت ٹوٹے ہوتے ہیں",
        lines=4
    )

    generate_btn = gr.Button("Generate Audio", variant="primary")

    output_audio = gr.Audio(label="Generated Audio")
    status_box = gr.Textbox(label="Status")

    generate_btn.click(
        generate_audio,
        inputs=[text_prompt, speaker_audio],
        outputs=[output_audio, status_box]
    )

if __name__ == "__main__":
    demo.launch(share=True)
