"""
Sarvam Speech-to-Text STREAMING test (WebSocket)
------------------------------------------------
Model: saaras:v3  |  Endpoint: /speech-to-text/ws  (real-time, low latency)

Setup:
    pip install "sarvamai>=4.23.2"          # streaming needs the async SDK
    export SARVAM_API_KEY="your_key_here"

Run:
    python sarvam_stt_streaming.py path/to/audio.wav
    python sarvam_stt_streaming.py path/to/audio.wav translate

Modes: transcribe (default) | translate | verbatim | translit | codemix

IMPORTANT — streaming input formats:
    The WebSocket STT API ONLY accepts WAV or raw PCM
    (wav, pcm_s16le, pcm_l16, pcm_raw). MP3/AAC/OGG/FLAC are REST-only.
    Sample rate must be 16000 (recommended) or 8000, and must match in
    BOTH the connect() call and the transcribe() call.
"""

import asyncio
import base64
import os
import sys
import wave

from sarvamai import AsyncSarvamAI
from sarvamai.core.api_error import ApiError
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.environ.get("SARVAM_API_KEY", "")


def read_wav(path):
    """Return (base64_audio, sample_rate). Falls back to 16000 if not a WAV."""
    sample_rate = 16000
    try:
        with wave.open(path, "rb") as w:
            sample_rate = w.getframerate()
            if w.getnchannels() != 1:
                print(f"Note: {w.getnchannels()} channels found; mono is recommended.")
    except (wave.Error, EOFError):
        print("Could not read WAV header; assuming 16000 Hz.")
    with open(path, "rb") as f:
        audio_b64 = base64.b64encode(f.read()).decode("utf-8")
    return audio_b64, sample_rate


async def run(audio_path, mode):
    audio_b64, sample_rate = read_wav(audio_path)
    client = AsyncSarvamAI(api_subscription_key=API_KEY)

    async with client.speech_to_text_streaming.connect(
        model="saaras:v3",
        mode=mode,
        language_code="en-IN",       # required for STT (not for translate-only endpoint)
        sample_rate=sample_rate,
        high_vad_sensitivity=True,   # 0.5s silence boundary -> snappier
        vad_signals=True,            # emit START_SPEECH / END_SPEECH events
        flush_signal=True,           # lets us call ws.flush() to force processing
    ) as ws:
        await ws.transcribe(audio=audio_b64, encoding="audio/wav", sample_rate=sample_rate)
        await ws.flush()             # force immediate processing (no silence wait)

        parts = []
        while True:
            try:
                message = await asyncio.wait_for(ws.recv(), timeout=5.0)
            except asyncio.TimeoutError:
                break                # no more audio arriving -> done
            if message.type == "events":
                print(f"[VAD] {message.data.signal_type}")
            elif message.type == "data":
                text = message.data.transcript
                if text:
                    parts.append(text)
                    print(f"[chunk] {text}")

    print("\n--- Final transcript ---")
    print(" ".join(parts).strip() or "(no transcript returned)")


def main():
    if len(sys.argv) < 2:
        print("Usage: python sarvam_stt_streaming.py <audio.wav> [mode]")
        sys.exit(1)
    audio_path, mode = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "transcribe")
    if not os.path.isfile(audio_path):
        print(f"File not found: {audio_path}")
        sys.exit(1)
    try:
        asyncio.run(run(audio_path, mode))
    except ApiError as e:
        print(f"API error {e.status_code}: {e.body}")


if __name__ == "__main__":
    main()