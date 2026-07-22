"""
Sarvam Speech-to-Text (STT) test script
----------------------------------------
Model: saaras:v3  |  Sync REST endpoint

Setup:
    pip install sarvamai
    export SARVAM_API_KEY="your_key_here" 
Run:
    python sarvam_stt_test.py path/to/audio.wav
    python sarvam_stt_test.py path/to/audio.wav translate   # optional mode

Modes: transcribe (default) | translate | verbatim | translit | codemix
Audio tips: mono, 16 kHz (8 kHz telephony also fine), WAV/MP3/AAC/FLAC/OGG.
"""

import os
import sys
import time
from sarvamai import SarvamAI
from sarvamai.core.api_error import ApiError
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.environ.get("SARVAM_API_KEY", "")


def main():
    if len(sys.argv) < 2:
        print("Usage: python sarvam_stt_test.py <audio_file> [mode]")
        sys.exit(1)

    audio_path = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 else "transcribe"

    if not os.path.isfile(audio_path):
        print(f"File not found: {audio_path}")
        sys.exit(1)

    client = SarvamAI(api_subscription_key=API_KEY)

    try:
        with open(audio_path, "rb") as f:
            start = time.perf_counter()
            response = client.speech_to_text.transcribe(
                file=f,
                model="saaras:v3",
                mode=mode,
            )
            elapsed = time.perf_counter() - start

        print("\n--- Sarvam STT result ---")
        print(f"Mode         : {mode}")
        print(f"Language     : {response.language_code}")
        print(f"Request ID   : {response.request_id}")
        print(f"Response time: {elapsed:.3f} s")
        print(f"Transcript   : {response.transcript}")

    except ApiError as e:
        elapsed = time.perf_counter() - start
        print(f"Response time: {elapsed:.3f} s (failed)")
        if e.status_code == 403:
            print("Invalid API key. Check SARVAM_API_KEY.")
        elif e.status_code == 422:
            print(f"Bad audio (format/too long >30s?): {e.body}")
        elif e.status_code == 429:
            print("Rate limit hit. Wait and retry.")
        else:
            print(f"API error {e.status_code}: {e.body}")


if __name__ == "__main__":
    main()