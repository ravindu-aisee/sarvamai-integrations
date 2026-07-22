"""
Sarvam Text-to-Speech (TTS) test script
----------------------------------------
Model: bulbul:v3  |  Sync REST endpoint (returns base64 WAV in `audios`)

Setup:
    pip install sarvamai
    export SARVAM_API_KEY="your_key_here"

Run:
    python sarvam_tts_test.py
    python sarvam_tts_test.py "Any text to speak"

Notes:
    - Up to 2500 chars per request (v3).
    - target_language_code: en-IN, hi-IN, ta-IN, te-IN, bn-IN, etc.
    - 30+ speakers available; "shubh" is used here as a default.
    - pace range 0.5-2.0 (1.0 = normal).
"""

import os
import sys
import time
from sarvamai import SarvamAI
from sarvamai.play import save          # decodes base64 -> WAV
from sarvamai.core.api_error import ApiError
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.environ.get("SARVAM_API_KEY", "")
OUTPUT_FILE = "tts_output.wav"


def main():
    text = sys.argv[1] if len(sys.argv) > 1 else "Welcome to Sarvam AI!"
    lang = sys.argv[2] if len(sys.argv) > 2 else "en-IN"

    client = SarvamAI(api_subscription_key=API_KEY)

    try:
        start = time.perf_counter()
        audio = client.text_to_speech.convert(
            text=text,
            target_language_code=lang,
            model="bulbul:v3",
            speaker="shubh",
            pace=1.0,
        )
        elapsed = time.perf_counter() - start

        save(audio, OUTPUT_FILE)   # writes decoded WAV to disk
        print("\n--- Sarvam TTS result ---")
        print(f"Text          : {text}")
        print(f"Language      : {lang}")
        print(f"Response time : {elapsed:.3f} s")
        print(f"Saved to      : {os.path.abspath(OUTPUT_FILE)}")

    except ApiError as e:
        elapsed = time.perf_counter() - start
        print(f"Response time : {elapsed:.3f} s (failed)")
        if e.status_code == 403:
            print("Invalid API key. Check SARVAM_API_KEY.")
        elif e.status_code == 400:
            print(f"Bad request (check text/language): {e.body}")
        elif e.status_code == 422:
            print(f"Invalid params (text too long / bad speaker?): {e.body}")
        elif e.status_code == 429:
            print("Rate limit hit. Wait and retry.")
        else:
            print(f"API error {e.status_code}: {e.body}")


if __name__ == "__main__":
    main()