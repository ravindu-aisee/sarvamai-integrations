"""
Sarvam Text-to-Speech LIVE test (WebSocket -> speakers)
-------------------------------------------------------
Model: bulbul:v3

Unlike tts_streaming.py (which writes the stream to tts_stream_output.mp3),
this plays each audio chunk through your speakers the moment it arrives, so
you can hear the real time-to-first-audio.

Setup:
    pip install sarvamai python-dotenv sounddevice
    SARVAM_API_KEY in .env

Run:
    python tests/tts_live_speaker.py
    python tests/tts_live_speaker.py "Bus 174 is arriving now"
    python tests/tts_live_speaker.py "नमस्ते, आप कैसे हैं?" hi-IN

Playback needs raw PCM, so the codec is fixed to "linear16" here — mp3/opus
would need a decoder before they can hit the sound card. (Note: the codec is
spelled "linear16", not "pcm"; "pcm" is rejected with a 422 by the WS API.)
"""

import asyncio
import base64
import os
import sys
import time

import sounddevice as sd
from sarvamai import AsyncSarvamAI, AudioOutput, ErrorResponse, EventResponse
from sarvamai.core.api_error import ApiError
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.environ.get("SARVAM_API_KEY", "")

SAMPLE_RATE = 22050        # 8000 | 16000 | 22050 | 24000
SPEAKER = "shubh"
PACE = 1.0


async def run(text, lang):
    client = AsyncSarvamAI(api_subscription_key=API_KEY)

    stream = sd.RawOutputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16")
    stream.start()

    chunks = 0
    first_audio = None
    started = time.perf_counter()

    async with client.text_to_speech_streaming.connect(
        model="bulbul:v3",
        send_completion_event=True,
    ) as ws:
        await ws.configure(                    # config MUST be the first message
            target_language_code=lang,
            speaker=SPEAKER,
            pace=PACE,
            speech_sample_rate=SAMPLE_RATE,
            output_audio_codec="linear16",
        )
        await ws.convert(text)
        await ws.flush()

        async for message in ws:
            if isinstance(message, AudioOutput):
                chunks += 1
                if first_audio is None:
                    first_audio = time.perf_counter() - started
                    print(f"first audio in {first_audio*1000:.0f} ms — playing...")
                stream.write(base64.b64decode(message.data.audio))
            elif isinstance(message, ErrorResponse):
                print(f"Server error {message.data.code}: {message.data.message}")
                break
            elif isinstance(message, EventResponse):
                if message.data.event_type == "final":
                    break

    stream.stop()
    stream.close()

    print("\n--- Sarvam TTS live playback ---")
    print(f"Text        : {text}")
    print(f"Language    : {lang}")
    print(f"Chunks      : {chunks}")
    print(f"Total time  : {time.perf_counter() - started:.2f} s")


def main():
    text = sys.argv[1] if len(sys.argv) > 1 else "Welcome to Sarvam AI live streaming!"
    lang = sys.argv[2] if len(sys.argv) > 2 else "en-IN"
    try:
        asyncio.run(run(text, lang))
    except ApiError as e:
        print(f"API error {e.status_code}: {e.body}")


if __name__ == "__main__":
    main()
