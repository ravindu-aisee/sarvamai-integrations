"""
Sarvam Text-to-Speech STREAMING test (WebSocket)
------------------------------------------------
Model: bulbul:v3  |  Progressive audio: first chunk plays before the rest is done.

Setup:
    pip install "sarvamai>=4.23.2"
    export SARVAM_API_KEY="your_key_here"

Run:
    python sarvam_tts_streaming.py
    python sarvam_tts_streaming.py "Bus 174 is arriving now"
    python sarvam_tts_streaming.py "नमस्ते, आप कैसे हैं?" hi-IN

CHOOSE YOUR OUTPUT FORMAT below (OUTPUT_CODEC).
    Streaming output codecs: mp3, wav, aac, opus, flac, pcm (LINEAR16), mulaw, alaw
    Tip: mp3 / opus / pcm concatenate cleanly across streamed chunks.
         Plain 'wav' can produce a malformed file when chunks are joined,
         because each piece may carry its own header — prefer mp3/opus/pcm
         for streaming, and use the REST script if you specifically need a WAV.
"""

import asyncio
import base64
import os
import sys

from sarvamai import AsyncSarvamAI, AudioOutput, EventResponse
from sarvamai.core.api_error import ApiError
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.environ.get("SARVAM_API_KEY", "")


# ---- pick your format ----
OUTPUT_CODEC = "mp3"       # mp3 | wav | aac | opus | flac | pcm | mulaw | alaw
OUTPUT_BITRATE = "128k"    # applies only to lossy codecs (mp3/aac/opus)
SPEAKER = "shubh"
PACE = 1.0                 # 0.5 (slow) .. 2.0 (fast)

_EXT = {"mp3": "mp3", "wav": "wav", "aac": "aac", "opus": "opus",
        "flac": "flac", "pcm": "pcm", "mulaw": "raw", "alaw": "raw"}


async def run(text, lang):
    client = AsyncSarvamAI(api_subscription_key=API_KEY)
    out_file = f"tts_stream_output.{_EXT.get(OUTPUT_CODEC, 'bin')}"

    config = dict(
        target_language_code=lang,
        speaker=SPEAKER,
        pace=PACE,
        output_audio_codec=OUTPUT_CODEC,
    )
    if OUTPUT_CODEC in ("mp3", "aac", "opus"):   # bitrate only for lossy codecs
        config["output_audio_bitrate"] = OUTPUT_BITRATE

    async with client.text_to_speech_streaming.connect(
        model="bulbul:v3",
        send_completion_event=True,   # so we know exactly when generation ends
    ) as ws:
        await ws.configure(**config)  # config MUST be the first message
        await ws.convert(text)
        await ws.flush()

        chunks = 0
        with open(out_file, "wb") as f:
            async for message in ws:
                if isinstance(message, AudioOutput):
                    chunks += 1
                    f.write(base64.b64decode(message.data.audio))
                    f.flush()
                elif isinstance(message, EventResponse):
                    if message.data.event_type == "final":
                        break

    print("\n--- Sarvam TTS streaming result ---")
    print(f"Text     : {text}")
    print(f"Language : {lang}")
    print(f"Codec    : {OUTPUT_CODEC}")
    print(f"Chunks   : {chunks}")
    print(f"Saved to : {os.path.abspath(out_file)}")


def main():
    text = sys.argv[1] if len(sys.argv) > 1 else "Welcome to Sarvam AI streaming!"
    lang = sys.argv[2] if len(sys.argv) > 2 else "en-IN"
    try:
        asyncio.run(run(text, lang))
    except ApiError as e:
        print(f"API error {e.status_code}: {e.body}")


if __name__ == "__main__":
    main()