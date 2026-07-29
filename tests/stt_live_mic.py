"""
Sarvam Speech-to-Text LIVE test (microphone -> WebSocket)
---------------------------------------------------------
Model: saaras:v3  |  Endpoint: /speech-to-text/ws

Unlike stt_streaming.py (which reads a pre-saved WAV and sends it in one shot),
this captures your microphone in real time and pushes 200 ms PCM chunks to the
socket while a second task prints transcripts as they come back.

Setup:
    pip install sarvamai python-dotenv sounddevice
    SARVAM_API_KEY in .env

Run:
    python tests/stt_live_mic.py                    # transcribe, en-IN, Ctrl+C to stop
    python tests/stt_live_mic.py translate hi-IN
    python tests/stt_live_mic.py transcribe en-IN 20    # auto-stop after 20 s

Modes: transcribe (default) | translate | verbatim | translit | codemix
"""

import asyncio
import base64
import os
import signal
import sys

import sounddevice as sd
from sarvamai import AsyncSarvamAI
from sarvamai.core.api_error import ApiError
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.environ.get("SARVAM_API_KEY", "")

SAMPLE_RATE = 16000          # must match on the mic, connect() and transcribe()
CHUNK_MS = 200               # how often we ship audio upstream
BLOCK = SAMPLE_RATE * CHUNK_MS // 1000


async def mic_sender(ws, queue, stop):
    """Drain the mic queue into the socket until stop is set."""
    while not stop.is_set():
        try:
            pcm = await asyncio.wait_for(queue.get(), timeout=0.5)
        except asyncio.TimeoutError:
            continue
        await ws.transcribe(
            audio=base64.b64encode(pcm).decode("utf-8"),
            sample_rate=SAMPLE_RATE,
        )
    await ws.flush()          # force the tail of the buffer through


async def receiver(ws, parts, stop):
    """Print transcripts / VAD events as they arrive."""
    while not stop.is_set():
        try:
            message = await asyncio.wait_for(ws.recv(), timeout=0.5)
        except asyncio.TimeoutError:
            continue
        if message.type == "events":
            print(f"[VAD] {message.data.signal_type}")
        elif message.type == "data":
            text = message.data.transcript
            if text:
                parts.append(text)
                print(f"[live] {text}")
        elif message.type == "error":
            print(f"Server error {message.data.code}: {message.data.message}")
            stop.set()


async def run(mode, language, seconds):
    loop = asyncio.get_running_loop()
    queue = asyncio.Queue()
    stop = asyncio.Event()

    def on_audio(indata, frames, time_info, status):
        if status:
            print(f"[mic] {status}")
        # callback runs on PortAudio's thread -> hop back to the loop safely
        loop.call_soon_threadsafe(queue.put_nowait, bytes(indata))

    client = AsyncSarvamAI(api_subscription_key=API_KEY)
    async with client.speech_to_text_streaming.connect(
        model="saaras:v3",
        mode=mode,
        language_code=language,
        sample_rate=str(SAMPLE_RATE),
        input_audio_codec="pcm_s16le",   # raw mic frames, no WAV header
        high_vad_sensitivity=True,
        vad_signals=True,
        flush_signal=True,
    ) as ws:
        parts = []
        with sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK,
            channels=1,
            dtype="int16",
            callback=on_audio,
        ):
            print(f"Listening on '{sd.query_devices(kind='input')['name']}' "
                  f"({mode}, {language}) — speak now, Ctrl+C to stop.\n")
            tasks = [
                asyncio.create_task(mic_sender(ws, queue, stop)),
                asyncio.create_task(receiver(ws, parts, stop)),
            ]
            signal.signal(signal.SIGINT, lambda *_: loop.call_soon_threadsafe(stop.set))
            try:
                await asyncio.wait_for(stop.wait(), timeout=seconds)
            except asyncio.TimeoutError:
                pass                               # hit the --seconds limit
            finally:
                stop.set()
                await asyncio.gather(*tasks, return_exceptions=True)

        # give the server a moment to return whatever the flush produced
        try:
            while True:
                message = await asyncio.wait_for(ws.recv(), timeout=3.0)
                if message.type == "data" and message.data.transcript:
                    parts.append(message.data.transcript)
                    print(f"[live] {message.data.transcript}")
        except asyncio.TimeoutError:
            pass

    print("\n--- Final transcript ---")
    print(" ".join(parts).strip() or "(nothing transcribed)")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "transcribe"
    language = sys.argv[2] if len(sys.argv) > 2 else "en-IN"
    seconds = float(sys.argv[3]) if len(sys.argv) > 3 else None
    try:
        asyncio.run(run(mode, language, seconds))
    except KeyboardInterrupt:
        print("\nStopped.")
    except ApiError as e:
        print(f"API error {e.status_code}: {e.body}")


if __name__ == "__main__":
    main()
