"""Stream stdin text to Live Reader and save returned PCM as a WAV file.

The requester consumes the returned audio. Open Speech performs synthesis only;
it never opens an audio device. Browser clients can play the same PCM events as
they arrive instead of writing them to a file.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import ssl
import sys
import wave
from pathlib import Path

from websockets.asyncio.client import connect

# One append at most (and at most the server's buffer): a long line is sent in pieces, each once the buffer has
# room for it.
MAX_APPEND_CHARS = 2000


def websocket_url(url: str) -> str:
    url = url.rstrip("/")
    if url.startswith("https://"):
        url = "wss://" + url.removeprefix("https://")
    elif url.startswith("http://"):
        url = "ws://" + url.removeprefix("http://")
    return url + "/v1/audio/speech/stream"


def tls_context(url: str, insecure: bool) -> ssl.SSLContext | None:
    if not insecure or not url.startswith("https://"):
        return None
    context = ssl.create_default_context()
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    return context


async def run(args: argparse.Namespace) -> None:
    headers = {"Authorization": f"Bearer {args.token}"} if args.token else None
    ready = asyncio.Event()
    input_complete = asyncio.Event()
    output_complete = asyncio.Event()
    sample_rate = 24000
    pcm_chunks: list[bytes] = []
    buffer = {"limit": 8192, "used": 0}
    room = asyncio.Event()
    replies: asyncio.Queue[bool] = asyncio.Queue()  # per append: accepted, or refused as the buffer is full

    async with connect(
        websocket_url(args.url),
        additional_headers=headers,
        ssl=tls_context(args.url, args.insecure),
    ) as websocket:

        async def send_piece(piece: str) -> None:
            while True:
                while buffer["used"] + len(piece) > buffer["limit"]:
                    room.clear()
                    await room.wait()  # session.status reports the buffer emptying as it is read
                await websocket.send(json.dumps({"type": "input_text.append", "text": piece}))
                if await replies.get():
                    return

        async def send_input() -> None:
            await ready.wait()
            while line := await asyncio.to_thread(sys.stdin.readline):
                size = min(MAX_APPEND_CHARS, buffer["limit"])
                for start in range(0, len(line), size):
                    await send_piece(line[start:start + size])
            await websocket.send(json.dumps({"type": "input_text.commit"}))
            input_complete.set()

        sender = asyncio.create_task(send_input())
        try:
            async for raw_event in websocket:
                event = json.loads(raw_event)
                event_type = event.get("type")
                if event_type == "session.created":
                    sample_rate = event["session"]["audio"]["sample_rate"]
                    buffer["limit"] = event["session"].get("limits", {}).get("max_buffer_chars", buffer["limit"])
                    await websocket.send(
                        json.dumps(
                            {
                                "type": "session.update",
                                "session": {
                                    "model": args.model,
                                    "voice": args.voice,
                                    "speed": args.speed,
                                    "latency_mode": args.latency,
                                },
                            }
                        )
                    )
                elif event_type == "session.updated":
                    # The native rate of the chosen model; Live Reader does not resample.
                    sample_rate = event["session"]["audio"]["sample_rate"]
                    ready.set()
                elif event_type == "response.output_audio.delta":
                    delta_rate = event.get("sample_rate", sample_rate)
                    if pcm_chunks and delta_rate != sample_rate:
                        raise RuntimeError(
                            f"Sample rate changed from {sample_rate} to {delta_rate} Hz; one WAV cannot hold both"
                        )
                    sample_rate = delta_rate
                    pcm_chunks.append(base64.b64decode(event["delta"]))
                    await websocket.send(
                        json.dumps(
                            {
                                "type": "playback.ack",
                                "response_id": event["response_id"],
                                "sequence": event["sequence"],
                            }
                        )
                    )
                elif event_type == "response.created":
                    print(f"Reading: {event['response']['text']}", file=sys.stderr)
                elif event_type == "input_text.done" and input_complete.is_set():
                    output_complete.set()
                    break
                elif event_type == "input_text.accepted":
                    buffer["used"] = event["buffered_chars"]
                    replies.put_nowait(True)
                elif event_type == "session.status":
                    buffer["used"] = event["buffered_chars"]
                    room.set()
                elif event_type == "error" and event.get("error", {}).get("code") == "buffer_overflow":
                    buffer["used"] = buffer["limit"]  # full until a session.status after this says otherwise
                    replies.put_nowait(False)
                elif event_type == "error":
                    raise RuntimeError(event.get("error", {}).get("message", "Live TTS failed"))
        finally:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)

    if not output_complete.is_set():
        raise RuntimeError("Connection closed before synthesis completed")
    output_path = Path(args.output)
    with wave.open(str(output_path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(b"".join(pcm_chunks))
    print(f"Saved {output_path} ({sample_rate} Hz PCM16 mono)", file=sys.stderr)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="https://localhost:8100")
    parser.add_argument("--token", default=os.environ.get("OPEN_SPEECH_TOKEN", ""),
                        help="An API token from Settings › Account")
    parser.add_argument("--model", default="kokoro")
    parser.add_argument("--voice", default="af_heart")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument(
        "--latency",
        choices=("natural", "responsive", "instant_word"),
        default="natural",
    )
    parser.add_argument("--output", default="live-reader.wav")
    parser.add_argument(
        "--insecure", action="store_true", help="Allow a self-signed HTTPS certificate"
    )
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
