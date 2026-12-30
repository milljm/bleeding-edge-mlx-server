"""OpenAI chat-completions server for audio-LM checkpoints served by mlx-audio.

Runs as an engine child (`python -m mlx_edge.audio_server --model …`) so the
gateway parent never imports mlx_audio (stdlib-only invariant). Speech input
arrives as standard OpenAI `input_audio` content parts (base64); text and
audio parts are folded into mlx-audio's audio-LM `generate(prompt=…,
audio=…)` call, which applies the checkpoint's own chat template.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import re
import sys
import tempfile
import threading
import time
import traceback
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# Refuse absurd uploads before base64 decoding (client-side segments are
# seconds long; 64 MB of WAV is ~6 minutes at 16-bit stereo 44.1 kHz).
MAX_AUDIO_BYTES = 64 * 1024 * 1024
MAX_TOKENS_CAP = 32768
_DATA_URI = re.compile(r"^data:[^;,]*;base64,", re.IGNORECASE)
_FORMAT = re.compile(r"^[A-Za-z0-9]{1,5}$")

# mlx-audio loads audio at this rate; only used for the startup self-warmup.
_WARMUP_SR = 16000


def parse_chat_messages(messages: Any) -> tuple[str, list[dict[str, Any]]]:
    """Split OpenAI messages into (joined text prompt, input_audio parts).

    Text parts keep their order; audio parts are collected in encounter order
    and passed to mlx-audio as a list (it renders one `Audio N:` line each).
    Non-dict/unknown parts are ignored so odd clients degrade to text-only.
    """
    texts: list[str] = []
    audio: list[dict[str, Any]] = []
    if not isinstance(messages, list):
        return "", audio
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str):
            if content.strip():
                texts.append(content)
            continue
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text" and str(part.get("text") or "").strip():
                texts.append(str(part["text"]))
            elif part.get("type") == "input_audio":
                spec = part.get("input_audio")
                if isinstance(spec, dict) and isinstance(spec.get("data"), str) and spec["data"]:
                    audio.append(spec)
    return "\n".join(texts), audio


def decode_audio_part(spec: dict[str, Any]) -> tuple[str, bytes]:
    """(file suffix, raw bytes) for one `input_audio` spec; raises ValueError."""
    data = str(spec.get("data") or "")
    data = _DATA_URI.sub("", data.strip())
    try:
        raw = base64.b64decode(data, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("input_audio.data is not valid base64") from exc
    if not raw:
        raise ValueError("input_audio.data decoded to empty bytes")
    if len(raw) > MAX_AUDIO_BYTES:
        raise ValueError(f"input_audio part exceeds {MAX_AUDIO_BYTES} bytes")
    fmt = str(spec.get("format") or "wav").strip().lower()
    if not _FORMAT.fullmatch(fmt):
        fmt = "wav"
    return f".{fmt}", raw


class AudioState:
    """One loaded audio-LM child; `generate` is serialized behind a lock."""

    def __init__(self, model_path: str, model: Any | None = None) -> None:
        self.model_path = model_path
        self.model_name = Path(model_path).name or model_path
        self._model = model
        # One Metal graph at a time; for streamed generations callers must hold
        # the lock while consuming the generator (mlx-audio returns it lazily).
        self.lock = threading.Lock()

    def load(self) -> None:
        from mlx_audio.stt.utils import load_model

        self._model = load_model(self.model_path)

    def _require_model(self) -> Any:
        if self._model is None:
            raise RuntimeError("audio model is not loaded")
        return self._model

    def generate(
        self,
        audio_files: list[str],
        prompt: str | None,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 4096,
        stream: bool = False,
    ) -> Any:
        """STTOutput, or a generator of StreamingResult when stream=True.

        Callers serializing concurrent requests hold `lock` around the call
        (and around generator consumption for stream=True).
        """
        model = self._require_model()
        return model.generate(
            audio=audio_files,
            prompt=prompt or None,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stream=stream,
        )

    def as_models_row(self) -> dict[str, Any]:
        return {
            "id": self.model_name,
            "object": "model",
            "created": 0,
            "owned_by": "mlx-audio",
        }


def _generation_kwargs(body: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    temperature = body.get("temperature")
    if isinstance(temperature, (int, float)) and 0 <= float(temperature) <= 2:
        out["temperature"] = float(temperature)
    top_p = body.get("top_p")
    if isinstance(top_p, (int, float)) and 0 < float(top_p) <= 1:
        out["top_p"] = float(top_p)
    max_tokens = body.get("max_tokens")
    if isinstance(max_tokens, (int, float)) and int(max_tokens) > 0:
        out["max_tokens"] = min(int(max_tokens), MAX_TOKENS_CAP)
    return out


def _completion_payload(
    model: str,
    text: str,
    usage: dict[str, int],
    request_id: str,
) -> dict[str, Any]:
    return {
        "id": request_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": usage,
    }


def _sse_chunk(
    model: str, request_id: str, *, content: str | None, finish: str | None, usage: dict[str, int] | None
) -> bytes:
    """One OpenAI SSE chunk with an optional delta/finish/usage."""
    delta: dict[str, Any] = {}
    if content is not None:
        delta["content"] = content
    choice: dict[str, Any] = {"index": 0, "delta": delta, "finish_reason": finish}
    payload: dict[str, Any] = {
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [choice],
    }
    if usage is not None:
        payload["usage"] = usage
    return f"data: {json.dumps(payload)}\n\n".encode("utf-8")


def _usage(prompt_tokens: int, generation_tokens: int) -> dict[str, int]:
    return {
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(generation_tokens),
        "total_tokens": int(prompt_tokens + generation_tokens),
    }


def _output_usage(result: Any) -> dict[str, int]:
    return _usage(
        getattr(result, "prompt_tokens", 0) or 0,
        getattr(result, "generation_tokens", 0) or 0,
    )


def _error(message: str, status: int) -> tuple[dict[str, Any], int]:
    return {"error": {"message": message, "type": "invalid_request_error" if status < 500 else "server_error"}}, status


def _unlink_all(names: list[str]) -> None:
    for name in names:
        try:
            Path(name).unlink()
        except OSError:
            pass


def build_handler(state: AudioState) -> type[BaseHTTPRequestHandler]:
    """Build the audio handler class bound to one AudioState."""  # pylint: disable=too-many-statements
    class AudioHandler(BaseHTTPRequestHandler):
        """OpenAI /v1/chat/completions for audio-LM checkpoints (input_audio parts)."""

        protocol_version = "HTTP/1.1"
        server_version = "mlx-edge-audio"

        def log_message(self, format: str, *args: Any) -> None:  # quiet
            pass

        def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            """Health and model listing."""
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            if path == "/health":
                self._send_json({"ok": True, "model": state.model_name, "engine": "mlx-audio"})
                return
            if path == "/v1/models":
                self._send_json({"object": "list", "data": [state.as_models_row()]})
                return
            self._send_json(*_error("Not found", 404))

        def do_POST(self) -> None:
            """Handle /v1/chat/completions with input_audio content parts."""
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            if path not in {"/v1/chat/completions", "/chat/completions"}:
                self._send_json(*_error("Not found", 404))
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            except (ValueError, json.JSONDecodeError, UnicodeDecodeError):
                self._send_json(*_error("Request body is not valid JSON", 400))
                return
            if not isinstance(body, dict):
                self._send_json(*_error("Request body must be a JSON object", 400))
                return
            prompt, audio_specs = parse_chat_messages(body.get("messages"))
            if not audio_specs:
                self._send_json(*_error(
                    "This model understands audio: include at least one input_audio content part",
                    400,
                ))
                return
            try:
                decoded = [decode_audio_part(spec) for spec in audio_specs]
            except ValueError as exc:
                self._send_json(*_error(str(exc), 400))
                return
            kwargs = _generation_kwargs(body)
            stream = body.get("stream") is True
            request_id = f"chatcmpl-edge-audio-{int(time.time() * 1000)}"
            include_usage = isinstance(body.get("stream_options"), dict) and bool(
                body["stream_options"].get("include_usage")
            )
            files: list[str] = []
            try:
                for suffix, raw in decoded:
                    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                        tmp.write(raw)
                    files.append(tmp.name)
            except OSError as exc:
                _unlink_all(files)
                self._send_json(*_error(f"could not stage audio: {exc}", 500))
                return
            try:
                if stream:
                    self._stream_completion(files, prompt, kwargs, request_id, include_usage)
                else:
                    with state.lock:
                        result = state.generate(files, prompt, **kwargs)
                    self._send_json(
                        _completion_payload(
                            state.model_name,
                            str(getattr(result, "text", "") or ""),
                            _output_usage(result),
                            request_id,
                        )
                    )
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            except Exception as exc:  # pylint: disable=broad-exception-caught  # child reports engine errors to the gateway
                traceback.print_exc()
                if stream:
                    self._send_sse_error(exc)
                else:
                    self._send_json(*_error(f"audio generation failed: {exc}", 500))
            finally:
                _unlink_all(files)

        def _stream_completion(
            self,
            files: list[str],
            prompt: str | None,
            kwargs: dict[str, Any],
            request_id: str,
            include_usage: bool,
        ) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            usage: dict[str, int] | None = None
            with state.lock:
                generator = state.generate(files, prompt, **kwargs, stream=True)
                for result in generator:
                    text = str(getattr(result, "text", "") or "")
                    if not text:
                        continue
                    self.wfile.write(_sse_chunk(state.model_name, request_id, content=text, finish=None, usage=None))
                    self.wfile.flush()
                    if getattr(result, "is_final", False):
                        usage = _usage(
                            getattr(result, "prompt_tokens", 0) or 0,
                            getattr(result, "generation_tokens", 0) or 0,
                        )
            self.wfile.write(
                _sse_chunk(
                    state.model_name, request_id, content=None, finish="stop", usage=usage if include_usage else None
                )
            )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def _send_sse_error(self, exc: Exception) -> None:
            traceback.print_exc()
            payload = {"error": {"message": f"audio generation failed: {exc}", "type": "server_error"}}
            try:
                self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

    return AudioHandler


def _self_warmup(state: AudioState) -> None:
    """Compile Metal graphs once at startup so the first real request is fast.

    Non-fatal: a warmup hiccup must not fail the whole load — the model may
    still answer real requests. Runs before the port binds, so wait_healthy
    naturally waits for it.
    """
    try:
        import numpy as np

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            with wave.open(tmp, "wb") as wav:  # wave.open returns Wave_write for "wb"; pylint infers the union
                # pylint: disable=no-member
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(_WARMUP_SR)
                wav.writeframes(np.zeros(_WARMUP_SR // 4, dtype=np.int16).tobytes())
                # pylint: enable=no-member
            silence = tmp.name
        try:
            with state.lock:
                state.generate([silence], None, max_tokens=1)
            print(f"[mlx-edge-audio] warmup complete: {state.model_name}", flush=True)
        finally:
            _unlink_all([silence])
    except Exception as exc:  # pylint: disable=broad-exception-caught  # warmup is best-effort
        print(f"[mlx-edge-audio] warmup skipped: {exc}", flush=True)


def serve(state: AudioState, host: str, port: int) -> None:
    state.load()
    _self_warmup(state)
    httpd = ThreadingHTTPServer((host, port), build_handler(state))
    print(f"[mlx-edge-audio] serving {state.model_name} on {host}:{port}", flush=True)
    httpd.serve_forever()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="mlx-edge audio-LM server (mlx-audio)")
    parser.add_argument("--model", required=True, help="path or HF repo of the audio-LM checkpoint")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args, unknown = parser.parse_known_args(argv)
    if unknown:
        print(f"[mlx-edge-audio] ignoring unknown args: {' '.join(unknown)}", flush=True)
    serve(AudioState(args.model), args.host, args.port)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except Exception as exc:  # pylint: disable=broad-exception-caught  # child exits nonzero with a clear cause
        print(f"[mlx-edge-audio] fatal: {exc}", file=sys.stderr, flush=True)
        traceback.print_exc()
        raise SystemExit(1) from exc
