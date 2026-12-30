"""Tests for mlx_edge.audio_server."""

# Test-suite conventions: terse unittest style (no docstrings), pokes private
# members under test, and re-imports lazily inside methods.
# pylint: disable=missing-class-docstring,missing-function-docstring,protected-access,redefined-outer-name,reimported,too-few-public-methods,too-many-public-methods,too-many-lines,unused-argument,duplicate-code

import base64
import json
import threading
import types
import unittest
from pathlib import Path
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from mlx_edge.audio_server import (
    AudioState,
    MAX_TOKENS_CAP,
    _generation_kwargs,
    build_handler,
    decode_audio_part,
    parse_chat_messages,
)
from mlx_edge.pool import free_port


class FakeModel:
    """Stands in for a mlx-audio audio-LM; records generate() calls."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def generate(self, audio, prompt, *, max_tokens, temperature, top_p, stream=False):
        self.calls.append(
            {
                "audio": audio,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "stream": stream,
                "sizes": [len(Path(path).read_bytes()) for path in audio],
            }
        )
        if stream:

            def gen():
                yield types.SimpleNamespace(
                    text="heard ", is_final=False, prompt_tokens=5, generation_tokens=1
                )
                yield types.SimpleNamespace(
                    text="it fine", is_final=True, prompt_tokens=5, generation_tokens=3
                )

            return gen()
        return types.SimpleNamespace(
            text="heard it fine", prompt_tokens=5, generation_tokens=3, total_tokens=8
        )


class ParseMessagesTests(unittest.TestCase):
    def test_string_content(self):
        prompt, audio = parse_chat_messages([{"role": "user", "content": "describe this"}])
        self.assertEqual(prompt, "describe this")
        self.assertEqual(audio, [])

    def test_mixed_parts_keep_order(self):
        spec = {"data": "AAAA", "format": "wav"}
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "intro"},
                    {"type": "input_audio", "input_audio": spec},
                    {"type": "text", "text": "outro"},
                ],
            },
            {"role": "assistant", "content": "prior turn"},
        ]
        prompt, audio = parse_chat_messages(messages)
        self.assertEqual(prompt, "intro\noutro\nprior turn")
        self.assertEqual(audio, [spec])

    def test_junk_parts_ignored(self):
        messages = [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}, 42]},
            {"role": "user"},
            "not-a-dict",
        ]
        prompt, audio = parse_chat_messages(messages)
        self.assertEqual(prompt, "")
        self.assertEqual(audio, [])

    def test_audio_part_without_data_ignored(self):
        messages = [
            {"role": "user", "content": [{"type": "input_audio", "input_audio": {"format": "wav"}}]}
        ]
        _, audio = parse_chat_messages(messages)
        self.assertEqual(audio, [])


class DecodeAudioPartTests(unittest.TestCase):
    def test_roundtrip(self):
        raw = b"\x00\x01fake-wav"
        suffix, out = decode_audio_part({"data": base64.b64encode(raw).decode(), "format": "wav"})
        self.assertEqual(suffix, ".wav")
        self.assertEqual(out, raw)

    def test_data_uri_stripped(self):
        raw = b"abc"
        uri = "data:audio/wav;base64," + base64.b64encode(raw).decode()
        _, out = decode_audio_part({"data": uri})
        self.assertEqual(out, raw)

    def test_invalid_base64_raises(self):
        with self.assertRaises(ValueError):
            decode_audio_part({"data": "!!!not-base64!!!"})

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            decode_audio_part({"data": ""})

    def test_unknown_format_falls_back_to_wav(self):
        suffix, _ = decode_audio_part({"data": base64.b64encode(b"x").decode(), "format": "audio/mp3;codec=x"})
        self.assertEqual(suffix, ".wav")

    def test_known_format_kept(self):
        suffix, _ = decode_audio_part({"data": base64.b64encode(b"x").decode(), "format": "MP3"})
        self.assertEqual(suffix, ".mp3")


class GenerationKwargsTests(unittest.TestCase):
    def test_defaults_dropped(self):
        self.assertEqual(_generation_kwargs({}), {})

    def test_valid_values_pass(self):
        kwargs = _generation_kwargs({"temperature": 0.3, "top_p": 0.9, "max_tokens": 512})
        self.assertEqual(kwargs, {"temperature": 0.3, "top_p": 0.9, "max_tokens": 512})

    def test_out_of_range_dropped(self):
        self.assertEqual(_generation_kwargs({"temperature": 5, "top_p": 0}), {})

    def test_max_tokens_capped(self):
        self.assertEqual(_generation_kwargs({"max_tokens": 10**9})["max_tokens"], MAX_TOKENS_CAP)


class AudioServerHttpTests(unittest.TestCase):
    def setUp(self):
        self.model = FakeModel()
        self.state = AudioState("/models/Qwen2-Audio-7B-Instruct-4bit", model=self.model)
        self.port = free_port()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", self.port), build_handler(self.state))
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.port}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def _post(self, path: str, payload: dict) -> tuple[int, bytes]:
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(payload).encode(),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()

    def _audio_part(self, raw: bytes = b"RIFF-fake") -> dict:
        return {"type": "input_audio", "input_audio": {"data": base64.b64encode(raw).decode(), "format": "wav"}}

    def test_health_and_models(self):
        with urllib.request.urlopen(f"{self.base}/health", timeout=5) as resp:
            body = json.loads(resp.read())
        self.assertEqual(body["ok"], True)
        self.assertEqual(body["model"], "Qwen2-Audio-7B-Instruct-4bit")
        with urllib.request.urlopen(f"{self.base}/v1/models", timeout=5) as resp:
            body = json.loads(resp.read())
        self.assertEqual(body["data"][0]["id"], "Qwen2-Audio-7B-Instruct-4bit")
        self.assertEqual(body["data"][0]["owned_by"], "mlx-audio")

    def test_chat_completion_non_stream(self):
        status, raw = self._post(
            "/v1/chat/completions",
            {
                "model": "whatever",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "What song is this?"},
                            self._audio_part(b"RIFF-1234"),
                        ],
                    }
                ],
                "temperature": 0.2,
            },
        )
        self.assertEqual(status, 200)
        body = json.loads(raw)
        self.assertEqual(body["choices"][0]["message"]["content"], "heard it fine")
        self.assertEqual(body["usage"], {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8})
        call = self.model.calls[0]
        self.assertEqual(call["prompt"], "What song is this?")
        self.assertEqual(call["sizes"], [9])
        self.assertEqual(call["temperature"], 0.2)
        self.assertEqual(call["stream"], False)
        # Staged audio files are cleaned up after the call.
        import os

        for path in call["audio"]:
            self.assertFalse(os.path.exists(path))

    def test_chat_completion_requires_audio(self):
        status, raw = self._post(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(status, 400)
        self.assertIn("input_audio", json.loads(raw)["error"]["message"])

    def test_chat_completion_rejects_bad_base64(self):
        status, _ = self._post(
            "/v1/chat/completions",
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "x"},
                            {"type": "input_audio", "input_audio": {"data": "@@@@"}},
                        ],
                    }
                ]
            },
        )
        self.assertEqual(status, 400)

    def test_chat_completion_stream(self):
        status, raw = self._post(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": [{"type": "text", "text": "go"}, self._audio_part()]}],
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        self.assertEqual(status, 200)
        events = [
            line[len("data: ") :]
            for line in raw.decode().split("\n\n")
            if line.startswith("data: ")
        ]
        self.assertEqual(events[-1], "[DONE]")
        chunks = [json.loads(event) for event in events[:-1]]
        text = "".join(
            chunk["choices"][0]["delta"].get("content", "") for chunk in chunks if chunk["choices"]
        )
        self.assertEqual(text, "heard it fine")
        final = [chunk for chunk in chunks if chunk["choices"][0]["finish_reason"]]
        self.assertEqual(len(final), 1)
        self.assertEqual(final[0]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(final[0]["usage"]["completion_tokens"], 3)
        self.assertEqual(self.model.calls[0]["stream"], True)


if __name__ == "__main__":
    unittest.main()
