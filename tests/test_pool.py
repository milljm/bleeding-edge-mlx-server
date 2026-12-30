"""Tests for mlx_edge.pool."""

# Test-suite conventions: terse unittest style (no docstrings), pokes private
# members under test, and re-imports lazily inside methods.
# pylint: disable=missing-class-docstring,missing-function-docstring,protected-access,redefined-outer-name,reimported,too-few-public-methods,too-many-public-methods,too-many-lines,unused-argument,duplicate-code

import io
import json
import os
import sys
import threading
import time
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from mlx_edge.pool import (
    Inflight,
    ModelPool,
    annotate_load_error,
    basename_id,
    child_env,
    default_spawn,
    missing_module_hint,
    names_match,
    owned_by,
    server_argv,
    spawn_argv,
    unique_public_id,
    wait_healthy,
    warmup_engine,
)


class DummyProc:
    stdout = None

    def poll(self):
        return None

    def terminate(self):
        return None

    def wait(self, timeout=None):
        return 0

    def kill(self):
        return None


class PoolTests(unittest.TestCase):
    def _pool(self) -> ModelPool:
        return ModelPool(spawn=lambda *_a, **_k: None, wait=lambda *_a, **_k: None)

    def test_hot_load_two_models(self):
        pool = self._pool()
        pool.load("lm", "mlx-community/Qwen3-8B-4bit")
        pool.load("vlm", "mlx-community/Qwen2.5-VL-7B-Instruct-4bit")
        self.assertEqual(len(pool.list()), 2)
        self.assertEqual(pool.resolve("mlx-community/Qwen3-8B-4bit").engine, "lm")
        self.assertEqual(pool.resolve("Qwen2.5-VL-7B-Instruct-4bit").engine, "vlm")
        self.assertEqual(pool.list()[0].public_id, "Qwen3-8B-4bit")

    def test_resolve_basename_case_insensitive(self):
        pool = self._pool()
        pool.load("lm", "/Users/me/.lmstudio/models/thetom-ai/MiniMax-M2.7-ConfigI-MLX")
        item = pool.resolve("minimax-m2.7-configi-mlx")
        self.assertIsNotNone(item)
        self.assertEqual(item.public_id, "MiniMax-M2.7-ConfigI-MLX")
        self.assertTrue(names_match("MiniMax-M2.7-ConfigI-MLX", "minimax-m2.7-configi-mlx"))

    def test_vlm_child_disables_token_queue_timeout(self):
        with mock.patch.dict("os.environ", {}, clear=False):
            os.environ.pop("MLX_VLM_TOKEN_QUEUE_TIMEOUT", None)
            vlm = child_env("vlm")
            lm = child_env("lm")
        self.assertEqual(vlm["MLX_VLM_TOKEN_QUEUE_TIMEOUT"], "0")
        self.assertNotIn("MLX_VLM_TOKEN_QUEUE_TIMEOUT", lm)
        with mock.patch.dict("os.environ", {"MLX_VLM_TOKEN_QUEUE_TIMEOUT": "120"}):
            self.assertEqual(child_env("vlm")["MLX_VLM_TOKEN_QUEUE_TIMEOUT"], "120")

    def test_child_env_merges_extra_env_over_defaults(self):
        env = child_env("vlm", {"APC_ENABLED": "1"})
        self.assertEqual(env["APC_ENABLED"], "1")
        self.assertEqual(env["MLX_VLM_TOKEN_QUEUE_TIMEOUT"], "0")
        # User-exported values still win when no explicit override is passed.
        with mock.patch.dict("os.environ", {"APC_ENABLED": "0"}):
            self.assertEqual(child_env("vlm")["APC_ENABLED"], "0")
            self.assertEqual(child_env("vlm", {"APC_ENABLED": "1"})["APC_ENABLED"], "1")

    def test_default_spawn_merges_env(self):
        with mock.patch("mlx_edge.pool.subprocess.Popen") as popen:
            popen.return_value = DummyProc()
            default_spawn("vlm", "vision", 9, [], {"APC_ENABLED": "1"})
        _, kwargs = popen.call_args
        self.assertEqual(kwargs["env"]["APC_ENABLED"], "1")
        self.assertEqual(kwargs["env"]["MLX_VLM_TOKEN_QUEUE_TIMEOUT"], "0")

    def test_load_threads_env_into_spawn_and_records_it(self):
        seen: list[dict[str, str] | None] = []
        pool = ModelPool(
            spawn=lambda _e, _m, _p, _a, env: (seen.append(env), DummyProc())[1],
            wait=lambda *_a, **_k: None,
        )
        item = pool.load(
            "vlm", "vision", ["--vision-cache-size", "8"], env={"APC_ENABLED": "1", "APC_NUM_BLOCKS": "4096"}
        )
        self.assertEqual(seen, [{"APC_ENABLED": "1", "APC_NUM_BLOCKS": "4096"}])
        self.assertEqual(item.env, {"APC_ENABLED": "1", "APC_NUM_BLOCKS": "4096"})

    def test_load_env_ignores_non_scalar_values(self):
        pool = ModelPool(spawn=lambda *_a, **_k: DummyProc(), wait=lambda *_a, **_k: None)
        item = pool.load("vlm", "vision", env={"APC_ENABLED": "1", "BAD": {"x": 1}})
        self.assertEqual(item.env, {"APC_ENABLED": "1"})

    def test_openai_id_is_basename(self):
        pool = self._pool()
        item = pool.load("lm", "/models/thetom-ai/MiniMax-M2.7-ConfigI-MLX")
        self.assertEqual(item.as_openai()["id"], "MiniMax-M2.7-ConfigI-MLX")
        self.assertEqual(unique_public_id("/a/MiniMax", ["MiniMax"]), "a/MiniMax")

    def test_hub_snapshot_public_id_is_repo_name(self):
        path = (
            "/Users/me/.cache/huggingface/hub/models--ResembleAI--chatterbox"
            "/snapshots/05e904af2b5c7f8e482687a9d7336c5c824467d9"
        )
        self.assertEqual(basename_id(path), "chatterbox")
        pool = self._pool()
        item = pool.load("tts", path)
        self.assertEqual(item.public_id, "chatterbox")
        self.assertEqual(item.as_openai()["id"], "chatterbox")
        self.assertIsNotNone(pool.resolve("chatterbox"))
        self.assertIsNotNone(pool.resolve("05e904af2b5c7f8e482687a9d7336c5c824467d9"))

    def test_reload_replaces_same_id(self):
        pool = self._pool()
        first = pool.load("lm", "qwen")
        second = pool.load("lm", "qwen")
        self.assertEqual(len(pool.list()), 1)
        self.assertGreaterEqual(second.started_at, first.started_at)
        self.assertEqual(second.args, [])
        third = pool.load("lm", "qwen", ["--temp", "0.7"])
        self.assertEqual(len(pool.list()), 1)
        self.assertEqual(third.args, ["--temp", "0.7"])

    def test_unload_leaves_others(self):
        pool = self._pool()
        pool.load("lm", "a")
        pool.load("lm", "b")
        pool.unload("a")
        self.assertIsNone(pool.resolve("a"))
        self.assertEqual(pool.resolve("b").model, "b")
        self.assertEqual(len(pool.list()), 1)

    def test_resolve_default_is_first(self):
        pool = self._pool()
        pool.load("lm", "first")
        pool.load("lm", "second")
        self.assertEqual(pool.resolve(None).model, "first")

    def test_openai_list_shape(self):
        pool = self._pool()
        item = pool.load("vlm", "vision")
        row = item.as_openai()
        self.assertEqual(row["id"], "vision")
        self.assertEqual(row["owned_by"], "mlx-vlm")
        self.assertEqual(row["object"], "model")
        self.assertNotIn("context_length", row)

    def test_openai_exposes_context_window(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import json

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "MiniMax-M2.7-ConfigI-MLX"
            path.mkdir()
            (path / "config.json").write_text(
                json.dumps({"model_type": "qwen3", "max_position_embeddings": 196608}),
                encoding="utf-8",
            )
            (path / "model.safetensors").write_bytes(b"w")
            pool = self._pool()
            item = pool.load("lm", str(path))
            self.assertEqual(item.context, 196608)
            row = item.as_openai()
            self.assertEqual(row["context_length"], 196608)
            self.assertEqual(row["max_model_len"], 196608)
            self.assertEqual(row["max_context_length"], 196608)
            native = item.as_lmstudio()
            self.assertEqual(native["type"], "llm")
            self.assertEqual(native["state"], "loaded")
            self.assertEqual(native["max_context_length"], 196608)
            self.assertEqual(native["loaded_context_length"], 196608)

    def test_lm_server_argv_not_deprecated_module(self):
        argv = server_argv("lm")
        self.assertEqual(argv[-2:], ["mlx_lm", "server"])
        self.assertNotIn("mlx_lm.server", argv)

    def test_embed_spawn_uses_embedding_model_flag(self):
        argv = spawn_argv("embed", "/models/Qwen3-Embedding-0.6B", 9, ["--host", "0.0.0.0", "--model", "nope"])
        self.assertIn("mlx_vlm.server", argv)
        self.assertIn("--embedding-model", argv)
        self.assertEqual(argv[argv.index("--embedding-model") + 1], "/models/Qwen3-Embedding-0.6B")
        self.assertNotIn("--model", argv)
        self.assertEqual(argv[argv.index("--port") + 1], "9")

    def test_tts_spawn_uses_tts_model_flag(self):
        argv = spawn_argv("tts", "/models/Kokoro-82M", 9, ["--model", "nope"])
        self.assertIn("mlx_vlm.server", argv)
        self.assertIn("--tts-model", argv)
        self.assertEqual(argv[argv.index("--tts-model") + 1], "/models/Kokoro-82M")
        self.assertNotIn("--model", argv)

    def test_stt_spawn_uses_stt_model_flag(self):
        argv = spawn_argv("stt", "/models/whisper-tiny", 11, [])
        self.assertIn("--stt-model", argv)
        self.assertEqual(argv[argv.index("--stt-model") + 1], "/models/whisper-tiny")
        self.assertNotIn("--model", argv)

    def test_rerank_and_image_spawn_flags(self):
        rerank = spawn_argv("rerank", "/models/Qwen3-Reranker-0.6B", 12, ["--model", "nope"])
        self.assertIn("--reranker-model", rerank)
        self.assertEqual(rerank[rerank.index("--reranker-model") + 1], "/models/Qwen3-Reranker-0.6B")
        self.assertNotIn("--model", rerank)
        image = spawn_argv("image", "/models/FLUX.1-schnell", 13, [])
        self.assertIn("--image-model", image)
        self.assertEqual(image[image.index("--image-model") + 1], "/models/FLUX.1-schnell")
        self.assertNotIn("--model", image)

    def test_embed_openai_owned_by(self):
        pool = self._pool()
        item = pool.load("embed", "/models/Qwen3-Embedding-0.6B")
        self.assertEqual(item.as_openai()["owned_by"], "mlx-embed")
        self.assertEqual(item.as_openai()["id"], "Qwen3-Embedding-0.6B")

    def test_warmup_embed_posts_embeddings(self):
        recorded: dict = {}

        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return b'{"data":[]}'

        def fake_urlopen(req, timeout=None):
            recorded["url"] = req.full_url
            recorded["body"] = json.loads(req.data.decode())
            recorded["timeout"] = timeout
            return FakeResp()

        with mock.patch("urllib.request.urlopen", fake_urlopen):
            pool = ModelPool(spawn=lambda *_a, **_k: DummyProc(), wait=lambda *_a, **_k: None)
            item = pool.load("embed", "/models/Qwen3-Embedding-0.6B")
        self.assertIn("/v1/embeddings", recorded["url"])
        self.assertEqual(recorded["body"]["model"], "/models/Qwen3-Embedding-0.6B")
        self.assertEqual(item.engine, "embed")

    def test_warmup_http_error_unloads(self):
        def fake_urlopen(req, timeout=None):
            raise urllib.error.HTTPError(
                req.full_url,
                400,
                "Bad Request",
                hdrs=None,
                fp=io.BytesIO(b'{"detail":"1 bit is not supported"}'),
            )

        killed: list[str] = []

        class Live(DummyProc):
            def terminate(self):
                killed.append("term")

        with mock.patch("urllib.request.urlopen", fake_urlopen):
            pool = ModelPool(spawn=lambda *_a, **_k: Live(), wait=lambda *_a, **_k: None)
            with self.assertRaises(RuntimeError) as ctx:
                pool.load("lm", "/models/Bonsai-4B-mlx-1bit")
        self.assertIn("warmup", str(ctx.exception).lower())
        self.assertEqual(pool.list(), [])
        self.assertEqual(killed, ["term"])

    def test_load_does_not_fetch_template_for_hub_id(self):
        with mock.patch("mlx_edge.pool.template_for_spawn", side_effect=lambda model, extra: extra) as tmpl:
            pool = self._pool()
            pool.load("lm", "qwen")
            tmpl.assert_called_once()
            self.assertEqual(tmpl.call_args[0][0], "qwen")

    def test_vlm_load_skips_chat_template_inject(self):
        """mlx-vlm.server has no --chat-template; injecting it would crash the child."""
        with mock.patch("mlx_edge.pool.template_for_spawn") as tmpl:
            pool = self._pool()
            pool.load("vlm", "vision")
            tmpl.assert_not_called()

    def test_warmup_skipped_when_spawn_returns_none(self):
        with mock.patch("mlx_edge.pool.warmup_engine") as warm:
            pool = self._pool()
            pool.load("lm", "qwen")
            warm.assert_not_called()

    def test_wait_aborts_when_process_exits(self):
        class Dead:
            returncode = 9

            def poll(self):
                return 9

            def terminate(self):
                return None

            def wait(self, timeout=None):
                return 9

            def kill(self):
                return None

        pool = ModelPool(spawn=lambda *_a, **_k: Dead(), wait=wait_healthy)
        with self.assertRaises(RuntimeError) as ctx:
            pool.load("lm", "broken")
        self.assertIn("exited with code 9", str(ctx.exception))

    def test_load_warms_once(self):
        with mock.patch("mlx_edge.pool.warmup_engine") as warm:
            pool = ModelPool(spawn=lambda *_a, **_k: DummyProc(), wait=lambda *_a, **_k: None)
            pool.load("lm", "/m/Qwen")
            pool.load("embed", "/m/embed")
            self.assertEqual(warm.call_count, 2)

    def test_load_error_hints_build_help(self):
        msg = annotate_load_error("MiniMax-M3 exited with code 1")
        self.assertIn("mlx-edge build --help", msg)
        self.assertIn("MiniMax-M3", msg)
        again = annotate_load_error(msg)
        self.assertEqual(again.count("mlx-edge build"), 1)

    def test_stop_generation_triggers_inflight(self):
        with mock.patch("mlx_edge.pool.warmup_engine"):
            pool = ModelPool(spawn=lambda *_a, **_k: DummyProc(), wait=lambda *_a, **_k: None)
            chat = pool.load("lm", "/m/MiniMax")
            closed = []
            job = pool.track_request(chat.public_id)
            job.set_close(lambda: closed.append(True))
            pool.progress.begin(chat.public_id, "lm", stream=True)
            stopped = pool.stop_generation("MiniMax")
            self.assertEqual(stopped, [chat.public_id])
            self.assertTrue(job.abort.is_set())
            self.assertEqual(closed, [True])
            self.assertEqual(pool.progress.snapshot()["models"][0]["phase"], "idle")
            self.assertEqual(pool.stop_generation("MiniMax"), [])
            idle = Inflight("x")
            idle.trigger()
            self.assertTrue(idle.abort.is_set())


class _HealthStub:
    """Tiny /health (+ 404 /v1/models) server scripted per test."""

    def __init__(self, payloads: list[dict]) -> None:
        remaining = list(payloads)

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802 - http.server API
                if self.path == "/health":
                    body = json.dumps(
                        remaining.pop(0) if remaining else {"status": "ok"}
                    ).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def port(self) -> int:
        return self._server.server_address[1]

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()


class PreloadGateTests(unittest.TestCase):
    """mlx-vlm >= 0.8 binds the port and serves /health while it preloads."""

    def setUp(self):
        self._stub = None

    def tearDown(self):
        stub = getattr(self, "_stub", None)
        if stub is not None:
            stub.stop()

    def _start(self, payloads: list[dict]) -> int:
        self._stub = _HealthStub(payloads)
        return self._stub.port

    def test_waits_until_preload_finishes(self):
        port = self._start([
            {"preload_in_progress": True, "preload_failures": {}},
            {"preload_in_progress": True, "preload_failures": {}},
            {"preload_in_progress": False, "preload_failures": {}},
        ])
        started = time.monotonic()
        wait_healthy(port, timeout=5.0)
        # Two 0.2s polls must pass before the third payload reports ready.
        self.assertGreaterEqual(time.monotonic() - started, 0.4)

    def test_preload_failure_fails_fast(self):
        port = self._start([
            {
                "preload_in_progress": False,
                "preload_failures": {"bad/repo": "Repository Not Found"},
            }
        ])
        with self.assertRaises(RuntimeError) as ctx:
            wait_healthy(port, timeout=5.0)
        self.assertIn("preload failed", str(ctx.exception))
        self.assertIn("Repository Not Found", str(ctx.exception))

    def test_plain_health_stays_immediate(self):
        """mlx-lm's /health has no preload fields: first 200 still wins."""
        port = self._start([{"status": "ok"}])
        wait_healthy(port, timeout=5.0)


class WarmupRetryTests(unittest.TestCase):
    def test_retries_model_loading_503_then_succeeds(self):
        from mlx_edge.pool import LoadedModel

        attempts: list[int] = []

        class Resp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b'{"choices":[]}'

        def fake_urlopen(req, timeout=None):
            attempts.append(1)
            if len(attempts) == 1:
                raise urllib.error.HTTPError(
                    req.full_url,
                    503,
                    "Service Unavailable",
                    hdrs={"Retry-After": "0.2"},
                    fp=io.BytesIO(
                        b'{"detail":{"code":"model_loading","message":"Startup preloading is in progress"}}'
                    ),
                )
            return Resp()

        item = LoadedModel(id="vision", engine="vlm", model="vision", port=9, started_at=0.0)
        with mock.patch("urllib.request.urlopen", fake_urlopen):
            warmup_engine(item, timeout=10.0)
        self.assertEqual(len(attempts), 2)

    def test_non_retryable_warmup_error_still_raises(self):
        from mlx_edge.pool import LoadedModel

        def fake_urlopen(req, timeout=None):
            raise urllib.error.HTTPError(
                req.full_url,
                400,
                "Bad Request",
                hdrs=None,
                fp=io.BytesIO(b'{"detail":"1 bit is not supported"}'),
            )

        item = LoadedModel(id="m", engine="lm", model="/models/Bonsai", port=9, started_at=0.0)
        with mock.patch("urllib.request.urlopen", fake_urlopen):
            with self.assertRaises(RuntimeError) as ctx:
                warmup_engine(item, timeout=10.0)
        self.assertIn("warmup HTTP 400", str(ctx.exception))

    def test_warmup_skips_audio_engine(self):
        from mlx_edge.pool import LoadedModel

        item = LoadedModel(id="a", engine="audio", model="/models/Qwen2-Audio-7B", port=9, started_at=0.0)
        with mock.patch("urllib.request.urlopen") as urlopen:
            warmup_engine(item, timeout=1.0)
        urlopen.assert_not_called()


class AudioEngineTests(unittest.TestCase):
    """The `audio` kind spawns the edge-owned mlx-audio child."""

    def test_server_argv_audio_uses_edge_child(self):
        self.assertEqual(
            server_argv("audio"),
            [sys.executable, "-u", "-m", "mlx_edge.audio_server"],
        )

    def test_spawn_argv_audio_model_flag(self):
        argv = spawn_argv(
            "audio",
            "/models/Qwen2-Audio-7B",
            9,
            ["--host", "0.0.0.0", "--port", "1", "--model", "x", "--max-tokens", "8"],
        )
        self.assertEqual(
            argv,
            [
                sys.executable,
                "-u",
                "-m",
                "mlx_edge.audio_server",
                "--model",
                "/models/Qwen2-Audio-7B",
                "--host",
                "127.0.0.1",
                "--port",
                "9",
                "--max-tokens",
                "8",
            ],
        )

    def test_owned_by_audio(self):
        self.assertEqual(owned_by("audio"), "mlx-audio")

    def test_audio_capability_rows(self):
        from mlx_edge.pool import LoadedModel

        item = LoadedModel(id="a", engine="audio", model="/models/Qwen2-Audio-7B", port=1, started_at=0.0)
        self.assertEqual(
            item.as_openai()["capabilities"],
            {"audio_input": True, "function_calling": False, "tool_use": False},
        )
        lm_row = item.as_lmstudio()
        self.assertEqual(lm_row["type"], "llm")
        self.assertTrue(lm_row["capabilities"]["audio_input"])
        self.assertFalse(lm_row["capabilities"]["speech"])
        self.assertFalse(lm_row["capabilities"]["transcription"])


class MissingModuleHintTests(unittest.TestCase):
    def test_hint_from_log_lines(self):
        rows = [
            {"text": "Traceback (most recent call last):"},
            {"text": "ModuleNotFoundError: No module named 'cryptography'"},
        ]
        hint = missing_module_hint(rows)
        self.assertIn("cryptography", hint)
        self.assertIn("uv pip install cryptography", hint)

    def test_no_hint_when_clean(self):
        self.assertEqual(missing_module_hint([{"text": "all good"}]), "")

    def test_load_surfaces_missing_module(self):
        class Exited(DummyProc):
            returncode = 1

        pool = ModelPool(spawn=lambda *_a, **_k: Exited(), wait=lambda *_a, **_k: None)
        pool.logs.append("vision", "vlm", "ModuleNotFoundError: No module named 'cryptography'")

        def failing_wait(*_a, **_k):
            raise RuntimeError("vision exited with code 1")

        pool._wait = failing_wait
        with self.assertRaises(RuntimeError) as ctx:
            pool.load("vlm", "vision")
        message = str(ctx.exception)
        self.assertIn("exited with code 1", message)
        self.assertIn("cryptography", message)
        self.assertNotIn("mlx-edge build", message)


if __name__ == "__main__":
    unittest.main()
