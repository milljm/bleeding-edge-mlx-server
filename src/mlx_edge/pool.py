"""In-process registry of hot-loaded mlx-lm / mlx-vlm children."""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from mlx_edge.engines import get_engine
from mlx_edge.logs import LogBuffer
from mlx_edge.modelnames import names_match, normalize_name
from mlx_edge.progress import ProgressTracker
from mlx_edge.scan import context_window
from mlx_edge.templates import template_for_spawn


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def strip_bind_args(extra: list[str]) -> list[str]:
    """Children always bind 127.0.0.1:ephemeral. Drop competing --host/--port."""
    return strip_named_args(extra, {"--host", "--port"})


def strip_named_args(extra: list[str], names: set[str]) -> list[str]:
    """Drop --flag and --flag=value occurrences from an engine arg list."""
    out: list[str] = []
    skip = False
    prefixes = tuple(name + "=" for name in names)
    for arg in extra:
        if skip:
            skip = False
            continue
        if arg in names:
            skip = True
            continue
        if arg.startswith(prefixes):
            continue
        out.append(arg)
    return out


def basename_id(path: str) -> str:
    """Repo name for a Hugging Face hub snapshot path; plain basename otherwise."""
    p = Path(path.replace("\\", "/").rstrip("/"))
    # Hugging Face hub checkout is .../models--org--name/snapshots/<sha>.
    # Advertise the repo name, not the commit.
    if p.parent.name == "snapshots":
        hub = p.parent.parent.name
        if hub.startswith("models--"):
            body = hub[len("models--") :]
            if "--" in body:
                return body.split("--", 1)[-1]
            if body:
                return body
    return p.name or path


def unique_public_id(path: str, taken: list[str]) -> str:
    taken_n = {normalize_name(t) for t in taken if t}
    base = basename_id(path)
    if normalize_name(base) not in taken_n:
        return base
    parent = Path(path.replace("\\", "/")).parent.name
    candidate = f"{parent}/{base}" if parent else base
    if normalize_name(candidate) not in taken_n:
        return candidate
    return path


def names_for(item: "LoadedModel") -> list[str]:
    out = [
        item.id,
        item.model,
        item.public_id,
        basename_id(item.model),
        Path(item.model.replace("\\", "/").rstrip("/")).name,
    ]
    return [n for n in out if n]


def annotate_load_error(message: str) -> str:
    """Point at `mlx-edge build --help` when an architecture is missing from the engine."""
    text = (message or "Serve failed").rstrip()
    if "mlx-edge build" in text:
        return text
    return (
        f"{text}\n"
        "Hint: if this architecture is missing from mlx-lm / mlx-vlm, "
        "run mlx-edge build --help"
    )


def server_argv(engine_id: str) -> list[str]:
    """Prefer `python -m mlx_lm server` — `python -m mlx_lm.server` is deprecated."""
    if engine_id == "lm":
        return [sys.executable, "-u", "-m", "mlx_lm", "server"]
    if engine_id in {"vlm", "embed", "tts", "stt", "rerank", "image"}:
        return [sys.executable, "-u", "-m", "mlx_vlm.server"]
    engine = get_engine(engine_id)
    if not engine.server_module:
        raise RuntimeError(f"{engine.dist} has no server")
    return [sys.executable, "-u", "-m", engine.server_module]


KIND_MODEL_FLAG = {
    "embed": "--embedding-model",
    "tts": "--tts-model",
    "stt": "--stt-model",
    "rerank": "--reranker-model",
    "image": "--image-model",
}


def spawn_argv(engine_id: str, model: str, port: int, extra: list[str]) -> list[str]:
    extra = strip_bind_args(list(extra or []))
    extra = strip_named_args(extra, {"--model", *KIND_MODEL_FLAG.values()})
    flag = KIND_MODEL_FLAG.get(engine_id, "--model")
    return [
        *server_argv(engine_id),
        flag,
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        *extra,
    ]


def owned_by(engine: str) -> str:
    return {
        "lm": "mlx-lm",
        "vlm": "mlx-vlm",
        "embed": "mlx-embed",
        "tts": "mlx-tts",
        "stt": "mlx-stt",
        "audio": "mlx-audio",
        "rerank": "mlx-rerank",
        "image": "mlx-image",
    }.get(engine, "mlx-lm")


@dataclass
class LoadedModel:
    """One loaded child server: identity, port, proc, and OpenAI/LM Studio rows."""

    id: str
    engine: str
    model: str
    port: int
    started_at: float
    proc: subprocess.Popen[bytes] | None = None
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    public_id: str = ""
    context: int | None = None

    def __post_init__(self) -> None:
        if not self.public_id:
            self.public_id = basename_id(self.model)
        if self.id == self.model:
            self.id = self.public_id
        if self.context is None:
            self.context = context_window(self.model)

    def as_openai(self) -> dict[str, object]:
        """OpenAI /v1/models row, with capability flags per engine kind."""
        row: dict[str, object] = {
            "id": self.public_id,
            "object": "model",
            "created": int(self.started_at),
            "owned_by": owned_by(self.engine),
        }
        if self.context and self.context > 0:
            n = int(self.context)
            # OpenRouter / Cline OpenAI-compat, vLLM, LM Studio native.
            row["context_length"] = n
            row["max_model_len"] = n
            row["max_context_length"] = n
            row["n_ctx"] = n
        if self.engine == "embed":
            pass
        elif self.engine == "tts":
            row["capabilities"] = {"speech": True}
        elif self.engine == "stt":
            row["capabilities"] = {"transcription": True}
        elif self.engine == "audio":
            row["capabilities"] = {"audio_input": True, "function_calling": False, "tool_use": False}
        elif self.engine == "rerank":
            row["capabilities"] = {"rerank": True}
        elif self.engine == "image":
            row["capabilities"] = {"image_generation": True}
        else:
            row["capabilities"] = {
                "vision": self.engine == "vlm",
                "function_calling": True,
                "tool_use": True,
            }
        return row

    def as_lmstudio(self) -> dict[str, object]:
        """LM Studio /api/v0/models row shape."""
        kind = {
            "lm": "llm",
            "vlm": "vlm",
            "embed": "embeddings",
            "tts": "tts",
            "stt": "stt",
            "rerank": "rerank",
            "image": "image",
        }.get(self.engine, "llm")
        row: dict[str, object] = {
            "id": self.public_id,
            "object": "model",
            "type": kind,
            "publisher": owned_by(self.engine),
            "arch": self.engine,
            "state": "loaded",
        }
        if self.context and self.context > 0:
            n = int(self.context)
            row["max_context_length"] = n
            row["loaded_context_length"] = n
        row["capabilities"] = {
            "vision": self.engine == "vlm",
            "tool_use": self.engine in {"lm", "vlm"},
            "speech": self.engine == "tts",
            "transcription": self.engine == "stt",
            "audio_input": self.engine == "audio",
            "rerank": self.engine == "rerank",
            "image_generation": self.engine == "image",
        }
        return row


SpawnFn = Callable[[str, str, int, list[str], dict[str, str] | None], subprocess.Popen[bytes] | None]

# mlx-vlm.server waits this many seconds for the next token. Default 600, which
# kills a long prefill before first token. 0 disables it (mlx-vlm treats ≤0 as
# None). Leave the user's value if they already exported one.
VLM_QUEUE_TIMEOUT_ENV = "MLX_VLM_TOKEN_QUEUE_TIMEOUT"


def child_env(engine_id: str, extra_env: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PYTHONIOENCODING", "utf-8")
    if engine_id in {"vlm", "embed", "tts", "stt", "rerank", "image"}:
        env.setdefault(VLM_QUEUE_TIMEOUT_ENV, "0")
    if extra_env:
        env.update({str(k): str(v) for k, v in extra_env.items()})
    return env


def default_spawn(
    engine_id: str,
    model: str,
    port: int,
    extra: list[str],
    env: dict[str, str] | None = None,
) -> subprocess.Popen[bytes]:
    cmd = spawn_argv(engine_id, model, port, extra)
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=child_env(engine_id, env))


def warmup_engine(item: LoadedModel, timeout: float = 120.0) -> None:
    """One 1-token (or tiny embed) request after Serve so Metal graphs compile.

    The child then sits idle until a real client request. No heartbeat.
    mlx-vlm >= 0.8 serves /health while its startup preload runs; wait_healthy
    gates on that, and any residual 503 model_loading is retried below.
    """
    if item.engine == "embed":
        payload: dict[str, object] = {"model": item.model, "input": "ok"}
        path = "/v1/embeddings"
    elif item.engine == "tts":
        # wav needs no ffmpeg; the warmup only compiles Metal graphs.
        payload = {"model": item.model, "input": "ok", "response_format": "wav"}
        path = "/v1/audio/speech"
    elif item.engine == "rerank":
        payload = {"model": item.model, "query": "ok", "documents": ["ok"]}
        path = "/v1/rerank"
    elif item.engine in {"stt", "image", "audio"}:
        # stt/image have no chat warmup; the audio server self-warms a silent
        # clip at startup (before /health binds) so wait_healthy covers it.
        return
    else:
        payload = {
            "model": item.model,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
            "temperature": 0,
            "stream": False,
        }
        path = "/v1/chat/completions"
    # mlx-vlm >= 0.8 answers inference with a 503 model_loading (Retry-After)
    # while its startup preload finishes; that is a retry signal, not a failure.
    deadline = time.time() + timeout
    while True:
        req = urllib.request.Request(
            f"http://127.0.0.1:{item.port}{path}",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                resp.read()
            return
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", "replace")[:400]
            except (OSError, AttributeError, ValueError, TypeError):
                body = str(exc.reason) if getattr(exc, "reason", None) else str(exc)
            if "model_loading" in body and time.time() < deadline:
                time.sleep(retry_after_seconds(exc))
                continue
            raise RuntimeError(f"warmup HTTP {exc.code}: {body}".rstrip()) from exc
        except (urllib.error.URLError, TimeoutError, OSError):
            return


class Inflight:
    """One in-flight chat/embed so Stop / a dropped OpenAI client can abort it."""

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.abort = threading.Event()
        self._close: Callable[[], None] | None = None
        self._lock = threading.Lock()

    def set_close(self, close: Callable[[], None]) -> None:
        with self._lock:
            self._close = close
            if self.abort.is_set():
                close()

    def trigger(self) -> None:
        self.abort.set()
        with self._lock:
            close = self._close
        if close is None:
            return
        try:
            close()
        except OSError:
            pass


class ModelPool:
    """Owns child server processes: load/unload, name resolution, abort, logs."""

    def __init__(
        self,
        spawn: SpawnFn | None = None,
        wait: Callable[..., None] | None = None,
        progress: ProgressTracker | None = None,
        logs: LogBuffer | None = None,
    ) -> None:
        self._models: dict[str, LoadedModel] = {}
        self._spawn = spawn or default_spawn
        self._wait = wait or wait_healthy
        self.progress = progress or ProgressTracker()
        self.logs = logs or LogBuffer()
        self._inflight: dict[str, Inflight] = {}
        self._inflight_lock = threading.Lock()

    def list(self) -> list[LoadedModel]:
        return sorted(self._models.values(), key=lambda m: m.started_at)

    def resolve(self, name: str | None) -> LoadedModel | None:
        """Match a user-supplied name against loaded models; None when absent."""
        loaded = self.list()
        if not loaded:
            return None
        if not name:
            return loaded[0]
        needle = name.strip()
        for item in loaded:
            if any(names_match(candidate, needle) for candidate in names_for(item)):
                return item
        return None

    def load(
        self,
        engine: str,
        model: str,
        extra: list[str] | None = None,
        env: dict[str, str] | None = None,
    ) -> LoadedModel:
        """Spawn one engine child, wait until healthy, register it (dup unloaded)."""
        extra = list(extra or [])
        spawn_env = {str(k): str(v) for k, v in (env or {}).items() if isinstance(v, (str, int, float, bool))}
        if engine == "lm":
            extra = template_for_spawn(model, extra)
        existing = self.resolve(model)
        if existing:
            self.unload(existing.id)
        port = free_port()
        proc = self._spawn(engine, model, port, extra, spawn_env)
        public_id = unique_public_id(model, [m.public_id for m in self.list()])
        item = LoadedModel(
            id=public_id,
            engine=engine,
            model=model,
            port=port,
            started_at=time.time(),
            proc=proc,
            args=extra,
            env=spawn_env,
            public_id=public_id,
        )
        self.progress.ensure(item.public_id, engine)
        self.progress.begin_load(item.public_id, engine)
        self._pump_logs(item)
        try:
            self._call_wait(port, proc)
        except Exception as exc:
            code = proc.returncode if proc is not None else None
            self._kill(item)
            self.progress.drop(item.public_id)
            label = item.public_id
            hint = missing_module_hint(self.logs.snapshot(model=label, limit=200)["lines"])
            if code is not None:
                message = f"{label} exited with code {code}"
            else:
                message = f"{label} failed to start: {exc}"
            if hint:
                # A missing module is the actual cause; it replaces the generic
                # architecture hint annotate_load_error would add.
                raise RuntimeError(f"{message}\n{hint}") from exc
            raise RuntimeError(annotate_load_error(message)) from exc
        self.progress.end_load(item.public_id)
        if proc is not None:
            try:
                warmup_engine(item)
            except Exception as exc:
                self._kill(item)
                self.progress.drop(item.public_id)
                hint = missing_module_hint(self.logs.snapshot(model=item.public_id, limit=200)["lines"])
                message = f"{item.public_id} failed warmup: {exc}"
                if hint:
                    raise RuntimeError(f"{message}\n{hint}") from exc
                raise RuntimeError(annotate_load_error(message)) from exc
        self._models[item.id] = item
        return item

    def _pump_logs(self, item: LoadedModel) -> None:
        proc = item.proc
        stdout = getattr(proc, "stdout", None) if proc is not None else None
        if proc is None or stdout is None:
            return
        public_id = item.public_id
        engine = item.engine
        progress = self.progress
        logs = self.logs

        def run() -> None:
            try:
                while True:
                    line = stdout.readline()
                    if not line:
                        break
                    text = line.decode("utf-8", "replace") if isinstance(line, (bytes, bytearray)) else str(line)
                    try:
                        sys.stderr.write(text)
                        if not text.endswith("\n"):
                            sys.stderr.write("\n")
                        sys.stderr.flush()
                    except Exception:  # pylint: disable=broad-exception-caught  # console echo must never break the pump
                        pass
                    logs.append(public_id, engine, text)
                    progress.ingest_log(public_id, engine, text)
            except Exception:  # pylint: disable=broad-exception-caught  # log pump must never kill the request thread
                pass

        threading.Thread(target=run, name=f"mlx-edge-log-{public_id}", daemon=True).start()

    def _call_wait(self, port: int, proc: subprocess.Popen[bytes] | None) -> None:
        try:
            self._wait(port, proc)
        except TypeError:
            self._wait(port)

    def track_request(self, name: str) -> Inflight:
        item = self.resolve(name)
        key = item.public_id if item else name
        job = Inflight(key)
        with self._inflight_lock:
            prev = self._inflight.get(key)
            self._inflight[key] = job
        if prev is not None:
            prev.trigger()
        return job

    def untrack_request(self, job: Inflight) -> None:
        with self._inflight_lock:
            if self._inflight.get(job.model_id) is job:
                self._inflight.pop(job.model_id, None)

    def stop_generation(self, name: str | None = None) -> list[str]:
        """Abort in-flight chat/embed. Returns public ids that were signalled."""
        with self._inflight_lock:
            if name:
                item = self.resolve(name)
                key = item.public_id if item else name
                jobs = [self._inflight[key]] if key in self._inflight else []
            else:
                jobs = list(self._inflight.values())
        stopped: list[str] = []
        seen: set[str] = set()
        for job in jobs:
            if job.abort.is_set():
                continue
            job.trigger()
            self.progress.cancel(job.model_id)
            if job.model_id not in seen:
                seen.add(job.model_id)
                stopped.append(job.model_id)
        return stopped

    def unload(self, name: str) -> LoadedModel | None:
        item = self.resolve(name)
        if not item:
            return None
        self._models.pop(item.id, None)
        self.progress.drop(item.public_id)
        self.stop_generation(item.public_id)
        self._kill(item)
        return item

    def unload_all(self) -> None:
        for key in list(self._models):
            self.unload(key)

    def _kill(self, item: LoadedModel) -> None:
        proc = item.proc
        if proc is None or proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def retry_after_seconds(exc: urllib.error.HTTPError) -> float:
    """Sleep hint from a 503's Retry-After header, clamped to [0.2, 5]s."""
    raw = (getattr(exc, "headers", None) or {}).get("Retry-After")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        value = 1.0
    return min(5.0, max(0.2, value))


def _preload_state(body: bytes) -> tuple[bool, dict[str, str]] | None:
    """(preloading, failures) from a mlx-vlm >= 0.8 /health payload.

    None when the payload carries no preload fields (mlx-lm and older vlm
    servers), so callers keep plain liveness semantics.
    """
    try:
        data = json.loads(body.decode("utf-8", "replace"))
    except ValueError:
        return None
    if not isinstance(data, dict) or "preload_in_progress" not in data:
        return None
    failures = data.get("preload_failures")
    if not isinstance(failures, dict):
        failures = {}
    return bool(data["preload_in_progress"]), failures


def _preload_failure_text(failures: dict[str, str]) -> str:
    parts = []
    for name, reason in list(failures.items())[:4]:
        text = str(reason).strip().replace("\n", " ")
        parts.append(f"{name}: {text[:200]}")
    return "; ".join(parts)


def wait_healthy(
    port: int,
    proc: subprocess.Popen[bytes] | None = None,
    timeout: float = 600.0,
) -> None:
    """Block until /health or /v1/models answers; raise when the child dies."""
    urls = (
        f"http://127.0.0.1:{port}/health",
        f"http://127.0.0.1:{port}/v1/models",
    )
    deadline = time.time() + timeout
    last: Exception | None = None
    while time.time() < deadline:
        if proc is not None:
            code = proc.poll()
            if code is not None:
                raise RuntimeError(f"engine exited with code {code}")
        for url in urls:
            try:
                with urllib.request.urlopen(url, timeout=1.5) as resp:
                    if not 200 <= resp.status < 300:
                        continue
                    state = _preload_state(resp.read(1 << 20))
                    if state is None:
                        return
                    preloading, failures = state
                    if failures:
                        raise RuntimeError(
                            f"engine preload failed: {_preload_failure_text(failures)}"
                        )
                    if preloading:
                        # mlx-vlm >= 0.8 binds the port and serves /health while
                        # the startup preload downloads/loads weights. Ready is
                        # when the preload finishes, not when the bind happens.
                        last = RuntimeError("engine is still preloading the model")
                        break
                    return
            except urllib.error.HTTPError as exc:
                last = exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last = exc
        time.sleep(0.2)
    raise TimeoutError(f"engine on :{port} did not become healthy") from last


_MISSING_MODULE = re.compile(r"ModuleNotFoundError: No module named '([^']+)'")


def missing_module_hint(log_lines: list[dict[str, object]]) -> str:
    """Install hint for the first missing module in child logs ('' when none).

    `mlx-edge build` / `update` install engines with --no-deps, so an engine
    that grows a new server dependency dies at import with this error.
    """
    for row in log_lines:
        match = _MISSING_MODULE.search(str(row.get("text") or ""))
        if match:
            module = match.group(1)
            return (
                f"engine child is missing module {module!r} — install it into the "
                f"env (uv pip install {module}) or re-run uv pip install -r requirements.txt"
            )
    return ""
