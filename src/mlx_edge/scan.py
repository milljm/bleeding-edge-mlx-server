"""Walk a model directory and describe MLX checkpoints the GUI can serve."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from mlx_edge.jsonio import read_json_object
from mlx_edge.quants import MLX_QUANT_BITS, quant_bit_count as _quant_bit_count

MAX_DEPTH = 8
MAX_MODELS = 500
SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".cache",
    ".locks",
    "__pycache__",
    "node_modules",
    "blobs",
    "refs",
    "tmp",
    ".mplx",
}
WEIGHT_SUFFIXES = {".safetensors", ".npz", ".gguf", ".mlx", ".bin", ".pt", ".pth", ".ckpt", ".onnx"}
INDEX_NAMES = {
    "model.safetensors.index.json",
    "model.npz.index.json",
    "weights.safetensors.index.json",
}
CONFIG_NAMES = ("config.json", "model_index.json")
# Hugging Face hub internals — never a model even if a stray weight landed there.
HUB_INTERNALS = {"blobs", "refs", "snapshots"}
# Text-only on mlx-lm even when the type name looks VL. MiniMax-M3
# (`minimax_m3_vl`) ships a vision tower mlx-lm ignores; the working loader is
# patched mlx-lm (`mlx-edge build`), not mlx-vlm.
LM_MODEL_TYPES = ("minimax_m3_vl",)
# Dual/vision encoders. mlx-vlm treats `clip` as a speculative drafter
# (`mlx_vlm.speculative.drafters.clip`) and embeddings only load
# qwen3/gemma/xlm-roberta. Listing them as vlm/embed just fails on Serve.
ENCODER_ONLY_TYPES = (
    "clip",
    "chinese_clip",
    "siglip",
    "siglip2",
    "open_clip",
    "blip",
    "blip_2",
    "vit",
    "dinov2",
    "dino",
)
VLM_MARKERS = (
    "vision",
    "vlm",
    "_vl",
    "vl_",
    "llava",
    "idefics",
    "pixtral",
    "internvl",
    "florence",
    "molmo",
    "ocr",
    "omni",
    "paligemma",
    "qwen2_vl",
    "qwen2_5_vl",
    "qwen3_vl",
    "phi3v",
    "phi_3_vision",
    "deepseek_ocr",
)
EMBED_NAME_MARKERS = (
    "embedding",
    "embedder",
    "embed_",
    "_embed",
    "bge_",
    "_bge",
    "e5_",
    "_e5",
    "gte_",
    "_gte",
    "minilm",
    "nomic",
    "jina_embed",
    "arctic_embed",
)
EMBED_ARCH_MARKERS = (
    "bertmodel",
    "xlmrobertamodel",
    "nomicbert",
)
RERANK_NAME_MARKERS = (
    "rerank",
    "cross_encoder",
    "crossencoder",
)
IMAGE_NAME_MARKERS = (
    "flux",
    "z_image",
    "zimage",
    "stable_diffusion",
    "sdxl",
    "sd3",
    "mage_flow",
    "mageflow",
    "ernie_image",
    "hidream",
    "kolors",
    "auraflow",
    "text2image",
    "t2i",
    "image_gen",
)
TTS_NAME_MARKERS = (
    "tts",
    "kokoro",
    "orpheus",
    "chatterbox",
    "pocket_tts",
    "f5_tts",
    "xtts",
    "styletts",
    "vibevoice",
    "sesame",
    "spark_tts",
    "dia_",
    "_dia",
)
STT_NAME_MARKERS = (
    "whisper",
    "parakeet",
    "canary",
    "moonshine",
    "sensevoice",
    "faster_whisper",
    "speech_to_text",
    "_stt",
    "stt_",
    "asr",
)
STT_TYPES = ("whisper", "parakeet", "canary", "moonshine")
# Audio-language models (audio + text, no vision tower) that mlx-audio serves
# over chat completions through the edge-owned audio server. Omni models with
# a vision tower stay vlm; dedicated speech checkpoints stay tts/stt.
AUDIO_LM_MODEL_TYPES = ("qwen2_audio",)


def scan_dirs(dirs: list[str]) -> dict[str, Any]:
    """Scan directories into {models, errors}; dedupes, capped at MAX_MODELS."""
    models: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    seen: set[str] = set()
    for raw in dirs:
        typed = str(raw or "").strip()
        if not typed:
            continue
        root = _expand(typed)
        if not root.exists():
            errors.append({"dir": typed, "message": "not found"})
            continue
        if not root.is_dir():
            errors.append({"dir": typed, "message": "not a directory"})
            continue
        try:
            found = list_models(typed)
        except OSError as exc:
            errors.append({"dir": typed, "message": str(exc)})
            continue
        for item in found:
            key = item["path"]
            if key in seen:
                continue
            seen.add(key)
            models.append(item)
            if len(models) >= MAX_MODELS:
                return {"models": models, "errors": errors}
    return {"models": models, "errors": errors}


def list_models(typed_dir: str) -> list[dict[str, Any]]:
    """All model checkpoints under one directory (best-effort, sorted)."""
    root = _expand(typed_dir)
    if not root.is_dir():
        return []
    found: list[dict[str, Any]] = []
    rec = _describe(root, root, typed_dir)
    if rec:
        return [rec]
    _walk(root, root, typed_dir, 0, found)
    found.sort(key=lambda m: m["repo"].lower())
    return found


def _walk(
    root: Path,
    current: Path,
    typed_dir: str,
    depth: int,
    found: list[dict[str, Any]],
    hub_dir: Path | None = None,
) -> None:
    if len(found) >= MAX_MODELS or depth > MAX_DEPTH:
        return
    hub = _hub_snapshot(current)
    if hub is not None:
        rec = _describe(hub, root, typed_dir, hub_dir=current)
        if rec and _weights_at(hub):
            found.append(rec)
            return
        # Quant-subfolder pulls (`hf download <repo> --include "6-bit/*"`)
        # put config + weights below the snapshot SHA, not at its root —
        # keep walking inside the snapshot so those land in `found`.
        before = len(found)
        _walk(root, hub, typed_dir, depth + 1, found, current)
        if len(found) == before and rec is not None:
            found.append(rec)
        return
    try:
        children = sorted(current.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        return
    for child in children:
        if len(found) >= MAX_MODELS:
            return
        if not child.is_dir():
            continue
        if child.name in SKIP_DIRS or child.name.startswith("."):
            continue
        if child.name.startswith(("datasets--", "spaces--")):
            continue
        rec = _describe(child, root, typed_dir, hub_dir=hub_dir)
        if rec:
            found.append(rec)
            continue
        _walk(root, child, typed_dir, depth + 1, found, hub_dir)


def _hub_snapshot(path: Path) -> Path | None:
    snaps = path / "snapshots"
    if not snaps.is_dir():
        return None
    if not (path.name.startswith("models--") or (path / "refs").is_dir() or (path / "blobs").is_dir()):
        return None
    ordered: list[Path] = []
    ref = path / "refs" / "main"
    if ref.is_file():
        try:
            sha = ref.read_text(encoding="utf-8").strip()
        except OSError:
            sha = ""
        if sha:
            cand = snaps / sha
            if cand.is_dir():
                ordered.append(cand)
    try:
        others = [p for p in snaps.iterdir() if p.is_dir()]
    except OSError:
        others = []
    others.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for cand in others:
        if cand not in ordered:
            ordered.append(cand)
    for cand in ordered:
        if _is_model_dir(cand):
            return cand
    return ordered[0] if ordered else None


def _describe(
    path: Path,
    root: Path,
    typed_dir: str,
    hub_dir: Path | None = None,
) -> dict[str, Any] | None:
    if not _is_model_dir(path):
        return None
    if hub_dir is not None and _hub_still_downloading(hub_dir):
        return None
    cfg = _read_model_config(path)
    repo = _infer_repo(path, root, hub_dir)
    engine = _infer_engine(cfg, repo, path.name if hub_dir is None else repo)
    quant = _infer_quant(cfg, path, repo)
    if _unsupported_quant(cfg, path, repo):
        return None
    size = _weight_size(path)
    # A model dir below the snapshot root (snapshots/<sha>/6-bit/...) is one
    # quant of a multi-quant repo — qualify id/name so sibling quants that
    # share the repo stay distinct entries in the studio.
    qualifier = _hub_subfolder(path, hub_dir)
    slug_repo = f"{repo}/{qualifier}" if qualifier else repo
    name = _pretty_name(path.name if hub_dir is None else repo.rsplit("/", 1)[-1])
    if qualifier:
        name = f"{name} {qualifier.replace('/', ' ')}"
    return {
        "id": slug_model_id(engine, slug_repo),
        "name": name,
        "repo": repo,
        "path": str(path),
        "engine": engine,
        "size": _human_size(size),
        "quant": quant,
        "context": _infer_context(cfg),
        "watchDir": typed_dir,
        "source": "scan",
        "hasChatTemplate": _has_chat_template(path),
        "features": _infer_features(cfg, path, engine, repo),
    }


def _has_chat_template(path: Path) -> bool:
    if (path / "chat_template.jinja").is_file():
        return True
    cfg = _read_config(path / "tokenizer_config.json")
    tmpl = cfg.get("chat_template")
    if isinstance(tmpl, str) and tmpl.strip():
        return True
    if isinstance(tmpl, list) and tmpl:
        return True
    return False


TOOL_NAME_MARKERS = (
    "qwen", "llama", "mistral", "minimax", "gpt_oss", "gpt-oss", "glm",
    "gemma", "deepseek", "kimi", "internlm", "phi4", "phi_4", "command_r",
    "hermes", "functionary", "toolace",
)
TOOL_TEXT_MARKERS = (
    "tool_call", "tools", "function_call", "minimax:tool", "<|channel|>",
    "harmony",
)
REASON_NAME_MARKERS = (
    "qwen3", "qwq", "gpt_oss", "gpt-oss", "configi", "minimax",
    "deepseek_r1", "deepseek-r1", "r1_distill", "r1-distill",
    "glm5", "glm_5", "glm4_5", "glm-4.5",
)
REASON_TEXT_MARKERS = (
    "<think>", "</think>", "enable_thinking", "reasoning_content",
    "<|channel|>",
)


def _chat_template_text(path: Path) -> str:
    jinja = path / "chat_template.jinja"
    if jinja.is_file():
        try:
            return jinja.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            pass
    cfg = _read_config(path / "tokenizer_config.json")
    tmpl = cfg.get("chat_template")
    if isinstance(tmpl, str):
        return tmpl
    if isinstance(tmpl, list):
        return " ".join(str(part) for part in tmpl)
    return ""


def _infer_features(
    cfg: dict[str, Any], path: Path, engine: str, repo: str,
) -> dict[str, bool]:
    """Cheap guesses for sidebar chips: tool / vision / reason."""
    if engine not in {"lm", "vlm"}:
        return {"tool": False, "vision": False, "reason": False}
    vision = engine == "vlm" or bool(
        cfg.get("vision_config") or cfg.get("image_config")
    )
    blob = " ".join(
        [repo, path.name, str(cfg.get("model_type") or ""), engine]
    ).lower().replace("-", "_")
    tmpl = _chat_template_text(path).lower()
    hay = f"{blob} {tmpl}"
    tool = any(marker in blob for marker in TOOL_NAME_MARKERS) or any(
        marker in hay for marker in TOOL_TEXT_MARKERS
    )
    reason = any(marker in blob for marker in REASON_NAME_MARKERS) or any(
        marker in hay for marker in REASON_TEXT_MARKERS
    )
    if cfg.get("enable_thinking") or cfg.get("thinking") or cfg.get("reasoning_config"):
        reason = True
    return {"tool": bool(tool), "vision": bool(vision), "reason": bool(reason)}


def _is_model_dir(path: Path) -> bool:
    if path.name in HUB_INTERNALS:
        return False
    if not any((path / name).is_file() for name in CONFIG_NAMES):
        return False
    # hexgrad/Kokoro-82M ships config.json (istftnet/plbert/vocab) with no
    # model_type. mlx-audio then uses the path basename — a snapshot SHA —
    # and raises "Could not determine model type".
    cfg = _read_model_config(path)
    if not _config_is_typed(cfg) or _is_encoder_only(cfg):
        return False
    return _has_weights(path)


def _config_is_typed(cfg: dict[str, Any]) -> bool:
    if cfg.get("model_type") or cfg.get("architecture") or cfg.get("_class_name"):
        return True
    arch = cfg.get("architectures")
    if isinstance(arch, list) and arch:
        return True
    if isinstance(arch, str) and arch.strip():
        return True
    if cfg.get("quantization") or cfg.get("quantization_config"):
        return True
    return False


def _is_encoder_only(cfg: dict[str, Any]) -> bool:
    model_type = str(cfg.get("model_type") or "").lower().replace("-", "_")
    return model_type in ENCODER_ONLY_TYPES


def _weights_at(path: Path) -> bool:
    """True when weight files sit directly in `path` (no recursion)."""
    try:
        for child in path.iterdir():
            if child.is_file() and (child.name in INDEX_NAMES or child.suffix.lower() in WEIGHT_SUFFIXES):
                return True
    except OSError:
        return False
    return False


def _has_weights(path: Path, depth: int = 0) -> bool:
    try:
        for child in path.iterdir():
            if child.name in HUB_INTERNALS or child.name.startswith("."):
                continue
            if child.name in INDEX_NAMES or child.suffix.lower() in WEIGHT_SUFFIXES:
                return True
            if depth < 2 and child.is_dir():
                if _has_weights(child, depth + 1):
                    return True
    except OSError:
        return False
    return False


def _hub_still_downloading(hub_dir: Path) -> bool:
    from mlx_edge.hub import hub_dir_incomplete, is_active_hub

    if is_active_hub(hub_dir) or hub_dir_incomplete(hub_dir):
        return True
    return False


def _read_model_config(path: Path) -> dict[str, Any]:
    for name in CONFIG_NAMES:
        cfg = _read_config(path / name)
        if cfg:
            return cfg
    return {}


def _read_config(path: Path) -> dict[str, Any]:
    return read_json_object(path)


def _infer_repo(path: Path, root: Path, hub_dir: Path | None) -> str:
    if hub_dir is not None:
        from_hub = _repo_from_hub_name(hub_dir.name)
        if from_hub:
            return from_hub
    try:
        rel = path.relative_to(root)
    except ValueError:
        rel = Path(path.name)
    parts = [p for p in rel.parts if p not in {"snapshots"} and not _looks_like_sha(p)]
    if len(parts) >= 2:
        return f"{parts[0]}/{parts[1]}"
    if parts:
        return parts[0]
    return path.name


def _hub_subfolder(path: Path, hub_dir: Path | None) -> str:
    """Path of `path` below its hub snapshot root ('' when at the root)."""
    if hub_dir is None:
        return ""
    try:
        parts = path.relative_to(hub_dir).parts
    except ValueError:
        return ""
    # snapshots/<sha>/... — anything past the SHA is a quant subfolder.
    return "/".join(parts[2:]) if len(parts) > 2 else ""


def _repo_from_hub_name(name: str) -> str | None:
    if not name.startswith("models--"):
        return None
    body = name[len("models--") :]
    if "--" not in body:
        return body or None
    org, rest = body.split("--", 1)
    return f"{org}/{rest}" if org and rest else None


def _looks_like_sha(name: str) -> bool:
    return bool(re.fullmatch(r"[0-9a-f]{7,64}", name))


def _infer_engine(cfg: dict[str, Any], repo: str, folder: str) -> str:  # pylint: disable=too-many-return-statements
    """Classify a checkpoint into an engine kind via a priority marker chain."""
    architectures = cfg.get("architectures") or []
    if not isinstance(architectures, list):
        architectures = [architectures]
    blob = " ".join(
        [
            str(cfg.get("model_type") or ""),
            " ".join(str(a) for a in architectures),
            repo,
            folder,
        ]
    ).lower().replace("-", "_")
    # Rerank before embed: bge-reranker matches both.
    if any(marker in blob for marker in RERANK_NAME_MARKERS):
        return "rerank"
    if any(marker in blob for marker in IMAGE_NAME_MARKERS):
        return "image"
    if any(marker in blob for marker in EMBED_NAME_MARKERS):
        return "embed"
    model_type = str(cfg.get("model_type") or "").lower().replace("-", "_")
    if model_type in LM_MODEL_TYPES:
        return "lm"
    # Audio-LMs before the stt/tts sweep: qwen2_audio is neither a dedicated
    # speech checkpoint nor a mlx-vlm architecture — mlx-audio serves it.
    if not any(cfg.get(key) for key in ("vision_config", "image_config")):
        if model_type in AUDIO_LM_MODEL_TYPES:
            return "audio"
    # Omni VLMs (vision + audio_config) stay vlm. Dedicated speech checkpoints
    # have no vision tower — kokoro / whisper / parakeet.
    if not any(cfg.get(key) for key in ("vision_config", "image_config")):
        if model_type in STT_TYPES or any(marker in blob for marker in STT_NAME_MARKERS):
            return "stt"
        if any(marker in blob for marker in TTS_NAME_MARKERS):
            return "tts"
    if any(cfg.get(key) for key in ("vision_config", "image_config", "audio_config")):
        return "vlm"
    if any(marker in blob for marker in EMBED_ARCH_MARKERS):
        return "embed"
    if any(marker in blob for marker in VLM_MARKERS):
        return "vlm"
    return "lm"


CONTEXT_KEYS = (
    "max_position_embeddings",
    "max_sequence_length",
    "max_seq_len",
    "n_positions",
    "seq_length",
    "model_max_length",
    "max_length",
)


def _infer_context(cfg: dict[str, Any], depth: int = 0) -> int | None:
    if depth > 3 or not isinstance(cfg, dict):
        return None
    for key in CONTEXT_KEYS:
        value = cfg.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) and int(value) > 0:
            return int(value)
    for nested_key in ("text_config", "llm_config", "language_config", "decoder"):
        nested = cfg.get(nested_key)
        if isinstance(nested, dict):
            found = _infer_context(nested, depth + 1)
            if found:
                return found
    return None


def context_window(model: str | Path) -> int | None:
    """Read the checkpoint's context window from config.json, if present."""
    path = Path(str(model))
    cfg = path / "config.json"
    if not cfg.is_file():
        return None
    return _infer_context(_read_config(cfg))


def _infer_quant(cfg: dict[str, Any], path: Path, repo: str) -> str:
    bits = _quant_bit_count(cfg, path, repo)
    if bits is not None:
        return f"{bits}-bit"
    blob = f"{path.name} {repo}"
    for token, label in (
        ("mxfp4", "MXFP4"),
        ("bf16", "BF16"),
        ("fp16", "FP16"),
        ("fp32", "FP32"),
        ("8bit", "8-bit"),
        ("6bit", "6-bit"),
        ("5bit", "5-bit"),
        ("4bit", "4-bit"),
        ("3bit", "3-bit"),
        ("2bit", "2-bit"),
    ):
        if token in blob.lower():
            return label
    return "—"


# mlx.nn.quantize: 2, 3, 4, 5, 6, 8. 1-bit (Bonsai-4B-mlx-1bit) crashes Serve.
def _unsupported_quant(cfg: dict[str, Any], path: Path, repo: str) -> bool:
    bits = _quant_bit_count(cfg, path, repo)
    return bits is not None and bits not in MLX_QUANT_BITS


def _pretty_name(raw: str) -> str:
    name = re.sub(r"(?i)[-_]?(?:\d-?bit|mxfp4|bf16|fp16|fp32)$", "", raw)
    name = name.replace("_", " ").replace("-", " ").strip()
    return name or raw


def _weight_size(path: Path, depth: int = 0) -> int:
    total = 0
    try:
        for child in path.iterdir():
            if child.name in HUB_INTERNALS or child.name.startswith("."):
                continue
            suffix = child.suffix.lower()
            if suffix in WEIGHT_SUFFIXES or child.name in INDEX_NAMES:
                try:
                    total += child.stat().st_size
                except OSError:
                    continue
                continue
            if depth < 2 and child.is_dir():
                total += _weight_size(child, depth + 1)
    except OSError:
        return 0
    return total


def _human_size(n: int) -> str:
    if n <= 0:
        return "—"
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(n)
    idx = 0
    while value >= 1024 and idx < len(units) - 1:
        value /= 1024
        idx += 1
    if idx == 0:
        return f"{int(value)} B"
    if value >= 10:
        return f"{value:.0f} {units[idx]}"
    return f"{value:.1f} {units[idx]}"


def slug_model_id(engine: str, repo: str) -> str:
    slug = f"{engine}-{repo.lower()}"
    slug = re.sub(r"[^a-z0-9]+", "-", slug)
    return slug.strip("-")


def _expand(raw: str) -> Path:
    return Path(os.path.expanduser(raw)).expanduser()
