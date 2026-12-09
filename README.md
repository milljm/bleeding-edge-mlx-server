# Edge

<p align="center">
  <img src="docs/hero.jpg" alt="Edge studio with GLM-5.3 Flash, Gemma, MiniMax, and embedding models hot-loaded on one OpenAI /v1" width="920">
</p>

Edge is a local OpenAI-compatible gateway for Apple Silicon. Chat, vision,
embedding, TTS/STT, rerank, and image models hot-load side by side on one
host/port, and any OpenAI-compatible client can use them. `edge-gui` is the
studio that drives it.

## Why not LM Studio or Ollama?

Those tools ship whatever engine versions they bundle. Edge installs the
Python engines (`mlx-lm`, `mlx-vlm`) from git HEAD and lets you overlay an
unmerged pull request with one command — so you can grab versions of `mlx-lm`
and `mlx-vlm` before they even land in main, and run a brand-new architecture
days earlier.

## Install

Apple Silicon. [Miniforge](https://github.com/conda-forge/miniforge) is the
usual conda.

```bash
conda create -n edge python=3.13 uv pip git
conda activate edge
git clone https://github.com/milljm/bleeding-edge-mlx-server.git
cd bleeding-edge-mlx-server
uv pip install -r requirements.txt
edge-gui
```

`edge-gui` starts the gateway and the studio on the same host/port and opens a
browser. Headless (no GUI): `mlx-edge serve --host 127.0.0.1 --port 8080`.

## Syntax

```
edge-gui [--host 127.0.0.1] [--port 8080] [--lm MODEL]... [--vlm MODEL]... [--embed MODEL]... [--no-browser]
mlx-edge serve [--host 127.0.0.1] [--port 8080] [--gui] [--lm MODEL]... [--vlm MODEL]... [--embed MODEL]...
mlx-edge load --engine lm|vlm|embed|tts|stt|rerank|image --model MODEL
mlx-edge unload --model MODEL
mlx-edge models
mlx-edge status [--json] [--offline]
mlx-edge update [lm|vlm|all] [--ref SHA] [--branch main] [--pinned] [--force] [--with-deps]
mlx-edge build [SPEC] [--engine lm|vlm|audio|mlx] [--force] [--with-deps]
mlx-edge pin
mlx-edge rollback [lm|vlm|all]
mlx-edge doctor
mlx-edge which
mlx-edge engines
```

### Run a not-yet-merged PR

New architectures often land in a GitHub PR days before they merge. Overlay
someone's `mlx-vlm` PR without waiting:

```bash
mlx-edge build mlx-vlm#42
```

`mlx-edge build --help` prints the mlx-lm and mlx-vlm pull URLs.

## Docs

- [HTTP API](docs/api.md) — `/v1` endpoints, progress, chat templates, thinking tags
- [Contributing](CONTRIBUTING.md) — GUI rebuild (`npm run build:gui`), tests, conda-forge recipe

MIT. `mlx`, `mlx-lm`, and `mlx-vlm` keep their own licenses.