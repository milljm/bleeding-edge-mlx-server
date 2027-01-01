"""Tests for mlx_edge.scan."""

# Test-suite conventions: terse unittest style (no docstrings), pokes private
# members under test, and re-imports lazily inside methods.
# pylint: disable=missing-class-docstring,missing-function-docstring,protected-access,redefined-outer-name,reimported,too-few-public-methods,too-many-public-methods,too-many-lines,unused-argument,duplicate-code

import json
import tempfile
import unittest
from pathlib import Path

from mlx_edge.scan import context_window, list_models, scan_dirs, slug_model_id


def _write_model(path: Path, *, vision: bool = False, bits: int | None = 4, nbytes: int = 2048) -> None:
    path.mkdir(parents=True, exist_ok=True)
    cfg: dict = {
        "model_type": "qwen2_vl" if vision else "qwen3",
        "architectures": ["Qwen2VLForConditionalGeneration"] if vision else ["Qwen3ForCausalLM"],
    }
    if vision:
        cfg["vision_config"] = {"hidden_size": 16}
    if bits:
        cfg["quantization"] = {"bits": bits}
    (path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"w" * nbytes)


class ScanTests(unittest.TestCase):
    def test_org_name_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_model(root / "mlx-community" / "Qwen3-8B-4bit", nbytes=4096)
            _write_model(
                root / "mlx-community" / "Qwen2.5-VL-7B-Instruct-4bit",
                vision=True,
                nbytes=8192,
            )
            (root / "mlx-community" / "not-a-model").mkdir()
            (root / "mlx-community" / "not-a-model" / "config.json").write_text("{}", encoding="utf-8")
            models = list_models(str(root))
            repos = {m["repo"]: m for m in models}
            self.assertEqual(set(repos), {
                "mlx-community/Qwen3-8B-4bit",
                "mlx-community/Qwen2.5-VL-7B-Instruct-4bit",
            })
            self.assertEqual(repos["mlx-community/Qwen3-8B-4bit"]["engine"], "lm")
            self.assertEqual(repos["mlx-community/Qwen2.5-VL-7B-Instruct-4bit"]["engine"], "vlm")
            self.assertEqual(repos["mlx-community/Qwen3-8B-4bit"]["quant"], "4-bit")
            self.assertEqual(repos["mlx-community/Qwen3-8B-4bit"]["source"], "scan")
            self.assertTrue(repos["mlx-community/Qwen3-8B-4bit"]["path"].endswith("Qwen3-8B-4bit"))
            self.assertEqual(repos["mlx-community/Qwen3-8B-4bit"]["id"], "lm-mlx-community-qwen3-8b-4bit")
            self.assertEqual(
                repos["mlx-community/Qwen3-8B-4bit"]["features"],
                {"tool": True, "vision": False, "reason": True},
            )
            self.assertEqual(
                repos["mlx-community/Qwen2.5-VL-7B-Instruct-4bit"]["features"],
                {"tool": True, "vision": True, "reason": False},
            )

    def test_skips_1bit_quant(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_model(root / "someone" / "Bonsai-4B-mlx-1bit", bits=1)
            _write_model(root / "someone" / "Qwen3-0.6B-4bit", bits=4)
            named = root / "someone" / "toy-1bit"
            named.mkdir(parents=True)
            (named / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
            (named / "model.safetensors").write_bytes(b"w" * 64)
            repos = {m["repo"] for m in list_models(str(root))}
            self.assertEqual(repos, {"someone/Qwen3-0.6B-4bit"})

    def test_embedding_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_model(root / "mlx-community" / "Qwen3-Embedding-0.6B-4bit")
            path = root / "BAAI" / "bge-small-en-v1.5-mlx"
            path.mkdir(parents=True)
            (path / "config.json").write_text(
                json.dumps({"model_type": "bert", "architectures": ["BertModel"]}),
                encoding="utf-8",
            )
            (path / "model.safetensors").write_bytes(b"w")
            _write_model(root / "mlx-community" / "Qwen3-8B-4bit")
            models = {m["repo"]: m for m in list_models(str(root))}
            self.assertEqual(models["mlx-community/Qwen3-Embedding-0.6B-4bit"]["engine"], "embed")
            self.assertEqual(
                models["mlx-community/Qwen3-Embedding-0.6B-4bit"]["features"],
                {"tool": False, "vision": False, "reason": False},
            )
            self.assertEqual(models["BAAI/bge-small-en-v1.5-mlx"]["engine"], "embed")
            self.assertEqual(models["mlx-community/Qwen3-8B-4bit"]["engine"], "lm")

    def test_tts_and_stt_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tts = root / "mlx-community" / "Kokoro-82M"
            tts.mkdir(parents=True)
            (tts / "config.json").write_text(
                json.dumps({"model_type": "kokoro", "architectures": ["KokoroModel"]}),
                encoding="utf-8",
            )
            (tts / "model.safetensors").write_bytes(b"w")
            stt = root / "mlx-community" / "whisper-tiny-mlx"
            stt.mkdir(parents=True)
            (stt / "config.json").write_text(
                json.dumps({"model_type": "whisper", "architectures": ["WhisperForConditionalGeneration"]}),
                encoding="utf-8",
            )
            (stt / "model.safetensors").write_bytes(b"w")
            audio_lm = root / "mlx-community" / "Qwen2-Audio-7B"
            audio_lm.mkdir(parents=True)
            (audio_lm / "config.json").write_text(
                json.dumps({
                    "model_type": "qwen2_audio",
                    "audio_config": {"hidden_size": 16},
                    "architectures": ["Qwen2AudioForConditionalGeneration"],
                }),
                encoding="utf-8",
            )
            (audio_lm / "model.safetensors").write_bytes(b"w")
            models = {m["repo"]: m for m in list_models(str(root))}
            self.assertEqual(models["mlx-community/Kokoro-82M"]["engine"], "tts")
            self.assertEqual(models["mlx-community/whisper-tiny-mlx"]["engine"], "stt")
            # qwen2_audio is an audio-LM: mlx-audio serves it over chat
            # completions; mlx-vlm has no such architecture.
            self.assertEqual(models["mlx-community/Qwen2-Audio-7B"]["engine"], "audio")

    def test_rerank_and_image_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rerank = root / "mlx-community" / "Qwen3-Reranker-0.6B-4bit"
            rerank.mkdir(parents=True)
            (rerank / "config.json").write_text(
                json.dumps({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}),
                encoding="utf-8",
            )
            (rerank / "model.safetensors").write_bytes(b"w")
            bge = root / "BAAI" / "bge-reranker-v2-m3-mlx"
            bge.mkdir(parents=True)
            (bge / "config.json").write_text(
                json.dumps({"model_type": "xlm-roberta", "architectures": ["XLMRobertaModel"]}),
                encoding="utf-8",
            )
            (bge / "model.safetensors").write_bytes(b"w")
            flux = root / "mlx-community" / "FLUX.1-schnell-4bit"
            flux.mkdir(parents=True)
            (flux / "config.json").write_text(
                json.dumps({"model_type": "flux", "architectures": ["FluxTransformer2DModel"]}),
                encoding="utf-8",
            )
            (flux / "model.safetensors").write_bytes(b"w")
            vlm = root / "mlx-community" / "Qwen2.5-VL-7B-Instruct-4bit"
            vlm.mkdir(parents=True)
            (vlm / "config.json").write_text(
                json.dumps({
                    "model_type": "qwen2_vl",
                    "vision_config": {"hidden_size": 16},
                    "architectures": ["Qwen2VLForConditionalGeneration"],
                }),
                encoding="utf-8",
            )
            (vlm / "model.safetensors").write_bytes(b"w")
            models = {m["repo"]: m for m in list_models(str(root))}
            self.assertEqual(models["mlx-community/Qwen3-Reranker-0.6B-4bit"]["engine"], "rerank")
            self.assertEqual(models["BAAI/bge-reranker-v2-m3-mlx"]["engine"], "rerank")
            self.assertEqual(models["mlx-community/FLUX.1-schnell-4bit"]["engine"], "image")
            self.assertEqual(models["mlx-community/Qwen2.5-VL-7B-Instruct-4bit"]["engine"], "vlm")

    def test_reads_context_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "org" / "Big-32k"
            path.mkdir(parents=True)
            (path / "config.json").write_text(
                json.dumps({"model_type": "qwen3", "max_position_embeddings": 32768}),
                encoding="utf-8",
            )
            (path / "model.safetensors").write_bytes(b"w")
            models = list_models(str(root))
            self.assertEqual(models[0]["context"], 32768)
            self.assertFalse(models[0]["hasChatTemplate"])
            self.assertEqual(context_window(path), 32768)
            self.assertIsNone(context_window(path / "missing"))

    def test_detects_chat_template(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "org" / "MiniMax-M2.7-ConfigI-MLX"
            _write_model(path)
            models = list_models(str(root))
            self.assertFalse(models[0]["hasChatTemplate"])
            (path / "tokenizer_config.json").write_text(
                json.dumps({"chat_template": "<|start|>{{ message }}<|end|>"}),
                encoding="utf-8",
            )
            models = list_models(str(root))
            self.assertTrue(models[0]["hasChatTemplate"])

    def test_hub_cache_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            hub = Path(tmp) / "models--mlx-community--Llama-3.2-3B-Instruct-4bit"
            snap = hub / "snapshots" / "abc123def"
            _write_model(snap, bits=4)
            (hub / "refs").mkdir()
            (hub / "refs" / "main").write_text("abc123def", encoding="utf-8")
            (hub / "blobs").mkdir()
            models = list_models(str(Path(tmp)))
            self.assertEqual(len(models), 1)
            rec = models[0]
            self.assertEqual(rec["repo"], "mlx-community/Llama-3.2-3B-Instruct-4bit")
            self.assertEqual(rec["path"], str(snap))
            self.assertEqual(rec["engine"], "lm")

    def test_hub_snapshot_symlinks_and_pth(self):
        """HF hub stores snapshot files as symlinks into blobs/. Kokoro is .pth."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hub = root / "models--mlx-community--Kokoro-82M-bf16"
            snap = hub / "snapshots" / "deadbeef"
            blob = hub / "blobs" / "aaa"
            snap.mkdir(parents=True)
            blob.parent.mkdir(parents=True)
            blob.write_bytes(b"w" * 64)
            (snap / "config.json").write_text(json.dumps({"model_type": "kokoro"}), encoding="utf-8")
            (snap / "kokoro-v1_0.pth").symlink_to(blob)
            (hub / "refs").mkdir()
            (hub / "refs" / "main").write_text("deadbeef", encoding="utf-8")
            models = {m["repo"]: m for m in list_models(str(root))}
            self.assertIn("mlx-community/Kokoro-82M-bf16", models)
            self.assertEqual(models["mlx-community/Kokoro-82M-bf16"]["engine"], "tts")
            self.assertEqual(models["mlx-community/Kokoro-82M-bf16"]["path"], str(snap))
            self.assertNotEqual(models["mlx-community/Kokoro-82M-bf16"]["size"], "—")

    def test_hub_snapshot_without_config_is_skipped(self):
        """Original Hub dumps (hexgrad/Kokoro, ResembleAI/chatterbox) have weights and no config."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hub = root / "models--hexgrad--Kokoro-82M"
            snap = hub / "snapshots" / "abc"
            snap.mkdir(parents=True)
            (snap / "kokoro-v1_0.pth").write_bytes(b"w" * 64)
            (hub / "blobs").mkdir()
            (hub / "refs").mkdir()
            self.assertEqual(list_models(str(root)), [])

    def test_hub_kokoro_config_without_model_type_is_skipped(self):
        """hexgrad Kokoro ships istftnet/plbert config — mlx-audio cannot type it."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hub = root / "models--hexgrad--Kokoro-82M"
            snap = hub / "snapshots" / "f3ff3571"
            snap.mkdir(parents=True)
            (snap / "config.json").write_text(
                json.dumps({"istftnet": {"upsample_rates": [10, 6]}, "hidden_dim": 512, "vocab": {"a": 43}}),
                encoding="utf-8",
            )
            (snap / "kokoro-v1_0.pth").write_bytes(b"w" * 64)
            (hub / "blobs").mkdir()
            (hub / "refs").mkdir()
            self.assertEqual(list_models(str(root)), [])

    def test_clip_encoder_is_not_listed(self):
        """openai/clip-vit is a dual encoder. mlx-vlm has no Serve path for it."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hub = root / "models--openai--clip-vit-large-patch14"
            snap = hub / "snapshots" / "abc"
            snap.mkdir(parents=True)
            (snap / "config.json").write_text(
                json.dumps({
                    "model_type": "clip",
                    "architectures": ["CLIPModel"],
                    "vision_config": {"hidden_size": 1024},
                    "text_config": {"hidden_size": 768},
                }),
                encoding="utf-8",
            )
            (snap / "model.safetensors").write_bytes(b"w")
            (hub / "blobs").mkdir()
            (hub / "refs").mkdir()
            self.assertEqual(list_models(str(root)), [])

    def test_hub_diffusers_model_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hub = root / "models--stable-diffusion-v1-5--stable-diffusion-v1-5"
            snap = hub / "snapshots" / "abc"
            unet = snap / "unet"
            unet.mkdir(parents=True)
            (snap / "model_index.json").write_text(
                json.dumps({"_class_name": "StableDiffusionPipeline"}),
                encoding="utf-8",
            )
            (unet / "diffusion_pytorch_model.safetensors").write_bytes(b"w" * 32)
            (hub / "blobs").mkdir()
            (hub / "refs").mkdir()
            models = list_models(str(root))
            self.assertEqual(len(models), 1)
            self.assertEqual(models[0]["repo"], "stable-diffusion-v1-5/stable-diffusion-v1-5")
            self.assertEqual(models[0]["engine"], "image")
            self.assertEqual(models[0]["path"], str(snap))

    def test_hub_blobs_dir_is_not_a_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hub = root / "models--openai--clip-vit-large-patch14"
            blobs = hub / "blobs"
            blobs.mkdir(parents=True)
            (blobs / "config.json").write_text("{}", encoding="utf-8")
            (blobs / "model.safetensors").write_bytes(b"w")
            (hub / "refs").mkdir()
            models = list_models(str(root))
            self.assertEqual(models, [])

    def test_features_from_template_and_thinking_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = root / "acme" / "TinyChat-4bit"
            tools.mkdir(parents=True)
            (tools / "config.json").write_text(
                json.dumps({"model_type": "olmo", "quantization": {"bits": 4}}),
                encoding="utf-8",
            )
            (tools / "model.safetensors").write_bytes(b"w" * 64)
            (tools / "tokenizer_config.json").write_text(
                json.dumps({"chat_template": "{{ tools }} <tool_call>"}),
                encoding="utf-8",
            )
            think = root / "acme" / "Mystery-4bit"
            _write_model(think)
            (think / "config.json").write_text(
                json.dumps({
                    "model_type": "llama",
                    "enable_thinking": True,
                    "quantization": {"bits": 4},
                }),
                encoding="utf-8",
            )
            (think / "model.safetensors").write_bytes(b"w" * 64)
            models = {m["repo"]: m for m in list_models(str(root))}
            self.assertEqual(
                models["acme/TinyChat-4bit"]["features"],
                {"tool": True, "vision": False, "reason": False},
            )
            self.assertEqual(
                models["acme/Mystery-4bit"]["features"],
                {"tool": True, "vision": False, "reason": True},
            )

    def test_hub_skips_datasets_and_spaces(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hub = root / "models--mlx-community--Qwen3-8B-4bit"
            snap = hub / "snapshots" / "abc"
            _write_model(snap)
            (hub / "refs").mkdir()
            (hub / "refs" / "main").write_text("abc", encoding="utf-8")
            (hub / "blobs").mkdir()
            data = root / "datasets--someone--stuff"
            data_snap = data / "snapshots" / "def"
            _write_model(data_snap)
            (data / "refs").mkdir()
            (data / "blobs").mkdir()
            models = list_models(str(root))
            self.assertEqual([m["repo"] for m in models], ["mlx-community/Qwen3-8B-4bit"])

    def test_hub_quant_subfolder(self):
        # `hf download <repo> --include "6-bit/*"` lands config + weights in
        # snapshots/<sha>/6-bit/ — the snapshot root has no config.json.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hub = root / "models--orcarouter--GLM-5.3-Flash-Uncensored-MLX"
            snap = hub / "snapshots" / "7d35ff1a"
            quant = snap / "6-bit"
            _write_model(quant, bits=6)
            (hub / "refs").mkdir(parents=True)
            (hub / "refs" / "main").write_text("7d35ff1a", encoding="utf-8")
            (hub / "blobs").mkdir()
            models = list_models(str(root))
            self.assertEqual(len(models), 1)
            rec = models[0]
            self.assertEqual(rec["repo"], "orcarouter/GLM-5.3-Flash-Uncensored-MLX")
            self.assertTrue(rec["path"].endswith("/6-bit"))
            self.assertEqual(rec["quant"], "6-bit")
            self.assertEqual(rec["id"], "lm-orcarouter-glm-5-3-flash-uncensored-mlx-6-bit")
            self.assertIn("6-bit", rec["name"])

    def test_hub_multi_quant_siblings_distinct_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hub = root / "models--acme--Bundle"
            snap = hub / "snapshots" / "abc"
            _write_model(snap / "4-bit", bits=4)
            _write_model(snap / "6-bit", bits=6)
            (hub / "refs").mkdir(parents=True)
            (hub / "refs" / "main").write_text("abc", encoding="utf-8")
            (hub / "blobs").mkdir()
            models = list_models(str(root))
            ids = {m["id"] for m in models}
            self.assertEqual(len(models), 2)
            self.assertEqual(len(ids), 2)
            self.assertEqual(
                ids,
                {"lm-acme-bundle-4-bit", "lm-acme-bundle-6-bit"},
            )

    def test_hub_root_config_subfolder_weights(self):
        # Config at the snapshot root but weights only in a quant subfolder:
        # prefer the deeper dir that can actually be served.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hub = root / "models--acme--Split"
            snap = hub / "snapshots" / "abc"
            snap.mkdir(parents=True)
            (snap / "config.json").write_text(
                json.dumps({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}),
                encoding="utf-8",
            )
            _write_model(snap / "6-bit", bits=6)
            (hub / "refs").mkdir(parents=True)
            (hub / "refs" / "main").write_text("abc", encoding="utf-8")
            (hub / "blobs").mkdir()
            models = list_models(str(root))
            self.assertEqual(len(models), 1)
            self.assertTrue(models[0]["path"].endswith("/6-bit"))

    def test_minimax_m3_vl_scans_as_lm(self):
        """minimax_m3_vl looks VL but runs text-only on patched mlx-lm."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "thetom-ai" / "MiniMax-M3-ConfigI-MLX"
            path.mkdir(parents=True)
            (path / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "minimax_m3_vl",
                        "architectures": ["MiniMaxM3SparseForConditionalGeneration"],
                    }
                ),
                encoding="utf-8",
            )
            (path / "model.safetensors").write_bytes(b"w")
            models = list_models(str(root))
            self.assertEqual(models[0]["engine"], "lm")
            self.assertEqual(models[0]["repo"], "thetom-ai/MiniMax-M3-ConfigI-MLX")

    def test_single_model_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Qwen3-8B-4bit"
            _write_model(path)
            models = list_models(str(path))
            self.assertEqual(len(models), 1)
            self.assertEqual(models[0]["repo"], "Qwen3-8B-4bit")

    def test_missing_dir(self):
        result = scan_dirs(["/definitely/missing/mlx-models"])
        self.assertEqual(result["models"], [])
        self.assertEqual(result["errors"][0]["message"], "not found")

    def test_empty_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = scan_dirs([tmp])
            self.assertEqual(result["models"], [])
            self.assertEqual(result["errors"], [])

    def test_slug(self):
        self.assertEqual(slug_model_id("lm", "mlx-community/Qwen3-8B-4bit"), "lm-mlx-community-qwen3-8b-4bit")


if __name__ == "__main__":
    unittest.main()
