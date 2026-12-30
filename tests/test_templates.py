"""Tests for mlx_edge.templates."""

# Test-suite conventions: terse unittest style (no docstrings), pokes private
# members under test, and re-imports lazily inside methods.
# pylint: disable=missing-class-docstring,missing-function-docstring,protected-access,redefined-outer-name,reimported,too-few-public-methods,too-many-public-methods,too-many-lines,unused-argument,duplicate-code

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mlx_edge.templates import (
    HARMONY_TEMPLATE,
    MINIMAX_THINK_TEMPLATE,
    has_local_template,
    template_for_spawn,
    template_opens_generation,
)


class TemplateTests(unittest.TestCase):
    def test_skips_non_directory_hub_ids(self):
        self.assertEqual(template_for_spawn("qwen", []), [])
        self.assertEqual(template_for_spawn("mlx-community/Qwen3-8B-4bit", ["--temp", "0.2"]), ["--temp", "0.2"])

    def test_skips_when_flag_already_present(self):
        extra = ["--chat-template", "already"]
        self.assertEqual(template_for_spawn("/not/a/real/dir", extra), extra)

    def test_skips_when_checkpoint_has_template(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Qwen3-8B-4bit"
            path.mkdir()
            (path / "tokenizer_config.json").write_text(
                json.dumps({"chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"}),
                encoding="utf-8",
            )
            self.assertTrue(has_local_template(str(path)))
            self.assertEqual(template_for_spawn(str(path), []), [])

    def test_injects_harmony_for_minimax_without_template(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "MiniMax-M2.7-ConfigI-MLX"
            path.mkdir()
            (path / "config.json").write_text("{}", encoding="utf-8")
            with mock.patch("mlx_edge.templates._http_text", return_value=None):
                extra = template_for_spawn(str(path), [])
            self.assertEqual(extra[0], "--chat-template")
            self.assertIn("<|channel|>", extra[1])
            self.assertIn("<|start|>assistant", extra[1])
            self.assertIn(HARMONY_TEMPLATE.strip()[:40], extra[1])

    def test_minimax_m27_injects_think_template(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "MiniMax-M2.7-8bit"
            path.mkdir()
            (path / "config.json").write_text("{}", encoding="utf-8")
            with mock.patch("mlx_edge.templates._http_text", return_value=None):
                extra = template_for_spawn(str(path), [])
            self.assertEqual(extra[0], "--chat-template")
            self.assertIn("]~b]ai", extra[1])
            self.assertIn("<think>", extra[1])
            self.assertIn("<minimax:tool_call>", extra[1])
            self.assertIn("{%- if tools", extra[1])
            gen = extra[1].split("add_generation_prompt")[-1]
            self.assertIn("<think>", gen)

    def test_minimax_m2_also_gets_think_opener(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "MiniMax-M2-8bit"
            path.mkdir()
            (path / "config.json").write_text("{}", encoding="utf-8")
            with mock.patch("mlx_edge.templates._http_text", return_value=None):
                extra = template_for_spawn(str(path), [])
            self.assertIn("<think>", extra[1])
            self.assertTrue(template_opens_generation(MINIMAX_THINK_TEMPLATE))

    def test_minimax_stub_without_think_still_injects(self):
        """mlx-community MiniMax often has a role-marker template and no <think>."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "MiniMax-M2.7-8bit"
            path.mkdir()
            stub = (
                "{% for m in messages %}{{ ']~b]' ~ m.role }}{% endfor %}"
                "{% if add_generation_prompt %}]~b]ai{% endif %}"
            )
            (path / "tokenizer_config.json").write_text(
                json.dumps({"chat_template": stub}),
                encoding="utf-8",
            )
            self.assertTrue(has_local_template(str(path)))
            self.assertFalse(template_opens_generation(stub))
            with mock.patch("mlx_edge.templates._http_text", return_value=None):
                extra = template_for_spawn(str(path), [])
            self.assertEqual(extra[0], "--chat-template")
            gen = extra[1].split("add_generation_prompt")[-1]
            self.assertIn("<think>", gen)
            self.assertIn("]~b]ai", gen)

    def test_harmony_generation_prompt_starts_in_final(self):
        self.assertIn("<|start|>assistant<|channel|>final<|message|>", HARMONY_TEMPLATE)
        gen = HARMONY_TEMPLATE.rsplit("add_generation_prompt", maxsplit=1)[-1]
        self.assertIn("final", gen)
        self.assertNotIn("analysis", gen)
        self.assertIn("{%- if tools", HARMONY_TEMPLATE)
        self.assertIn("to=functions", HARMONY_TEMPLATE)
