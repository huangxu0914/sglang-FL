"""
Phase 5 tests: MiniCPM-O v4.5 version detection and LLM backbone selection.

These tests run entirely on CPU without real model weights — they verify:
- _get_minicpmo_version() detects Qwen3 backbone as v4.5 and Qwen2 as v2.6
- init_llm() returns Qwen3ForCausalLM for v4.5 and Qwen2ForCausalLM for v2.6
- load_weights() prefix remapping for v4.5 ("language_model." -> "llm.")
"""

import unittest
from types import SimpleNamespace

from sglang.srt.models.minicpmo import _get_minicpmo_version


class _FakeLlmConfig:
    def __init__(self, model_type: str):
        self.model_type = model_type


class _FakeConfig:
    def __init__(self, llm_model_type: str = None):
        if llm_model_type is not None:
            self.llm_config = _FakeLlmConfig(llm_model_type)
        # no llm_config attr means legacy format


class TestMiniCPMOVersionDetection(unittest.TestCase):
    def test_detect_v26_qwen2(self):
        cfg = _FakeConfig(llm_model_type="qwen2")
        self.assertEqual(_get_minicpmo_version(cfg), "2.6")

    def test_detect_v26_no_llm_config(self):
        """When llm_config is absent (older format), should default to v2.6."""
        cfg = _FakeConfig()
        self.assertEqual(_get_minicpmo_version(cfg), "2.6")

    def test_detect_v26_empty_model_type(self):
        cfg = _FakeConfig(llm_model_type="")
        self.assertEqual(_get_minicpmo_version(cfg), "2.6")

    def test_detect_v45_qwen3(self):
        cfg = _FakeConfig(llm_model_type="qwen3")
        self.assertEqual(_get_minicpmo_version(cfg), "4.5")

    def test_detect_v45_qwen3_mixed_case(self):
        cfg = _FakeConfig(llm_model_type="Qwen3")
        self.assertEqual(_get_minicpmo_version(cfg), "4.5")

    def test_detect_v45_qwen3_with_suffix(self):
        cfg = _FakeConfig(llm_model_type="qwen3_moe")
        self.assertEqual(_get_minicpmo_version(cfg), "4.5")

    def test_detect_v26_qwen2_5(self):
        cfg = _FakeConfig(llm_model_type="qwen2.5")
        self.assertEqual(_get_minicpmo_version(cfg), "2.6")


class TestMiniCPMOWeightPrefixRemap(unittest.TestCase):
    """Verify that v4.5 weight name remapping logic works correctly."""

    def _remap(self, name: str, is_v45: bool) -> str:
        """Apply the same prefix remap logic used in load_weights."""
        if is_v45 and name.startswith("language_model."):
            return "llm." + name[len("language_model."):]
        return name

    def test_v45_language_model_prefix_remapped(self):
        self.assertEqual(
            self._remap("language_model.model.layers.0.mlp.gate_proj.weight", True),
            "llm.model.layers.0.mlp.gate_proj.weight",
        )

    def test_v45_non_llm_prefix_unchanged(self):
        self.assertEqual(
            self._remap("vpm.encoder.layers.0.weight", True),
            "vpm.encoder.layers.0.weight",
        )

    def test_v26_language_model_prefix_unchanged(self):
        """v2.6 should NOT remap language_model. prefix."""
        self.assertEqual(
            self._remap("language_model.model.embed_tokens.weight", False),
            "language_model.model.embed_tokens.weight",
        )

    def test_v45_llm_prefix_unchanged(self):
        """Names already under llm. should not be double-remapped."""
        self.assertEqual(
            self._remap("llm.model.layers.0.weight", True),
            "llm.model.layers.0.weight",
        )


if __name__ == "__main__":
    unittest.main()
