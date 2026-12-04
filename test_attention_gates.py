"""Regression tests for scaling an attention-only Whisper PEFT checkpoint."""

from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.attention_gates import AttentionGates, GROUPS, PROJECTIONS, check_logit_activity
from scripts.eval_whisper import adapter_metadata, compare_baseline, matches_training_base, parse_args


class Values(np.ndarray):
    """Array with the tensor operations used for the small verification fixture."""
    def detach(self):
        return self

    def float(self):
        return self.astype(np.float32)

    def abs(self):
        return np.abs(self)

    def numel(self):
        return self.size


class MiniAdapter:
    def __init__(self):
        self.active_adapters = ["default"]
        self.peft_config = {"default": SimpleNamespace(peft_type="LORA", bias="none", modules_to_save=None)}
        self.config = SimpleNamespace(encoder_layers=1, decoder_layers=1)
        self.nodes = [("encoder.layers.0.self_attn", SimpleNamespace(scaling=0.125))]
        self.enabled = True
        for index, stem in enumerate(("encoder.layers.0.self_attn", "decoder.layers.0.self_attn", "decoder.layers.0.encoder_attn")):
            for projection in PROJECTIONS:
                a = np.array([[1.0, 2.0]]).view(Values)
                b = np.array([[2.0], [3.0]]).view(Values)
                self.nodes.append(("base_model.model.model." + stem + "." + projection,
                                   SimpleNamespace(scaling={"default": float(index + 1)}, merged=False,
                                                   disable_adapters=False, lora_A={"default": SimpleNamespace(weight=a)},
                                                   lora_B={"default": SimpleNamespace(weight=b)})))

    def named_modules(self):
        return iter(self.nodes)

    @contextmanager
    def disable_adapter(self):
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = True

    def logits(self):
        value = sum(node.scaling["default"] for _, node in self.nodes if hasattr(node, "lora_A"))
        return np.array([10 + value if self.enabled else 10]).view(Values)


class GateTests(unittest.TestCase):
    def test_ablation_and_reapplication_use_native_scales(self):
        model = MiniAdapter()
        gates = AttentionGates(model)
        audit = gates.audit()
        self.assertEqual([audit[g]["parameter_count"] for g in GROUPS], [16, 16, 16])
        # A=[1,2], B=[2,3]^T; ||BA||_F^2=65 per projection.
        self.assertAlmostEqual(audit["decoder_cross"]["native_delta_frobenius_norm"], 3 * (4 * 65) ** 0.5)
        checks = check_logit_activity(model, gates, model.logits)
        self.assertEqual(checks["ablation_max_abs"], dict(zip(GROUPS, [4, 8, 12])))
        gates.apply((0.25, 0.5, 0.75))
        self.assertEqual(model.logits().item(), 10 + 1 + 4 + 9)
        gates.apply((0, 0, 0))
        gates.apply((0.25, 0.5, 0.75))
        self.assertEqual(model.logits().item(), 24)

    def test_rejects_incomplete_and_ffn_adapters(self):
        model = MiniAdapter()
        model.nodes.append(("model.encoder.layers.0.fc1", model.nodes[1][1]))
        with self.assertRaisesRegex(ValueError, "outside"):
            AttentionGates(model)
        model.nodes = model.nodes[:-2]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            AttentionGates(model)

    def test_inactive_groups_fail_numeric_audit(self):
        model = MiniAdapter()
        for path, layer in model.nodes:
            if "decoder.layers.0.encoder_attn." in path:
                layer.lora_B["default"].weight.fill(0)
        with self.assertRaisesRegex(ValueError, "decoder_cross"):
            AttentionGates(model).audit()

    def test_cli_serializes_three_scale_values_in_fixed_order(self):
        with patch("sys.argv", ["eval", "--adapter", "ckpt", "--attention-scales", "0.5", "1", "0",
                                "--sets", "l2_val", "libri_dev_other", "--verify-attention-gates"]):
            args = parse_args()
            self.assertEqual(args.attention_scales, [0.5, 1.0, 0.0])
            self.assertTrue(args.verify_attention_gates)

    def test_gated_comparison_rejects_mismatched_base_weights(self):
        reference = dict(normalizer="english", num_beams=1, max_new_tokens=440, max_samples=None,
                         decode_policy="fixed", model_sha256={"weights": "base"}, device="cuda",
                         dtype="float16", batch_size=4)
        adapted = dict(reference, attention_scales=[0, 0, 1], model_sha256={"weights": "different"})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "baseline.json"
            path.write_text(json.dumps({"protocol": reference, "datasets": {}}))
            with self.assertRaisesRegex(ValueError, "model_sha256"):
                compare_baseline({"protocol": adapted, "datasets": {}}, path)

    def test_adapterhub_checkpoint_is_routed_separately_and_requires_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "adapter_config.json").write_text(json.dumps({"config": {"architecture": "seq_bn"}}))
            (path / "pytorch_model_head.bin").write_bytes(b"head alone")
            with self.assertRaisesRegex(SystemExit, "weights are missing"):
                adapter_metadata(path)
            (path / "pytorch_adapter.bin").write_bytes(b"adapter fixture")
            self.assertEqual(adapter_metadata(path)["adapter_backend"], "adapterhub")
            with self.assertRaisesRegex(SystemExit, "requires a joint"):
                adapter_metadata(path, [1, 1, 1])

    def test_historical_soft_prompt_hashes_still_require_all_original_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            saved = {"config.json": "config", "model.safetensors": "weights", "merges.txt": "bpe"}
            for name in saved:
                (path / name).touch()
            current = dict(saved, **{"chat_template.jinja": "extra"})
            self.assertTrue(matches_training_base(saved, current, path))
            self.assertFalse(matches_training_base(dict(saved, **{"model.safetensors": "other"}), current, path))


if __name__ == "__main__":
    unittest.main()
