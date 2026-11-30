"""Regression checks for the attention-policy pilot (no model or network needed)."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import run_joint_pilot as pilot


class PilotTests(unittest.TestCase):
    def test_prespecified_families_and_two_source_selection(self):
        self.assertEqual((len(pilot.GLOBAL), len(pilot.GROUPED), len(set(pilot.GLOBAL + pilot.GROUPED))), (7, 7, 11))
        def record(scales, target, clean, other):
            return {"scales": scales, "wer_percent": {pilot.TARGET: target},
                    "degradation_pp": {pilot.CLEAN: clean, pilot.OTHER: other}}
        base = record((0,0,0), 11., 0., 0.)
        full = record((1,1,1), 9., .10, .26)
        half = record((.5,.5,.5), 9.8, .20, .25)
        group = record((1,0,0), 9.6, .25, .24)
        rows = [base, full, half, group]
        self.assertIs(pilot.select(rows, pilot.GLOBAL, .25, [pilot.CLEAN,pilot.OTHER]), half)
        self.assertIs(pilot.select(rows, pilot.GROUPED, .25, [pilot.CLEAN,pilot.OTHER]), group)
        self.assertIs(pilot.select(rows, pilot.GLOBAL, .25, [pilot.CLEAN]), full)

    def test_reject_step_zero_in_completed_training(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            attempt = root / "train-attempt-0001"
            attempt.mkdir()
            (attempt / "train_summary.json").write_text('{"best_step": 0, "steps_run": 800}')
            with self.assertRaisesRegex(ValueError, "step 0"):
                pilot.train(root, argparse.Namespace(), {})
            self.assertFalse((root / "checkpoint.json").exists())

    def test_accepted_tensor_cannot_change(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            attempt = root / "train-attempt-0001"
            ckpt = attempt / "best"
            ckpt.mkdir(parents=True)
            summary = {"best_step": 100, "steps_run": 100, "trainable_params":7077888, "train_utts":9411}
            (attempt / "train_summary.json").write_text(json.dumps(summary))
            (ckpt / "adapter_config.json").write_text("{}")
            weights = ckpt / "adapter_model.safetensors"
            weights.write_bytes(b"placeholder")
            self.assertEqual(pilot.train(root, argparse.Namespace(), {}), ckpt)
            weights.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "adapter changed"):
                pilot.train(root, argparse.Namespace(), {})

    def test_data_preflight_lists_all_missing(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "manifest_train_dual") as failure:
                pilot.verify_data(Path(tmp), False)
            self.assertIn("manifest_librispeech_dev_other", str(failure.exception))

    def test_orchestration_checks_gates_then_writes_both_selections(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            calls = []
            def evaluate(path, args, datasets, gates=None, ckpt=None, baseline=None):
                calls.append(gates)
                path.mkdir(parents=True)
                for d in datasets:
                    (path / f"{d}.predictions.jsonl").write_text('{"id":"1","hypothesis_normalized":"a"}\n')
                return {d: 10. if d == pilot.TARGET else 3. for d in datasets}
            args = argparse.Namespace(model=Path(tmp), out=out, seed=18781, num_workers=0,
                                      microbatch=4, eval_batch_size=8, clean_only=True, check=False, offline=True)
            data = {k: {"manifest_sha256": "h"} for k in ("val","ls_dev")}
            with patch.object(pilot, "resolve_model", return_value=Path(tmp)), patch.object(pilot, "verify_data", return_value=data), patch.object(pilot, "require_model", return_value={}), \
                    patch.object(pilot, "train", return_value=out / "trained"), patch.object(pilot, "evaluate", side_effect=evaluate):
                pilot.execute(args)
            self.assertEqual(calls[:3], [None, (1,1,1), (0,0,0)])
            self.assertEqual(len(calls), 12)
            data = pilot.read_json(out / "pilot_results.json")
            self.assertEqual(data["protocol"], "clean-only pilot")
            self.assertEqual(data["selection"]["0.25"]["grouped"]["scales"], [0,0,0])
            self.assertIn("Policies selected at the primary budget", (out / "pilot_report.html").read_text(encoding="utf-8"))

    def test_sharded_pytorch_hashes_and_preferred_weights(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps({"model_type":"whisper","d_model":768,"encoder_layers":12,"decoder_layers":12}))
            (root / "tokenizer.json").write_text("{}")
            name = "pytorch_model-00001-of-00001.bin"
            (root / name).write_bytes(b"shard")
            index = "pytorch_model.bin.index.json"
            (root / index).write_text(json.dumps({"weight_map":{"w":name}}))
            self.assertEqual(set(pilot.require_model(root)), {"config.json","tokenizer.json",index,name})
            (root / name).unlink()
            with self.assertRaisesRegex(ValueError, "Missing indexed"):
                pilot.require_model(root)
            (root / "model.safetensors").write_bytes(b"preferred")
            self.assertEqual(set(pilot.require_model(root)), {"config.json","tokenizer.json","model.safetensors"})

if __name__ == "__main__":
    unittest.main()

