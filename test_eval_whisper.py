"""Tests of metric accounting, audio handling and resumable evaluation safety."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from scripts.eval_whisper import (
    aggregate, compare_baseline, error_counts, load_audio, load_manifest,
    parse_args, read_predictions, transcribe_batch,
)


class EvaluationTests(unittest.TestCase):
    def test_team_cli_aliases_keep_the_same_dataset_selection(self):
        from unittest.mock import patch

        argv = ["eval_whisper.py", "--sets", "l2_val", "l2_test", "ls_dev", "ls_test",
                "--out_dir", "results/example", "--batch_size", "8", "--num_beams", "1"]
        with patch("sys.argv", argv):
            args = parse_args()
        self.assertEqual(args.datasets, ["l2_val_dual", "l2_test_dual", "libri_dev_clean", "libri_test_clean"])
        self.assertEqual(args.output_dir, Path("results/example"))
        self.assertEqual(args.batch_size, 8)

    def test_legacy_summary_is_rejected_with_an_explanation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "summary.json"
            path.write_text(json.dumps({"config": {}, "results": {}}))
            with self.assertRaisesRegex(ValueError, "Legacy summary schema"):
                compare_baseline({}, path)

    def test_corpus_wer_is_word_weighted_and_handles_empty_predictions(self):
        def record(reference, hypothesis):
            return {**error_counts(reference, hypothesis), "duration_seconds": 1,
                    "generation_limit_reached": False}
        result = aggregate([
            record("one two three four five six seven eight nine", "one two three four five six seven eight nine"),
            record("ten", ""),
        ])
        self.assertEqual(result["reference_words"], 10)
        self.assertEqual(result["wer_percent"], 10)  # Not mean sentence WER = 50%.
        self.assertEqual(error_counts("a b c", "a x c d")["insertions"], 1)
        self.assertEqual(error_counts("", "hallucination")["insertions"], 1)

    def test_resampling_preserves_time_and_downmixes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "stereo.wav"
            sf.write(path, np.full((44100, 2), 0.25, dtype=np.float32), 44100)
            audio, duration = load_audio(path)
            self.assertEqual(audio.shape, (16000,))
            self.assertEqual(duration, 1)
            self.assertAlmostEqual(float(audio[8000]), 0.25, places=3)

    def test_manifest_paths_are_rooted_not_cwd_and_ids_are_unique(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "audio.wav").touch()
            row = {"id": "a", "audio": "audio.wav", "text": "hello"}
            manifest = root / "manifest.jsonl"
            manifest.write_text(json.dumps(row) + "\n")
            self.assertEqual(load_manifest(manifest, root), [row])
            manifest.write_text((json.dumps(row) + "\n") * 2)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_manifest(manifest, root)

    def test_resume_recovers_partial_line_and_rejects_changed_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.jsonl"
            source = {"id": "a", "audio": "a.wav", "text": "hello"}
            cached = {"id": "a", "audio": "a.wav", "reference": "hello"}
            valid = json.dumps(cached) + "\n"
            path.write_text(valid + '{"id":')
            self.assertEqual(read_predictions(path, [source]), [cached])
            self.assertEqual(path.read_text(), valid)
            with self.assertRaisesRegex(ValueError, "input changed"):
                read_predictions(path, [{**source, "text": "changed"}])

    def test_comparison_signs_and_protocol_guard(self):
        protocol = {"normalizer": "english", "num_beams": 1, "max_new_tokens": 440,
                    "max_samples": None, "decode_policy": "test",
                    "manifests": {"target": "same", "source": "same"}}
        baseline = {"protocol": protocol, "datasets": {
            "target": {"wer_percent": 25}, "source": {"wer_percent": 5}}}
        adapted = {"protocol": protocol, "datasets": {
            "target": {"wer_percent": 15, "domain": "target"},
            "source": {"wer_percent": 8, "domain": "source"}}}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "baseline.json"
            path.write_text(json.dumps(baseline))
            result = compare_baseline(adapted, path)
            self.assertEqual(result["target"]["target_gain_pp"], 10)
            self.assertEqual(result["source"]["source_forgetting_pp"], 3)
            adapted["protocol"] = {**protocol, "normalizer": "basic"}
            with self.assertRaisesRegex(ValueError, "protocol mismatch"):
                compare_baseline(adapted, path)

    def test_long_audio_is_not_truncated_or_given_reference_text(self):
        import torch
        from types import SimpleNamespace

        class Processor:
            tokenizer = SimpleNamespace(eos_token_id=99)

            def feature_extractor(self, audios, **kwargs):
                self.feature_args = kwargs
                return SimpleNamespace(input_features=torch.zeros(1, 80, 3100),
                                       attention_mask=torch.ones(1, 3100))

            def batch_decode(self, tokens, **kwargs):
                return ["decoded audio"]

        class Model:
            def generate(self, **kwargs):
                self.args = kwargs
                return torch.tensor([[1, 2, 3, 4, 5, 99]])

        processor, model = Processor(), Model()
        transcribe_batch(model, processor, [np.zeros(31 * 16000, dtype=np.float32)],
                         torch, "cpu", torch.float32, 1, 440)
        self.assertFalse(processor.feature_args["truncation"])
        self.assertEqual(processor.feature_args["padding"], "longest")
        self.assertTrue(model.args["return_timestamps"])
        self.assertFalse(model.args["condition_on_prev_tokens"])
        self.assertNotIn("decoder_input_ids", model.args)
        self.assertNotIn("prompt_ids", model.args)

    def test_generation_limit_uses_native_output_without_decoder_prefix(self):
        import torch
        from types import SimpleNamespace

        processor = SimpleNamespace(
            tokenizer=SimpleNamespace(eos_token_id=99),
            feature_extractor=lambda *a, **k: SimpleNamespace(
                input_features=torch.zeros(2, 80, 3000), attention_mask=torch.ones(2, 3000)),
            batch_decode=lambda *a, **k: ["limited", "ended"],
        )
        # Whisper removes the input prefix and EOS; shorter members are EOS-padded.
        model = SimpleNamespace(generate=lambda **k: torch.tensor([[1, 2, 3, 4], [1, 2, 99, 99]]))
        _, warnings = transcribe_batch(model, processor, [np.zeros(16000)] * 2,
                                       torch, "cpu", torch.float32, 1, 4)
        self.assertEqual(warnings, [True, False])


if __name__ == "__main__":
    unittest.main()
