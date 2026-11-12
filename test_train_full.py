"""Full SFT target alignment, encoder/decoder gradients and durable optimizer recovery."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from transformers import WhisperConfig, WhisperForConditionalGeneration
from scripts.train_full import teacher_forcing_batch
from scripts.training_checkpoint import publish_full_checkpoint, resolve_checkpoint


def model():
    torch.manual_seed(7)
    config = WhisperConfig(vocab_size=64, d_model=16, encoder_layers=1, decoder_layers=1,
                           encoder_attention_heads=2, decoder_attention_heads=2,
                           encoder_ffn_dim=32, decoder_ffn_dim=32, num_mel_bins=4,
                           max_source_positions=4, max_target_positions=64,
                           pad_token_id=0, bos_token_id=1, eos_token_id=2, decoder_start_token_id=1,
                           suppress_tokens=None, begin_suppress_tokens=None)
    return WhisperForConditionalGeneration(config).requires_grad_(True)


def tokenizer():
    return SimpleNamespace(prefix_tokens=[1, 3, 4, 5], eos_token_id=2, pad_token_id=0,
                           encode=lambda text, **k: [10, 11] if text == 'two' else [12])


class FullTrainingTests(unittest.TestCase):
    def test_labels_keep_first_word_eos_and_mask_controls_padding(self):
        batch = teacher_forcing_batch(model(), tokenizer(), ['two', 'one'], 'cpu')
        self.assertEqual(batch['decoder_input_ids'].tolist(), [[1, 3, 4, 5, 10, 11], [1, 3, 4, 5, 12, 0]])
        self.assertEqual(batch['labels'].tolist(), [[-100, -100, -100, 10, 11, 2], [-100, -100, -100, 12, 2, -100]])
        self.assertEqual(batch['decoder_attention_mask'][1].tolist(), [1, 1, 1, 1, 1, 0])

    def test_full_backbone_updates_with_gradient_checkpointing(self):
        m = model().train()
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        opt = torch.optim.AdamW(m.parameters(), lr=.001, foreach=False)
        before = {k: p.detach().clone() for k, p in m.named_parameters()}
        batch = teacher_forcing_batch(m, tokenizer(), ['two', 'one'], 'cpu')
        m(input_features=torch.randn(2, 4, 8), **batch, use_cache=False).loss.backward()
        self.assertTrue(all(p.requires_grad and p.grad is not None for p in m.parameters()))
        opt.step()
        for name in ['model.encoder.layers.0.self_attn.q_proj.weight', 'model.decoder.layers.0.self_attn.q_proj.weight']:
            self.assertFalse(torch.equal(dict(m.named_parameters())[name], before[name]))

    def test_full_snapshot_fallback_and_exact_adam_continuation(self):
        m = model().eval()
        opt = torch.optim.AdamW(m.parameters(), lr=.001, foreach=False)
        scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=.8)
        features = torch.randn(2, 4, 8)
        batch = teacher_forcing_batch(m, tokenizer(), ['two', 'one'], 'cpu')
        def step(net, optimizer, schedule):
            optimizer.zero_grad(set_to_none=True)
            net(input_features=features, **batch, use_cache=False).loss.backward()
            optimizer.step()
            schedule.step()
        step(m, opt, scheduler)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)/'last'
            payload = {'state': {'global_step': 1}, 'optimizer': opt.state_dict(), 'scheduler': scheduler.state_dict()}
            first = publish_full_checkpoint(m, folder, {'global_step': 1}, payload)
            second = publish_full_checkpoint(m, folder, {'global_step': 2}, payload)
            (second/'model.safetensors').write_bytes(b'corrupt')
            self.assertEqual(resolve_checkpoint(folder), first.resolve())
            saved = torch.load(first/'training_state.pt', weights_only=True)
            restored = WhisperForConditionalGeneration.from_pretrained(first).requires_grad_(True).eval()
            new_opt = torch.optim.AdamW(restored.parameters(), lr=.001, foreach=False)
            new_scheduler = torch.optim.lr_scheduler.StepLR(new_opt, step_size=1, gamma=.8)
            new_opt.load_state_dict(saved['optimizer'])
            new_scheduler.load_state_dict(saved['scheduler'])
            step(m, opt, scheduler)
            step(restored, new_opt, new_scheduler)
            for key, value in m.state_dict().items():
                torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)
            self.assertEqual(scheduler.state_dict(), new_scheduler.state_dict())


if __name__ == '__main__':
    unittest.main()
