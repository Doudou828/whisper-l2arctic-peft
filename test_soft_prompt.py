"""Check prompt gradients, target alignment, and cached decoding against full decoding."""
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path

import torch
from transformers import WhisperConfig, WhisperForConditionalGeneration

from scripts.soft_prompt import attach_soft_prompt, load_soft_prompt, prompt_parameter, save_soft_prompt, teacher_forcing_batch, virtual_token_ids
from scripts.training_checkpoint import publish_checkpoint, resolve_checkpoint


def tiny_model():
    torch.manual_seed(7)
    config = WhisperConfig(vocab_size=64, d_model=16, encoder_layers=1, decoder_layers=1,
                           encoder_attention_heads=2, decoder_attention_heads=2,
                           encoder_ffn_dim=32, decoder_ffn_dim=32, num_mel_bins=4,
                           max_source_positions=4, max_target_positions=64,
                           pad_token_id=0, bos_token_id=1, eos_token_id=2, decoder_start_token_id=1,
                           suppress_tokens=None, begin_suppress_tokens=None)
    model = WhisperForConditionalGeneration(config).eval()
    return attach_soft_prompt(model, 3, seed=11)


class SoftPromptTests(unittest.TestCase):
    def test_validation_cache_is_preserved_but_not_reused_for_changed_prompt(self):
        from scripts.train_soft_prompt import prepare_validation_directory
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)/'validation_epoch_1'
            protocol={'prompt_sha256':'first','device':'cpu'}
            self.assertFalse(prepare_validation_directory(folder,protocol))
            (folder/'l2_val_dual.predictions.jsonl').write_text('cached prediction\n')
            self.assertTrue(prepare_validation_directory(folder,protocol))
            self.assertFalse(prepare_validation_directory(folder,{**protocol,'prompt_sha256':'changed'}))
            backups=list(Path(directory).glob('validation_epoch_1_previous_*'))
            self.assertEqual(len(backups),1)
            self.assertEqual((backups[0]/'l2_val_dual.predictions.jsonl').read_text(),'cached prediction\n')

    def test_generation_inserts_prompt_before_controls_in_each_mode(self):
        from unittest.mock import patch
        model=tiny_model()
        for controls in [[1,3,4,5],[1,3,4]]:
            with patch.object(WhisperForConditionalGeneration,'_retrieve_init_tokens',
                              return_value=torch.tensor([controls,controls])):
                actual=model._retrieve_init_tokens()
            self.assertEqual(actual.tolist(),[[1]+virtual_token_ids(model)+controls[1:]]*2)

    def test_checkpoint_recovers_previous_snapshot_and_optimizer_continuation(self):
        model = tiny_model()
        optimizer = torch.optim.AdamW([prompt_parameter(model)], lr=0.01)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
        def update(current, opt, sched):
            opt.zero_grad()
            prompt_parameter(current).square().sum().backward()
            opt.step(); sched.step()
        update(model, optimizer, scheduler)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)/'last'
            first = publish_checkpoint(model, folder, {'seed':11,'global_step':1}, {
                'optimizer':optimizer.state_dict(), 'scheduler':scheduler.state_dict(),
                'state':{'global_step':1},
            })
            update(model, optimizer, scheduler)
            expected = prompt_parameter(model).detach().clone()
            latest = publish_checkpoint(model, folder, {'seed':11,'global_step':2}, {
                'optimizer':optimizer.state_dict(), 'scheduler':scheduler.state_dict(),
                'state':{'global_step':2},
            })
            self.assertEqual(resolve_checkpoint(folder), latest.resolve())
            # Power loss during a new staging write must not affect publication.
            (latest.parent/'.incomplete.tmp').mkdir()
            self.assertEqual(resolve_checkpoint(folder), latest.resolve())
            (latest/'training_state.pt').write_bytes(b'partial save')
            self.assertEqual(resolve_checkpoint(folder), first.resolve())
            restored = tiny_model()
            restored.model.decoder.embed_tokens = restored.model.decoder.embed_tokens.base
            restored = load_soft_prompt(restored, resolve_checkpoint(folder))
            saved = torch.load(first/'training_state.pt',weights_only=True)
            opt = torch.optim.AdamW([prompt_parameter(restored)],lr=0.01)
            sched = torch.optim.lr_scheduler.StepLR(opt,step_size=1,gamma=0.9)
            opt.load_state_dict(saved['optimizer']); sched.load_state_dict(saved['scheduler'])
            update(restored, opt, sched)
            torch.testing.assert_close(prompt_parameter(restored),expected,rtol=0,atol=0)
            self.assertEqual(sched.get_last_lr(),scheduler.get_last_lr())

    def test_only_prompt_updates_and_checkpoint_reload_is_exact(self):
        model = tiny_model()
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 48)
        original = {n: p.detach().clone() for n,p in model.named_parameters() if not p.requires_grad}
        features = torch.randn(1,4,8)
        ids = torch.tensor([[1]+virtual_token_ids(model)+[3,4,5,8,9]])
        labels = ids.clone(); labels[:,:7] = -100
        optimizer = torch.optim.AdamW([prompt_parameter(model)],lr=0.01)
        previous = prompt_parameter(model).detach().clone()
        result = model(input_features=features,decoder_input_ids=ids,labels=labels,use_cache=False)
        result.loss.backward()
        self.assertTrue(torch.isfinite(prompt_parameter(model).grad).all())
        self.assertGreater(prompt_parameter(model).grad.abs().sum().item(),0)
        optimizer.step()
        self.assertFalse(torch.equal(previous,prompt_parameter(model)))
        for n,p in model.named_parameters():
            if n in original:
                self.assertTrue(torch.equal(p,original[n]),n)
                self.assertIsNone(p.grad)
        with torch.no_grad():
            expected=model(input_features=features,decoder_input_ids=ids,use_cache=False).logits
        with tempfile.TemporaryDirectory() as directory:
            save_soft_prompt(model,directory,{"seed":11})
            restored=tiny_model()
            # Load on an unwrapped model as in the evaluation entry point.
            restored.model.decoder.embed_tokens=restored.model.decoder.embed_tokens.base
            restored=load_soft_prompt(restored,directory).eval()
            actual=restored(input_features=features,decoder_input_ids=ids,use_cache=False).logits
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)

    def test_labels_mask_controls_and_virtual_tokens_without_losing_first_word(self):
        model=tiny_model()
        tokenizer=SimpleNamespace(prefix_tokens=[1,3,4,5],eos_token_id=2,pad_token_id=0,
                                  encode=lambda text,add_special_tokens: [8,9] if text=='two' else [10])
        batch=teacher_forcing_batch(model,tokenizer,['two','one'],'cpu')
        self.assertTrue((batch['labels'][:,:6]==-100).all())
        self.assertEqual(batch['labels'][0,6:].tolist(),[8,9,2])
        self.assertEqual(batch['labels'][1,6:].tolist(),[10,2,-100])
        self.assertEqual(batch['decoder_input_ids'][0,1:4].tolist(),virtual_token_ids(model))

    def test_cached_logits_match_full_sequence_with_prompt_positions(self):
        model=tiny_model()
        features=torch.randn(1,4,8)
        prefix=torch.tensor([[1]+virtual_token_ids(model)+[3,4,5]])
        with torch.no_grad():
            first=model(input_features=features,decoder_input_ids=prefix,use_cache=True)
            cached=model(encoder_outputs=(first.encoder_last_hidden_state,),decoder_input_ids=torch.tensor([[8]]),
                         past_key_values=first.past_key_values,use_cache=True).logits
            full=model(input_features=features,decoder_input_ids=torch.cat([prefix,torch.tensor([[8]])],dim=1),use_cache=False).logits[:,-1:]
        torch.testing.assert_close(cached,full,rtol=1e-4,atol=1e-6)

if __name__=='__main__':
    unittest.main()
