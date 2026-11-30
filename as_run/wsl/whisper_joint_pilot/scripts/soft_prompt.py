"""Shallow decoder-input soft prompts for Whisper; no per-layer KV prefixes.

Virtual IDs are only input-side handles for continuous vectors. They are never
added to the tokenizer, output vocabulary, or output projection. Inserting them
in Whisper's initial decoder sequence lets native generation handle positions,
masks, caches, and reinsertion for every long-form segment without custom decoding.
"""

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from transformers import WhisperForConditionalGeneration


class SoftPromptEmbedding(nn.Module):
    def __init__(self, base, num_tokens, seed=18781, text_vocab_size=50257):
        super().__init__()
        self.base = base
        self.vocab_size, self.embedding_dim = base.weight.shape
        self.num_tokens = num_tokens
        self.num_embeddings = self.vocab_size + num_tokens
        self.padding_idx = base.padding_idx
        generator = torch.Generator(device="cpu").manual_seed(seed)
        ids = torch.randint(min(text_vocab_size, self.vocab_size), (num_tokens,), generator=generator)
        self.initialization_ids = ids.tolist()
        initial = base.weight.detach().cpu().index_select(0, ids).clone()
        self.prompt_embeddings = nn.Parameter(initial.to(base.weight.device, base.weight.dtype))

    @property
    def weight(self):
        # Preserve the original tied input/output weight and output vocabulary.
        return self.base.weight

    def forward(self, input_ids):
        normal = self.base(input_ids.clamp(max=self.vocab_size - 1))
        prompt = F.embedding((input_ids - self.vocab_size).clamp(0, self.num_tokens - 1), self.prompt_embeddings)
        return torch.where((input_ids >= self.vocab_size).unsqueeze(-1), prompt, normal)


class SoftPromptWhisper(WhisperForConditionalGeneration):
    def _retrieve_init_tokens(self, *args, **kwargs):
        controls = super()._retrieve_init_tokens(*args, **kwargs)
        embedding = self.model.decoder.embed_tokens
        virtual_ids = torch.arange(embedding.vocab_size, embedding.num_embeddings, device=controls.device)
        return torch.cat([controls[:, :1], virtual_ids.unsqueeze(0).expand(controls.shape[0], -1), controls[:, 1:]], dim=1)


def attach_soft_prompt(model, num_tokens=20, seed=18781):
    if not 0 < num_tokens < model.config.max_target_positions - 4:
        raise ValueError("Invalid number of soft prompt tokens")
    if isinstance(model.model.decoder.embed_tokens, SoftPromptEmbedding):
        raise ValueError("A soft prompt is already attached")
    model.requires_grad_(False)
    embedding = SoftPromptEmbedding(model.model.decoder.embed_tokens, num_tokens, seed, model.config.eos_token_id)
    model.model.decoder.embed_tokens = embedding
    # Keep the pretrained instance and all original Parameters, including tied weights.
    model.__class__ = SoftPromptWhisper
    return model


def prompt_parameter(model):
    return model.model.decoder.embed_tokens.prompt_embeddings


def virtual_token_ids(model):
    embedding = model.model.decoder.embed_tokens
    return list(range(embedding.vocab_size, embedding.num_embeddings))


def teacher_forcing_batch(model, tokenizer, texts, device):
    """Predict transcript/EOS only, with no targets on controls or prompt positions."""
    controls = list(tokenizer.prefix_tokens)
    prefix = controls[:1] + virtual_token_ids(model) + controls[1:]
    sequences = [prefix + tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id] for text in texts]
    length = max(len(ids) - 1 for ids in sequences)
    if length > model.config.max_target_positions:
        raise ValueError("Transcript plus soft prompt exceeds decoder context; no silent truncation is allowed")
    decoder_ids = torch.full((len(texts), length), tokenizer.pad_token_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(decoder_ids)
    labels = torch.full_like(decoder_ids, -100)
    for i, ids in enumerate(sequences):
        n = len(ids) - 1
        decoder_ids[i, :n] = torch.tensor(ids[:-1], device=device)
        mask[i, :n] = 1
        labels[i, :n] = torch.tensor(ids[1:], device=device)
        labels[i, :len(prefix) - 1] = -100
    return {"decoder_input_ids": decoder_ids, "decoder_attention_mask": mask, "labels": labels}


def save_soft_prompt(model, folder, config):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    config = {**config, "method": "decoder_input_soft_prompt", "placement": "after_sot_before_language_task",
              "num_virtual_tokens": model.model.decoder.embed_tokens.num_tokens,
              "hidden_size": model.config.d_model,
              "initialization_token_ids": model.model.decoder.embed_tokens.initialization_ids}
    temporary = folder / "soft_prompt.safetensors.tmp"
    save_file({"prompt_embeddings": prompt_parameter(model).detach().cpu().contiguous()}, str(temporary))
    temporary.replace(folder / "soft_prompt.safetensors")
    temporary = folder / "soft_prompt_config.json.tmp"
    temporary.write_text(json.dumps(config, indent=2) + "\n")
    temporary.replace(folder / "soft_prompt_config.json")


def load_soft_prompt(model, folder):
    folder = Path(folder)
    if (folder/'current.json').exists() or not (folder/'soft_prompt_config.json').exists():
        from scripts.training_checkpoint import resolve_checkpoint
        folder = resolve_checkpoint(folder, training=False)
    config = json.loads((folder / "soft_prompt_config.json").read_text())
    if config["method"] != "decoder_input_soft_prompt" or config["placement"] != "after_sot_before_language_task":
        raise ValueError("Unsupported soft prompt checkpoint layout")
    if config["hidden_size"] != model.config.d_model:
        raise ValueError("Soft prompt and base model dimensions do not match")
    attach_soft_prompt(model, config["num_virtual_tokens"], config.get("seed", 18781))
    state = load_file(str(folder / "soft_prompt.safetensors"))
    value = state["prompt_embeddings"]
    if tuple(value.shape) != tuple(prompt_parameter(model).shape) or not torch.isfinite(value).all():
        raise ValueError("Invalid soft prompt tensor")
    with torch.no_grad():
        prompt_parameter(model).copy_(value)
    return model
