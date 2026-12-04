#!/usr/bin/env python3
"""
Bottleneck (Sequential Residual) Adapter modules for Whisper.

Counterpart to classmates' soft_prompt.py: model construction / save / load only.
Training lives in train_adapter.py; evaluation uses shared eval_whisper.py.

Uses AdapterHub `adapters` (SeqBnConfig), not PEFT/LoRA.
placement: encoder | decoder | all
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

BACKEND_META = "adapter_backend.json"


def bottleneck_dim_to_reduction_factor(hidden_size: int, bottleneck_dim: int) -> int:
    if bottleneck_dim <= 0:
        raise ValueError(f"bottleneck_dim must be positive, got {bottleneck_dim}")
    if hidden_size % bottleneck_dim != 0:
        raise ValueError(
            f"hidden_size={hidden_size} must be divisible by bottleneck_dim={bottleneck_dim} "
            f"(AdapterHub SeqBnConfig uses reduction_factor = hidden / bottleneck)."
        )
    return hidden_size // bottleneck_dim


def build_seq_bn_config(reduction_factor: int = 12, non_linearity: str = "gelu"):
    from adapters import SeqBnConfig
    return SeqBnConfig(reduction_factor=reduction_factor, non_linearity=non_linearity)


def _freeze_side_adapters(model, where: str) -> int:
    """Freeze encoder- or decoder-side adapter weights (do NOT delete_adapter).

    AdapterHub registers one adapter name for the whole Whisper model. Calling
    delete_adapter(name) removes that adapter globally and causes 'No adapter
    loaded'. Freezing keeps modules present but untrainable; with near-identity
    init they act as pass-through on the frozen side.
    """
    key = f".{where}."
    n = 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lower = name.lower()
        if key in lower and ("adapter" in lower or "adapters" in lower):
            param.requires_grad = False
            n += 1
    return n


def _freeze_decoder_adapters(model) -> int:
    return _freeze_side_adapters(model, "decoder")


def _freeze_encoder_adapters(model) -> int:
    return _freeze_side_adapters(model, "encoder")


def _count_adapter_tensors(model, where: str) -> int:
    """Count parameter tensors whose name contains adapter + encoder/decoder."""
    key = f".{where}."
    n = 0
    for name, _p in model.named_parameters():
        lower = name.lower()
        if key in lower and ("adapter" in lower or "adapters" in lower):
            n += 1
    return n


def _count_trainable_adapter_tensors(model, where: str) -> int:
    key = f".{where}."
    n = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lower = name.lower()
        if key in lower and ("adapter" in lower or "adapters" in lower):
            n += 1
    return n


def assert_no_trainable_side_adapters(model, where: str) -> None:
    key = f".{where}."
    bad = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lower = name.lower()
        if key in lower and ("adapter" in lower or "adapters" in lower):
            bad.append(name)
    if bad:
        preview = "\n  ".join(bad[:20])
        raise RuntimeError(
            f"Placement still has trainable {where} adapter params:\n"
            f"  {preview}"
        )


def assert_no_trainable_decoder_adapters(model) -> None:
    assert_no_trainable_side_adapters(model, "decoder")


def assert_no_trainable_encoder_adapters(model) -> None:
    assert_no_trainable_side_adapters(model, "encoder")


def build_whisper_with_adapter(
    model_id: str = "openai/whisper-small",
    adapter_name: str = "l2_arctic_adapter",
    bottleneck_dim: int = 64,
    reduction_factor: int | None = None,
    non_linearity: str = "gelu",
    placement: str = "encoder",
):
    """
    Load Whisper, inject a Sequential Bottleneck Adapter, freeze the base model.

    placement:
      - "encoder": train encoder adapters only (decoder adapters frozen)
      - "decoder": train decoder adapters only (encoder adapters frozen)
      - "all": train encoder + decoder adapters
    """
    import adapters
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    if placement not in {"all", "encoder", "decoder"}:
        raise ValueError(f"placement must be 'all', 'encoder', or 'decoder', got {placement!r}")

    processor = WhisperProcessor.from_pretrained(model_id)
    processor.tokenizer.set_prefix_tokens(language="en", task="transcribe", predict_timestamps=False)

    model = WhisperForConditionalGeneration.from_pretrained(model_id)
    model.config.use_cache = False
    adapters.init(model)

    hidden = int(model.config.d_model)
    rf = reduction_factor if reduction_factor is not None else bottleneck_dim_to_reduction_factor(hidden, bottleneck_dim)
    actual_bn = hidden // rf
    adapter_config = build_seq_bn_config(reduction_factor=rf, non_linearity=non_linearity)

    # AdapterHub inserts into encoder+decoder; freeze the unused side for partial placement.
    model.add_adapter(adapter_name, config=adapter_config)
    model.train_adapter(adapter_name)
    model.set_active_adapters(adapter_name)

    frozen_encoder = 0
    frozen_decoder = 0
    if placement == "encoder":
        frozen_decoder = _freeze_decoder_adapters(model)
        assert_no_trainable_decoder_adapters(model)
        if _count_trainable_adapter_tensors(model, "encoder") == 0:
            raise RuntimeError("Encoder-only placement left no trainable encoder adapters")
    elif placement == "decoder":
        frozen_encoder = _freeze_encoder_adapters(model)
        assert_no_trainable_encoder_adapters(model)
        if _count_trainable_adapter_tensors(model, "decoder") == 0:
            raise RuntimeError("Decoder-only placement left no trainable decoder adapters")

    info = {
        "backend": "adapters",
        "model_id": model_id,
        "adapter_name": adapter_name,
        "placement": placement,
        "hidden_size": hidden,
        "reduction_factor": rf,
        "bottleneck_dim": actual_bn,
        "non_linearity": non_linearity,
        "frozen_encoder_adapter_tensors": frozen_encoder,
        "frozen_decoder_adapter_tensors": frozen_decoder,
        "encoder_adapter_tensors": _count_adapter_tensors(model, "encoder"),
        "decoder_adapter_tensors": _count_adapter_tensors(model, "decoder"),
        "trainable_encoder_adapter_tensors": _count_trainable_adapter_tensors(model, "encoder"),
        "trainable_decoder_adapter_tensors": _count_trainable_adapter_tensors(model, "decoder"),
        **param_counts(model),
    }
    return model, processor, info


def param_counts(model) -> dict[str, Any]:
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    return {
        "trainable_params": n_train,
        "total_params": n_total,
        "trainable_pct": round(100.0 * n_train / max(n_total, 1), 3),
    }


def list_trainable_parameters(model) -> list[tuple[str, int]]:
    return [(n, p.numel()) for n, p in model.named_parameters() if p.requires_grad]


def print_trainable_parameters(model, max_rows: int | None = None) -> None:
    rows = list_trainable_parameters(model)
    shown = rows if max_rows is None else rows[:max_rows]
    for name, numel in shown:
        print(f"{numel:>10,}  {name}")
    if max_rows is not None and len(rows) > max_rows:
        print(f"... ({len(rows) - max_rows} more trainable tensors)")
    counts = param_counts(model)
    print(
        f"trainable params: {counts['trainable_params']:,} / {counts['total_params']:,} "
        f"({counts['trainable_pct']:.2f}%)"
    )


def assert_adapter_only_trainable(model, adapter_name: str = "l2_arctic_adapter") -> None:
    """Check A: trainable tensors should be adapter modules (plus rare adapter-adjacent buffers)."""
    bad = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lower = name.lower()
        ok = ("adapter" in lower) or ("adapters" in lower) or (adapter_name.lower() in lower)
        if not ok:
            bad.append(name)
    if bad:
        preview = "\n  ".join(bad[:20])
        raise RuntimeError(
            "Expected adapter-only trainable params, but found non-adapter requires_grad=True:\n"
            f"  {preview}"
        )


def save_adapter_checkpoint(model, path: str | Path, adapter_name: str, extra_meta: dict | None = None) -> None:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    model.save_adapter(str(path), adapter_name)
    meta = {"backend": "adapters", "adapter_name": adapter_name, "library": "adapterhub"}
    if extra_meta:
        meta.update(extra_meta)
    (path / BACKEND_META).write_text(json.dumps(meta, indent=2))


def is_adapterhub_checkpoint(path: str | Path) -> bool:
    path = Path(path)
    meta = path / BACKEND_META
    if meta.exists():
        return json.loads(meta.read_text()).get("backend") == "adapters"
    cfg = path / "adapter_config.json"
    if not cfg.exists():
        return False
    data = json.loads(cfg.read_text())
    # PEFT writes peft_type; AdapterHub writes architecture / adapter keys instead.
    return "peft_type" not in data


def load_whisper_with_adapter(
    model_id: str,
    adapter_path: str | Path,
    dtype=None,
    adapter_name: str | None = None,
):
    """
    Rebuild base Whisper + load a saved AdapterHub adapter (for eval_whisper.py).
    Keeps adapters active (no merge); generation uses the residual adapters.

    Loads weights in fp32 first so adapter modules match the base dtype, then
    casts the whole model (base + adapters) to `dtype` if requested.
    """
    import adapters
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    adapter_path = Path(adapter_path)
    if dtype is None:
        dtype = torch.float16

    meta_path = adapter_path / BACKEND_META
    if adapter_name is None and meta_path.exists():
        adapter_name = json.loads(meta_path.read_text()).get("adapter_name")

    processor = WhisperProcessor.from_pretrained(model_id)
    processor.tokenizer.set_prefix_tokens(language="en", task="transcribe", predict_timestamps=False)

    # fp32 load avoids Half vs Float matmul when adapters are inserted
    model = WhisperForConditionalGeneration.from_pretrained(model_id)
    adapters.init(model)

    loaded_name = model.load_adapter(str(adapter_path))
    name = adapter_name or loaded_name
    model.set_active_adapters(name)
    if hasattr(model, "enable_adapters"):
        try:
            model.enable_adapters()
        except Exception:
            pass

    model.to(dtype)
    # Re-assert active adapter after dtype move (some AdapterHub versions reset it)
    model.set_active_adapters(name)
    return processor, model, name
