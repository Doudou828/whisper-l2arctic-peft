"""Scale the effective LoRA updates of Whisper's three attention groups."""

import math
import re


GROUPS = ("encoder_self", "decoder_self", "decoder_cross")
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "out_proj")
GROUP_PATHS = {
    ("encoder", "self_attn"): "encoder_self",
    ("decoder", "self_attn"): "decoder_self",
    ("decoder", "encoder_attn"): "decoder_cross",
}
PROJECTION_PATH = re.compile(
    r"(?:^|\.)(encoder|decoder)\.layers\.(\d+)\.(self_attn|encoder_attn)\.(q_proj|k_proj|v_proj|out_proj)$"
)


class AttentionGates:
    """Store native PEFT scales so that repeated gate settings are independent."""

    def __init__(self, model):
        active = model.active_adapters
        if len(active) != 1:
            raise ValueError("Attention gating requires one active adapter")
        adapter = self.adapter = active[0]
        config = model.peft_config[adapter]
        if (config.peft_type != "LORA" or config.bias != "none" or config.modules_to_save
                or getattr(config, "use_dora", False) or getattr(config, "lora_bias", False)):
            raise ValueError("Attention gating requires a plain bias-free LoRA adapter")
        if getattr(config, "target_parameters", None):
            raise ValueError("Direct parameter adapters are unsupported for this attention experiment")
        self.groups = {name: [] for name in GROUPS}
        found = set()
        for path, layer in model.named_modules():
            if not hasattr(layer, "lora_A") or adapter not in layer.scaling:
                continue
            match = PROJECTION_PATH.search(path)
            group = GROUP_PATHS.get((match[1], match[3])) if match else None
            if group is None:
                raise ValueError(f"Adapter has a projection outside the three attention groups: {path}")
            key = (group, int(match[2]), match[4])
            if key in found or layer.merged or layer.disable_adapters:
                raise ValueError(f"Unexpected duplicated, merged or disabled LoRA projection: {path}")
            found.add(key)
            self.groups[group].append((path, layer, layer.scaling[adapter]))
        stack = model.config
        expected = {
            (group, i, projection)
            for group, count in zip(GROUPS, (stack.encoder_layers, stack.decoder_layers, stack.decoder_layers))
            for i in range(count) for projection in PROJECTIONS
        }
        if expected != found:
            raise ValueError(f"Incomplete joint attention checkpoint: missing={sorted(expected - found)}, extra={sorted(found - expected)}")

    def apply(self, scales):
        if len(scales) != len(GROUPS) or not all(math.isfinite(s) for s in scales):
            raise ValueError("Specify three finite attention scales")
        for group, gate in zip(GROUPS, scales):
            for _, layer, native_scale in self.groups[group]:
                layer.scaling[self.adapter] = native_scale * gate

    def audit(self):
        audit = {}
        for group, entries in self.groups.items():
            squared_norm = 0.0
            params = 0
            for _, layer, native_scale in entries:
                a = layer.lora_A[self.adapter].weight.detach().float()
                b = layer.lora_B[self.adapter].weight.detach().float()
                # ||B A||_F^2 = trace((B^T B)(A A^T)).
                squared_norm += float(((b.T @ b) * (a @ a.T)).sum().item()) * native_scale ** 2
                params += a.numel() + b.numel()
            if not math.isfinite(squared_norm) or squared_norm <= 0:
                raise ValueError(f"{group} has no measurable finite LoRA update; verify the selected step")
            audit[group] = {
                "projection_count": len(entries), "parameter_count": params,
                "native_delta_frobenius_norm": math.sqrt(squared_norm),
                "paths": [path for path, _, _ in entries],
            }
        return audit


def check_logit_activity(model, gates, logits):
    """Compare outputs at identical token positions for native, gated and disabled PEFT."""
    def distance(left, right):
        value = (left.float() - right.float()).abs().max().item()
        if not math.isfinite(value):
            raise ValueError("Non-finite attention-gate verification logits")
        return value

    with model.disable_adapter():
        base = logits()
        base_noise = distance(base, logits())
    native = logits()
    native_noise = distance(native, logits())
    tolerance = max(base_noise, native_noise)
    gates.apply((0, 0, 0))
    zero_difference = distance(base, logits())
    gates.apply((1, 1, 1))
    one_difference = distance(native, logits())
    if max(zero_difference, one_difference) > tolerance:
        raise ValueError(f"Gate parity failed: zero={zero_difference}, one={one_difference}, noise={tolerance}")
    deltas = {}
    for index, group in enumerate(GROUPS):
        scales = [1, 1, 1]
        scales[index] = 0
        gates.apply(scales)
        deltas[group] = distance(native, logits())
        if deltas[group] <= tolerance:
            raise ValueError(f"No detectable logit change from ablating {group} (noise {tolerance})")
    gates.apply((1, 1, 1))
    return {
        "repeat_noise_max_abs": tolerance, "zero_vs_disabled_max_abs": zero_difference,
        "ones_vs_native_max_abs": one_difference, "ablation_max_abs": deltas,
    }
