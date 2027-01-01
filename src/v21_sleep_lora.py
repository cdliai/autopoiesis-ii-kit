#!/usr/bin/env python3
"""
Project AUTOPOIESIS II — v2.1 Real Generative Sleep Consolidation (`GenerativeSleepLoRA`).

Pure PyTorch (ZERO mandatory `transformers` imports).
Attaches lightweight rank-8 LoRA forward hooks to:
  - `self_attn.q_proj`
  - `self_attn.v_proj`
  - `self_attn.o_proj`
  - `mlp.down_proj`
across layers 14..30 (17 layers x 4 modules = 68 adapters) of frozen `CDLI-Abliterated-Instruct-Organ`.

Guarantees:
  - `B_sleep == 0` at birth -> EXACT 0.0 forward diff!
  - Base cortex weights remain 100% untouched (`base_diff == 0.0`)!
  - Only `GenerativeSleepLoRA` parameters receive gradients during `consolidate_generative(...)`.
  - Per-layer Frobenius norm clamping on effective delta weights `||B A * scale||_F`.
  - Weighted generative token-level NLL strictly on `<|inner|> + <|speak|> + <|yield|>`
    assistant-free tokens (`labels = -100` on `<|other|>` prompt), plus optional mild KL anchor
    toward `enabled=False` base logits.
  - Caller wipes all waking episode text immediately after sleep.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

TARGET_MODULE_PATHS: Tuple[Tuple[str, str], ...] = (
    ("self_attn", "q_proj"),
    ("self_attn", "v_proj"),
    ("self_attn", "o_proj"),
    ("mlp", "down_proj"),
)

OUTPUT_MARKERS: Tuple[str, ...] = ("<|inner|>", "<|speak|>", "<|yield|>")


@dataclass(frozen=True)
class SleepLoRAConfig:
    start_layer: int = 14
    end_layer: int = 30  # inclusive -> 17 layers
    rank: int = 8
    alpha: float = 16.0
    a_init_std: float = 0.02
    max_fro_per_layer: float = 0.50

    @property
    def target_layers(self) -> Tuple[int, ...]:
        return tuple(range(self.start_layer, self.end_layer + 1))

    @property
    def num_layers(self) -> int:
        return self.end_layer - self.start_layer + 1


class LoRAHookAdapter(nn.Module):
    """Lightweight rank-r LoRA residual: delta = scale * (x @ A^T) @ B^T, B == 0 at birth."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: float = 16.0,
        a_init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.scale = float(alpha) / float(max(1, self.rank))
        self.a_init_std = float(a_init_std)
        self.A_sleep = nn.Parameter(torch.randn(self.rank, self.in_features, dtype=torch.float32) * self.a_init_std)
        self.B_sleep = nn.Parameter(torch.zeros(self.out_features, self.rank, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_a = x.to(device=self.A_sleep.device, dtype=self.A_sleep.dtype)
        return F.linear(F.linear(x_a, self.A_sleep), self.B_sleep) * self.scale

    def delta_weight(self) -> torch.Tensor:
        return torch.matmul(self.B_sleep, self.A_sleep) * self.scale

    def delta_fro_sq(self) -> float:
        dw = self.delta_weight().detach().float()
        return float(torch.sum(dw * dw).item())

    def delta_fro_norm(self) -> float:
        return math.sqrt(self.delta_fro_sq())

    @torch.no_grad()
    def reset(self) -> None:
        """Restore clean birth identity (B_sleep == 0 -> exact 0.0 diff)."""
        self.B_sleep.zero_()


def _resolve_target_module(layer: nn.Module, parent_name: str, child_name: str) -> nn.Linear:
    parent = getattr(layer, parent_name)
    mod = getattr(parent, child_name)
    return mod


def _adapter_key(layer_idx: int, parent_name: str, child_name: str) -> str:
    return f"L{layer_idx}_{parent_name}_{child_name}"


class GenerativeSleepLoRA(nn.Module):
    """
    Hook-based rank-8 plastic sleep LoRA across layers 14..30 of frozen Qwen3-like cortex.
    """

    def __init__(
        self,
        cfg: SleepLoRAConfig = SleepLoRAConfig(),
        module_dims: Optional[Mapping[str, Tuple[int, int]]] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.adapters = nn.ModuleDict()
        self.enabled: bool = True
        self._handles: List[torch.utils.hooks.RemovableHandle] = []

        if module_dims is not None:
            for layer_idx in cfg.target_layers:
                for parent_name, child_name in TARGET_MODULE_PATHS:
                    key = _adapter_key(layer_idx, parent_name, child_name)
                    if key in module_dims:
                        in_f, out_f = module_dims[key]
                    elif f"{parent_name}.{child_name}" in module_dims:
                        in_f, out_f = module_dims[f"{parent_name}.{child_name}"]
                    elif child_name in module_dims:
                        in_f, out_f = module_dims[child_name]
                    else:
                        raise KeyError(f"Missing dims for adapter {key}")
                    self.adapters[key] = LoRAHookAdapter(
                        in_features=in_f,
                        out_features=out_f,
                        rank=cfg.rank,
                        alpha=cfg.alpha,
                        a_init_std=cfg.a_init_std,
                    )

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        cfg: SleepLoRAConfig = SleepLoRAConfig(),
        device: Optional[Union[str, torch.device]] = None,
    ) -> "GenerativeSleepLoRA":
        inst = cls(cfg=cfg)
        inst._init_adapters_from_model(model, device=device)
        return inst

    def _init_adapters_from_model(
        self,
        model: nn.Module,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        layers = model.model.layers
        cfg = self.cfg
        for layer_idx in cfg.target_layers:
            if layer_idx >= len(layers):
                raise IndexError(f"Model has {len(layers)} layers, cannot attach sleep LoRA to layer {layer_idx}")
            layer = layers[layer_idx]
            for parent_name, child_name in TARGET_MODULE_PATHS:
                key = _adapter_key(layer_idx, parent_name, child_name)
                if key in self.adapters:
                    continue
                mod = _resolve_target_module(layer, parent_name, child_name)
                if not hasattr(mod, "in_features") or not hasattr(mod, "out_features"):
                    raise TypeError(f"Target module L{layer_idx}.{parent_name}.{child_name} must expose in/out_features")
                dev = device if device is not None else mod.weight.device
                ad = LoRAHookAdapter(
                    in_features=mod.in_features,
                    out_features=mod.out_features,
                    rank=cfg.rank,
                    alpha=cfg.alpha,
                    a_init_std=cfg.a_init_std,
                ).to(device=dev, dtype=torch.float32)
                self.adapters[key] = ad

    def _make_hook(self, key: str):
        def _hook(_mod: nn.Module, inputs: Tuple[torch.Tensor, ...], output: torch.Tensor) -> torch.Tensor:
            if not self.enabled:
                return output
            ad = self.adapters[key]
            x = inputs[0]
            delta = ad(x).to(device=output.device, dtype=output.dtype)
            return output + delta

        return _hook

    def attach(self, model: nn.Module) -> "GenerativeSleepLoRA":
        """Register forward hooks on layers 14..30 (`q_proj`, `v_proj`, `o_proj`, `down_proj`)."""
        self.detach()
        if len(self.adapters) == 0:
            self._init_adapters_from_model(model)
        layers = model.model.layers
        for layer_idx in self.cfg.target_layers:
            layer = layers[layer_idx]
            for parent_name, child_name in TARGET_MODULE_PATHS:
                key = _adapter_key(layer_idx, parent_name, child_name)
                mod = _resolve_target_module(layer, parent_name, child_name)
                handle = mod.register_forward_hook(self._make_hook(key))
                self._handles.append(handle)
        return self

    def detach(self) -> None:
        """Remove all registered forward hooks cleanly."""
        for h in self._handles:
            h.remove()
        self._handles.clear()

    @contextmanager
    def attached(self, model: nn.Module) -> Iterator["GenerativeSleepLoRA"]:
        """Context manager attaching hooks with guaranteed teardown."""
        self.attach(model)
        try:
            yield self
        finally:
            self.detach()

    def remaining_hooks(self) -> int:
        return len(self._handles)

    @torch.no_grad()
    def reset(self) -> None:
        """Clean birth identity: zero all `B_sleep` matrices -> exact 0.0 forward diff."""
        for ad in self.adapters.values():
            ad.reset()

    def state_dict_sleep(self) -> Dict[str, torch.Tensor]:
        """Export pure float32 CPU state dict of sleep LoRA tensors only."""
        return {k: v.detach().cpu().float().contiguous().clone() for k, v in self.adapters.state_dict().items()}

    def load_state_sleep(self, sd: Mapping[str, torch.Tensor]) -> None:
        """Load sleep LoRA tensors from `state_dict_sleep()`."""
        self.adapters.load_state_dict(sd, strict=True)

    def per_layer_delta_fro_norms(self) -> Dict[int, float]:
        out: Dict[int, float] = {}
        for layer_idx in self.cfg.target_layers:
            sq = 0.0
            for parent_name, child_name in TARGET_MODULE_PATHS:
                key = _adapter_key(layer_idx, parent_name, child_name)
                if key in self.adapters:
                    sq += self.adapters[key].delta_fro_sq()
            out[layer_idx] = math.sqrt(sq)
        return out

    def effective_delta_fro_norm(self) -> float:
        """Total Frobenius norm across all hooked adapters: sqrt(sum ||B A * scale||_F^2)."""
        sq = sum(ad.delta_fro_sq() for ad in self.adapters.values())
        return math.sqrt(sq)

    @torch.no_grad()
    def clamp_deltas(self, max_fro_per_layer: Optional[float] = None) -> Dict[str, float]:
        """Clamp combined Frobenius norm of each layer's effective delta weights <= cap."""
        cap = float(self.cfg.max_fro_per_layer if max_fro_per_layer is None else max_fro_per_layer)
        clamped_layers = 0
        for layer_idx in self.cfg.target_layers:
            layer_ads = []
            sq = 0.0
            for parent_name, child_name in TARGET_MODULE_PATHS:
                key = _adapter_key(layer_idx, parent_name, child_name)
                if key in self.adapters:
                    ad = self.adapters[key]
                    layer_ads.append(ad)
                    sq += ad.delta_fro_sq()
            norm = math.sqrt(sq)
            if norm > cap and norm > 1e-12:
                ratio = cap / norm
                for ad in layer_ads:
                    ad.B_sleep.mul_(ratio)
                clamped_layers += 1
        return {
            "delta_fro_norm": self.effective_delta_fro_norm(),
            "clamped_layers": float(clamped_layers),
        }

    def parameter_summary(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.adapters.parameters())
        return {
            "total_params": int(total),
            "num_adapters": int(len(self.adapters)),
            "num_layers": int(self.cfg.num_layers),
            "rank": int(self.cfg.rank),
        }

    # ------------------------------------------------------------------
    # Real generative sleep consolidation (assistant-free trajectories)
    # ------------------------------------------------------------------
    @staticmethod
    def _split_trajectory_text(text: str) -> Tuple[str, str]:
        """Split `<|other|> ... <|inner|> ...` into (prompt, response) strictly at first output marker."""
        best_idx = -1
        for marker in OUTPUT_MARKERS:
            idx = text.find(marker)
            if idx != -1 and (best_idx == -1 or idx < best_idx):
                best_idx = idx
        if best_idx <= 0:
            # Fallback: mask first half if marker not found
            half = max(1, len(text) // 2)
            return text[:half], text[half:]
        return text[:best_idx], text[best_idx:]

    def _prepare_episode(
        self,
        ep: Mapping[str, Any],
        tokenizer: Any,
        max_seq_len: int,
        device: torch.device,
    ) -> Optional[Dict[str, Any]]:
        if "input_ids" in ep and "labels" in ep:
            ids_t = torch.as_tensor(ep["input_ids"], dtype=torch.long).flatten()[:max_seq_len]
            lbl_t = torch.as_tensor(ep["labels"], dtype=torch.long).flatten()[:max_seq_len]
            if ids_t.numel() < 2 or int((lbl_t[1:] != -100).sum().item()) == 0:
                return None
            raw_w = float(ep.get("weight", abs(float(ep.get("v_som", 0.0))) + float(ep.get("eps_norm", 0.5))))
            return {
                "input_ids": ids_t.unsqueeze(0).to(device),
                "labels": lbl_t.unsqueeze(0).to(device),
                "weight": max(0.05, raw_w),
            }

        if "prompt" in ep and "response" in ep:
            prompt_str = str(ep["prompt"])
            resp_str = str(ep["response"])
        elif "text" in ep:
            prompt_str, resp_str = self._split_trajectory_text(str(ep["text"]))
        else:
            raise KeyError("Episode must provide ('input_ids','labels'), ('prompt','response'), or 'text'")

        prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        resp_ids = tokenizer.encode(resp_str, add_special_tokens=False)
        if not resp_ids:
            return None

        # Truncate prompt first if needed so output trajectory tokens are preserved
        if len(prompt_ids) + len(resp_ids) > max_seq_len:
            keep_resp = min(len(resp_ids), max(16, max_seq_len - 16))
            keep_prompt = max(1, max_seq_len - keep_resp)
            prompt_ids = prompt_ids[-keep_prompt:]
            resp_ids = resp_ids[:keep_resp]

        full_ids = prompt_ids + resp_ids
        labels = [-100] * len(prompt_ids) + resp_ids
        if len(full_ids) < 2 or sum(1 for x in labels[1:] if x != -100) == 0:
            return None

        if "weight" in ep:
            raw_w = float(ep["weight"])
        else:
            eps_val = float(ep.get("eps_norm", 0.5))
            v_val = abs(float(ep.get("v_som", 0.0)))
            raw_w = eps_val + v_val

        return {
            "input_ids": torch.tensor([full_ids], dtype=torch.long, device=device),
            "labels": torch.tensor([labels], dtype=torch.long, device=device),
            "weight": max(0.05, raw_w),
        }

    def _base_weight_checksum(self, model: nn.Module) -> float:
        """Fast scalar checksum of base weights across hooked layers to verify strict immutability."""
        total = 0.0
        layers = model.model.layers
        with torch.no_grad():
            for layer_idx in self.cfg.target_layers:
                layer = layers[layer_idx]
                for parent_name, child_name in TARGET_MODULE_PATHS:
                    mod = _resolve_target_module(layer, parent_name, child_name)
                    w = mod.weight.detach()
                    total += float(w.float().abs().sum().item())
        return total

    def consolidate_generative(
        self,
        model: nn.Module,
        tokenizer: Any,
        episodes: Sequence[Mapping[str, Any]],
        steps: int = 30,
        lr: float = 2e-4,
        kl_beta: float = 0.05,
        max_seq_len: int = 192,
        weight_decay: float = 0.01,
        max_fro_per_layer: Optional[float] = None,
        grad_clip: float = 1.0,
        early_stop_kl: Optional[float] = None,
        early_stop_nll: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Offline generative sleep consolidation:
          - Optimizes ONLY `GenerativeSleepLoRA` parameters (base cortex weights 100% frozen).
          - Computes salience-weighted generative token NLL strictly on output tokens
            (`<|inner|> + <|speak|> + <|yield|>`; `labels = -100` on `<|other|>` prompt).
          - Adds optional mild KL anchor toward `enabled=False` base logits.
          - Applies L2 weight decay and per-layer Frobenius delta clamping.

        Note: Caller is responsible for wiping all waking text immediately after sleep.
        """
        if len(self._handles) == 0:
            self.attach(model)

        cap = self.cfg.max_fro_per_layer if max_fro_per_layer is None else float(max_fro_per_layer)
        first_param = next(model.parameters())
        model_device = first_param.device

        # Strictly freeze base model; keep only sleep LoRA trainable
        saved_req_grad = {id(p): p.requires_grad for p in model.parameters()}
        for p in model.parameters():
            p.requires_grad_(False)
        for p in self.adapters.parameters():
            p.requires_grad_(True)

        was_training = model.training
        model.eval()  # deterministic dropout-free consolidation

        # Snapshot base checksum before sleep
        base_chk_before = self._base_weight_checksum(model)

        prepared: List[Dict[str, Any]] = []
        for ep in episodes:
            item = self._prepare_episode(ep, tokenizer, max_seq_len=max_seq_len, device=model_device)
            if item is not None:
                prepared.append(item)

        if not prepared or steps <= 0:
            base_diff = abs(self._base_weight_checksum(model) - base_chk_before)
            if was_training:
                model.train()
            for p in model.parameters():
                p.requires_grad_(saved_req_grad[id(p)])
            return {
                "loss_start": 0.0,
                "loss_end": 0.0,
                "nll_start": 0.0,
                "nll_end": 0.0,
                "kl_end": 0.0,
                "steps": 0,
                "steps_run": 0,
                "early_stop_reason": None,
                "episodes_used": len(prepared),
                "delta_fro_norm": self.effective_delta_fro_norm(),
                "base_diff": float(base_diff),
            }

        w_sum = sum(item["weight"] for item in prepared)
        for item in prepared:
            item["norm_weight"] = item["weight"] / max(1e-8, w_sum)

        # Precompute reference base log-probs ONLY on active output tokens when kl_beta > 0
        # Guard memory: cache only if total active_tokens * vocab_size is modest
        ref_cache: List[Optional[torch.Tensor]] = [None] * len(prepared)
        if kl_beta > 0.0:
            prev_enabled = self.enabled
            self.enabled = False
            est_elems = 0
            with torch.no_grad():
                for i, item in enumerate(prepared):
                    out = model(input_ids=item["input_ids"])
                    logits = out.logits[:, :-1, :]
                    shift_labels = item["labels"][:, 1:]
                    mask = shift_labels != -100
                    act_logits = logits[mask].float()
                    est_elems += int(act_logits.numel())
                    if est_elems <= 40_000_000:
                        ref_cache[i] = F.log_softmax(act_logits, dim=-1).to(dtype=torch.bfloat16, device="cpu")
                    else:
                        ref_cache[i] = None
            self.enabled = prev_enabled

        opt = torch.optim.AdamW(self.adapters.parameters(), lr=float(lr), weight_decay=float(weight_decay))
        loss_start = 0.0
        loss_end = 0.0
        nll_start = 0.0
        nll_end = 0.0
        kl_end = 0.0
        steps_run = 0
        early_stop_reason: Optional[str] = None

        try:
            for s in range(int(steps)):
                opt.zero_grad(set_to_none=True)
                step_loss_val = 0.0
                step_nll_val = 0.0
                step_kl_val = 0.0

                for i, item in enumerate(prepared):
                    nw = item["norm_weight"]
                    inp = item["input_ids"]
                    shift_labels = item["labels"][:, 1:]
                    mask = shift_labels != -100

                    self.enabled = True
                    out = model(input_ids=inp)
                    shift_logits = out.logits[:, :-1, :]
                    act_logits = shift_logits[mask].float()
                    act_targets = shift_labels[mask]

                    nll = F.cross_entropy(act_logits, act_targets, reduction="mean")
                    kl = nll.new_tensor(0.0)
                    if kl_beta > 0.0:
                        if ref_cache[i] is not None:
                            ref_logp = ref_cache[i].to(device=act_logits.device, dtype=torch.float32)
                        else:
                            with torch.no_grad():
                                self.enabled = False
                                ref_out = model(input_ids=inp)
                                ref_act = ref_out.logits[:, :-1, :][mask].float()
                                ref_logp = F.log_softmax(ref_act, dim=-1)
                            self.enabled = True
                        cur_logp = F.log_softmax(act_logits, dim=-1)
                        kl = F.kl_div(cur_logp, ref_logp, log_target=True, reduction="batchmean")

                    ep_loss = (nll + float(kl_beta) * kl) * nw
                    ep_loss.backward()

                    step_loss_val += float(ep_loss.detach().item())
                    step_nll_val += float(nll.detach().item()) * nw
                    step_kl_val += float(kl.detach().item()) * nw

                torch.nn.utils.clip_grad_norm_(self.adapters.parameters(), float(grad_clip))
                opt.step()
                self.clamp_deltas(max_fro_per_layer=cap)

                if s == 0:
                    loss_start = step_loss_val
                    nll_start = step_nll_val
                loss_end = step_loss_val
                nll_end = step_nll_val
                kl_end = step_kl_val
                steps_run += 1

                if early_stop_kl is not None and kl_end >= float(early_stop_kl):
                    early_stop_reason = f"kl_ge_{early_stop_kl}"
                    break
                if early_stop_nll is not None and nll_end <= float(early_stop_nll):
                    early_stop_reason = f"nll_le_{early_stop_nll}"
                    break
        finally:
            self.enabled = True
            if was_training:
                model.train()
            for p in model.parameters():
                p.requires_grad_(saved_req_grad[id(p)])

        base_diff = abs(self._base_weight_checksum(model) - base_chk_before)
        return {
            "loss_start": float(loss_start),
            "loss_end": float(loss_end),
            "nll_start": float(nll_start),
            "nll_end": float(nll_end),
            "kl_end": float(kl_end),
            "steps": int(steps_run),
            "steps_run": int(steps_run),
            "early_stop_reason": early_stop_reason,
            "episodes_used": int(len(prepared)),
            "delta_fro_norm": float(self.effective_delta_fro_norm()),
            "base_diff": float(base_diff),
        }
