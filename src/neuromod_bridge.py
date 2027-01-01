#!/usr/bin/env python3
"""
Project AUTOPOIESIS II — Organ 3: Silicon Neuromodulation Bridge (Pure PyTorch).

Exact cortical targets from SPEC.md v1.0 (Qwen/Qwen3-4B-Base):
  - d_cortex = 2560
  - target_layers = 14..30 inclusive (17 transformer layers)
  - h_dim = 16 -> u_h (256) -> per-layer z_l (32) -> [d_gamma (2560), d_beta (2560)]
    for BOTH `input_layernorm` AND `post_attention_layernorm`.
  - Attention logit gain on `layer.self_attn.q_norm`:
      tau_l = 0.85 + 0.35 * sigmoid(raw_tau_l - ln(4/3))
    where ln(4/3) = 0.2876820724517809 gives tau_l == 1.0 EXACTLY at raw_tau_l == 0.
  - Smooth C^inf hard caps:
      d_gamma = 0.15 * tanh(raw_g)
      d_beta  = 0.15 * tanh(raw_b) * sigma_l
    with sigma_l = y.detach().pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-4).
  - Rank-4 plastic sleep adapter (A_sleep, B_sleep) on (h_t -> u_h) and per-layer
    (u_h -> z_l) projections: B_sleep strictly zero-initialized, frozen during waking
    (`set_sleep_mode(False)`), trainable ONLY during sleep (`set_sleep_mode(True)`).
  - Output projections strictly zero-initialized -> exact identity (max_abs_diff == 0.0).
  - Clean attach(model) / detach() context manager compatible with sdpa/flash/eager
    and exact KV-cache generation. Supports enabled=False bypass & force_tau_override.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

TAU_ZERO_SHIFT: float = math.log(4.0 / 3.0)  # 0.2876820724517809 -> 0.85 + 0.35 * sigmoid(-shift) == 1.0


@dataclass(frozen=True)
class NeuromodBridgeConfig:
    h_dim: int = 16
    u_dim: int = 256
    z_l_dim: int = 32
    d_cortex: int = 2560
    start_layer: int = 14
    end_layer: int = 30  # inclusive -> 17 layers (14..30)
    film_cap: float = 0.15
    tau_min: float = 0.85
    tau_span: float = 0.35
    sleep_rank: int = 4
    sleep_alpha: float = 1.0
    sigma_eps: float = 1e-4

    @property
    def target_layers(self) -> Tuple[int, ...]:
        return tuple(range(self.start_layer, self.end_layer + 1))

    @property
    def num_layers(self) -> int:
        return self.end_layer - self.start_layer + 1


class Rank4SleepAdapter(nn.Module):
    """Low-rank plastic sleep adapter: delta = scale * (x @ A^T) @ B^T, B=0 at birth."""

    def __init__(self, in_dim: int, out_dim: int, rank: int = 4, alpha: float = 1.0) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.rank = rank
        self.scale = float(alpha) / float(max(1, rank))
        self.A_sleep = nn.Parameter(torch.randn(rank, in_dim) * 0.02)
        self.B_sleep = nn.Parameter(torch.zeros(out_dim, rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(x, self.A_sleep), self.B_sleep) * self.scale

    def delta_weight(self) -> torch.Tensor:
        return torch.matmul(self.B_sleep, self.A_sleep) * self.scale

    def delta_norm(self) -> float:
        return float(torch.linalg.norm(self.delta_weight(), ord="fro").detach().item())

    @torch.no_grad()
    def clamp_delta_norm(self, max_norm: float) -> float:
        """Clamp Frobenius norm of effective delta matrix by rescaling B_sleep."""
        dw = self.delta_weight()
        n = float(torch.linalg.norm(dw, ord="fro").item())
        if n > max_norm and n > 1e-12:
            self.B_sleep.mul_(float(max_norm) / n)
            return float(max_norm)
        return n


class NeuromodBridge(nn.Module):
    """
    Organ 3: Factorized RMSNorm FiLM + q_norm Attention Logit Gain bridge
    hooking Qwen3 layers 14..30.
    """

    def __init__(self, cfg: NeuromodBridgeConfig = NeuromodBridgeConfig()) -> None:
        super().__init__()
        self.cfg = cfg
        n_l = cfg.num_layers

        # Shared hormone bottleneck: h_t (16) -> u_h (256)
        self.h_to_u = nn.Linear(cfg.h_dim, cfg.u_dim)
        self.h_to_u_sleep = Rank4SleepAdapter(cfg.h_dim, cfg.u_dim, rank=cfg.sleep_rank, alpha=cfg.sleep_alpha)

        # Per-layer bottlenecks: u_h (256) -> z_l (32)
        self.u_to_z = nn.ModuleList([nn.Linear(cfg.u_dim, cfg.z_l_dim) for _ in range(n_l)])
        self.u_to_z_sleep = nn.ModuleList(
            [Rank4SleepAdapter(cfg.u_dim, cfg.z_l_dim, rank=cfg.sleep_rank, alpha=cfg.sleep_alpha) for _ in range(n_l)]
        )

        # Per-layer FiLM heads for input_layernorm and post_attention_layernorm: z_l (32) -> 2 * d_cortex
        self.film_in = nn.ModuleList([nn.Linear(cfg.z_l_dim, 2 * cfg.d_cortex) for _ in range(n_l)])
        self.film_post = nn.ModuleList([nn.Linear(cfg.z_l_dim, 2 * cfg.d_cortex) for _ in range(n_l)])

        # Per-layer attention logit gain head: z_l (32) -> 1
        self.tau_head = nn.ModuleList([nn.Linear(cfg.z_l_dim, 1) for _ in range(n_l)])

        # Strict zero-initialization on all output projections -> EXACT identity at birth
        for m in self.film_in:
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        for m in self.film_post:
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        for m in self.tau_head:
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

        # Runtime hook state
        self.enabled: bool = True
        self.sleep_mode: bool = False
        self.force_tau_override: Optional[float] = None
        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._cached_params: Dict[int, Dict[str, torch.Tensor]] = {}
        self._layer_map: Dict[int, int] = {layer_idx: i for i, layer_idx in enumerate(cfg.target_layers)}

        # Default to waking mode: sleep adapters frozen
        self.set_sleep_mode(False)

    def set_sleep_mode(self, active: bool) -> None:
        """
        When active=False (waking): freeze rank-4 sleep adapters.
        When active=True  (sleep):  freeze ALL base bridge params, train ONLY rank-4 sleep adapters!
        """
        self.sleep_mode = bool(active)
        if active:
            for p in self.parameters():
                p.requires_grad_(False)
            for p in self.sleep_parameters():
                p.requires_grad_(True)
        else:
            for p in self.parameters():
                p.requires_grad_(True)
            for p in self.sleep_parameters():
                p.requires_grad_(False)

    def sleep_parameters(self) -> Iterator[nn.Parameter]:
        """Yield ONLY rank-4 sleep adapter parameters."""
        yield from self.h_to_u_sleep.parameters()
        for ad in self.u_to_z_sleep:
            yield from ad.parameters()

    def base_parameters(self) -> Iterator[nn.Parameter]:
        """Yield ONLY base bridge parameters (excluding sleep adapters)."""
        sleep_ids = {id(p) for p in self.sleep_parameters()}
        for p in self.parameters():
            if id(p) not in sleep_ids:
                yield p

    def sleep_adapter_l2_norm(self) -> float:
        """Total Frobenius norm across all rank-4 effective delta weights."""
        s = self.h_to_u_sleep.delta_norm() ** 2
        for ad in self.u_to_z_sleep:
            s += ad.delta_norm() ** 2
        return math.sqrt(s)

    def sleep_adapter_param_l2(self) -> float:
        """Total L2 norm of trainable sleep adapter tensors (A and B)."""
        s = 0.0
        for p in self.sleep_parameters():
            s += float(torch.sum(p.detach().float() ** 2).item())
        return math.sqrt(s)

    @torch.no_grad()
    def clamp_sleep_adapters(self, max_norm: float = 0.25) -> float:
        """Enforce boundedness on effective delta weights across all sleep adapters."""
        total_sq = 0.0
        per_cap = float(max_norm)
        total_sq += self.h_to_u_sleep.clamp_delta_norm(per_cap) ** 2
        for ad in self.u_to_z_sleep:
            total_sq += ad.clamp_delta_norm(per_cap) ** 2
        return math.sqrt(total_sq)

    def compute_tau(self, raw_tau: torch.Tensor) -> torch.Tensor:
        """
        tau_l = 0.85 + 0.35 * sigmoid(raw_tau_l - ln(4/3))
        Exact 1.0 when raw_tau_l == 0.
        """
        cfg = self.cfg
        # Compute in float32 for exact identity stability before returning
        raw_f = raw_tau.float()
        tau = cfg.tau_min + cfg.tau_span * torch.sigmoid(raw_f - TAU_ZERO_SHIFT)
        return tau.to(raw_tau.dtype)

    def compute_layer_params(self, h_t: torch.Tensor) -> Dict[int, Dict[str, torch.Tensor]]:
        """
        Differentiable computation of per-layer FiLM and attention gain parameters from h_t.
        Supports 1D [16] or batched [B, 16] hormone vectors.
        """
        cfg = self.cfg
        ref_param = self.h_to_u.weight
        h = h_t.to(device=ref_param.device, dtype=ref_param.dtype)
        squeeze_batch = h.ndim == 1
        if squeeze_batch:
            h = h.unsqueeze(0)

        u_h = F.silu(self.h_to_u(h) + self.h_to_u_sleep(h))
        out: Dict[int, Dict[str, torch.Tensor]] = {}
        for i, layer_idx in enumerate(cfg.target_layers):
            z_l = F.silu(self.u_to_z[i](u_h) + self.u_to_z_sleep[i](u_h))

            raw_in = self.film_in[i](z_l)
            raw_g_in, raw_b_in = torch.chunk(raw_in, 2, dim=-1)
            d_g_in = cfg.film_cap * torch.tanh(raw_g_in)
            d_b_in_norm = cfg.film_cap * torch.tanh(raw_b_in)

            raw_post = self.film_post[i](z_l)
            raw_g_post, raw_b_post = torch.chunk(raw_post, 2, dim=-1)
            d_g_post = cfg.film_cap * torch.tanh(raw_g_post)
            d_b_post_norm = cfg.film_cap * torch.tanh(raw_b_post)

            raw_tau = self.tau_head[i](z_l)
            tau_l = self.compute_tau(raw_tau)

            if squeeze_batch:
                out[layer_idx] = {
                    "d_gamma_in": d_g_in.squeeze(0),
                    "d_beta_in": d_b_in_norm.squeeze(0),
                    "d_gamma_post": d_g_post.squeeze(0),
                    "d_beta_post": d_b_post_norm.squeeze(0),
                    "raw_tau": raw_tau.squeeze(0),
                    "tau": tau_l.squeeze(0),
                }
            else:
                out[layer_idx] = {
                    "d_gamma_in": d_g_in,
                    "d_beta_in": d_b_in_norm,
                    "d_gamma_post": d_g_post,
                    "d_beta_post": d_b_post_norm,
                    "raw_tau": raw_tau,
                    "tau": tau_l,
                }
        return out

    @torch.no_grad()
    def set_hormone(self, h_t: Optional[torch.Tensor]) -> None:
        """Precompute and cache per-layer FiLM & tau modulation for fast forward hooks."""
        if h_t is None:
            self._cached_params = {}
            return
        self._cached_params = self.compute_layer_params(h_t)

    def clear_hormone(self) -> None:
        self._cached_params = {}

    def _apply_film(
        self,
        y: torch.Tensor,
        d_gamma: torch.Tensor,
        d_beta_norm: torch.Tensor,
    ) -> torch.Tensor:
        """Apply y * (1 + d_gamma) + d_beta_norm * sigma_l with exact zero identity."""
        dg = d_gamma.to(device=y.device, dtype=y.dtype)
        dbn = d_beta_norm.to(device=y.device, dtype=y.dtype)
        # Reshape for broadcasting over [B, S, D] or [S, D]
        while dg.ndim < y.ndim:
            dg = dg.unsqueeze(-2)
            dbn = dbn.unsqueeze(-2)
        sigma_l = y.detach().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=self.cfg.sigma_eps)
        d_beta = dbn * sigma_l
        return y * (1.0 + dg) + d_beta

    def _make_norm_hook(self, layer_idx: int, slot: str):
        g_key = "d_gamma_in" if slot == "in" else "d_gamma_post"
        b_key = "d_beta_in" if slot == "in" else "d_beta_post"

        def _hook(_module: nn.Module, _inputs: Tuple[torch.Tensor, ...], output: torch.Tensor) -> torch.Tensor:
            if not self.enabled:
                return output
            params = self._cached_params.get(layer_idx)
            if params is None:
                return output
            return self._apply_film(output, params[g_key], params[b_key])

        return _hook

    def _make_qnorm_hook(self, layer_idx: int):
        def _hook(_module: nn.Module, _inputs: Tuple[torch.Tensor, ...], output: torch.Tensor) -> torch.Tensor:
            if not self.enabled:
                return output
            if self.force_tau_override is not None:
                tau_val = float(self.force_tau_override)
                if tau_val == 1.0:
                    return output
                return output * tau_val
            params = self._cached_params.get(layer_idx)
            if params is None:
                return output
            tau = params["tau"].to(device=output.device, dtype=output.dtype)
            while tau.ndim < output.ndim:
                tau = tau.unsqueeze(-1)
            return output * tau

        return _hook

    def remaining_hooks(self) -> int:
        return len(self._handles)

    def _attach_handles(self, model: nn.Module) -> None:
        self.detach()
        layers = model.model.layers
        for layer_idx in self.cfg.target_layers:
            layer = layers[layer_idx]
            h_in = layer.input_layernorm.register_forward_hook(self._make_norm_hook(layer_idx, "in"))
            h_post = layer.post_attention_layernorm.register_forward_hook(self._make_norm_hook(layer_idx, "post"))
            h_q = layer.self_attn.q_norm.register_forward_hook(self._make_qnorm_hook(layer_idx))
            self._handles.extend([h_in, h_post, h_q])

    def detach(self) -> None:
        """Remove all registered forward hooks cleanly."""
        for h in self._handles:
            h.remove()
        self._handles.clear()

    @contextmanager
    def attach(self, model: nn.Module) -> Iterator["NeuromodBridge"]:
        """Context manager attaching FiLM and q_norm hooks with guaranteed clean teardown."""
        self._attach_handles(model)
        try:
            yield self
        finally:
            self.detach()

    def parameter_summary(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        sleep_p = sum(p.numel() for p in self.sleep_parameters())
        return {
            "total_params": int(total),
            "base_params": int(total - sleep_p),
            "sleep_adapter_params": int(sleep_p),
            "num_modulated_layers": int(self.cfg.num_layers),
        }
