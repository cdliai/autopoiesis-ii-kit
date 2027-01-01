#!/usr/bin/env python3
"""
Project AUTOPOIESIS II — Organ 2: Hippocampal Trivalent Somatic Bank (Pure PyTorch).

ZERO TEXT STRINGS. ~2.07 MiB fp32 (N=512, d_e=1024, d_z=32).

Buffers:
  - K_M [512, 1024]  : L2-normalized semantic keys (non-textual)
  - V_M [512, 32]    : somatic state deltas / traces
  - w_M [512]        : salience / trace weight (>= 0)
  - c_M [512]        : consolidation strength in [0, 1]
  - v_M [512]        : trivalent differential valence in [-1, +1]

Trivalent classification (Karagoz 2024, tau_v = 0.20):
  - v >  +tau_v -> +1 (X  : Attraction)
  - |v| <= tau_v ->  0 (~X : Indifference)
  - v <  -tau_v -> -1 (Xbar: Active Opposition)
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from typing import Any, Dict, Tuple, Union

import torch
import torch.nn as nn

BANK_MAGIC = b"SOMBNK01"
BANK_VERSION = 1
_HEADER_FMT = "<8sIIII"


def _l2_normalize_safe(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    n2 = torch.sum(x * x, dim=-1, keepdim=True)
    norm = torch.sqrt(n2 + eps * eps)
    active = (n2 > 1e-12).to(x.dtype)
    return (x / norm) * active


def trivalent_code(valence: float, tau_v: float = 0.20) -> int:
    """Map continuous valence in [-1, +1] to trivalent code {-1, 0, +1}."""
    if valence > tau_v:
        return 1
    if valence < -tau_v:
        return -1
    return 0


@dataclass(frozen=True)
class SomaticBankConfig:
    n_slots: int = 512
    d_e: int = 1024
    d_z: int = 32
    tau_sim: float = 0.45
    beta_m: float = 12.0
    merge_sim: float = 0.82
    tau_v: float = 0.20
    hostility_weight: float = 0.65
    repetition_weight: float = 0.30
    valence_scale: float = 1.25
    max_weight: float = 4.0
    som_decay_unconsolidated: float = 0.96
    som_decay_consolidated: float = 0.99
    som_prune_w: float = 0.05
    som_consolidate_boost: float = 0.35
    sleep_top_k: int = 16
    disable_somatic: bool = False


class SomaticBank(nn.Module):
    """Non-textual N=512 hippocampal trivalent somatic memory bank."""

    def __init__(self, cfg: SomaticBankConfig = SomaticBankConfig()) -> None:
        super().__init__()
        self.cfg = cfg
        self.register_buffer("K_M", torch.zeros((cfg.n_slots, cfg.d_e), dtype=torch.float32))
        self.register_buffer("V_M", torch.zeros((cfg.n_slots, cfg.d_z), dtype=torch.float32))
        self.register_buffer("w_M", torch.zeros((cfg.n_slots,), dtype=torch.float32))
        self.register_buffer("c_M", torch.zeros((cfg.n_slots,), dtype=torch.float32))
        self.register_buffer("v_M", torch.zeros((cfg.n_slots,), dtype=torch.float32))

    def num_bytes(self) -> int:
        return sum(b.numel() * b.element_size() for b in (self.K_M, self.V_M, self.w_M, self.c_M, self.v_M))

    def num_active_slots(self) -> int:
        return int((self.w_M > 1e-4).sum().item())

    def reset(self) -> None:
        """Clean birth W_0 = 0 across all five buffers."""
        self.K_M.zero_()
        self.V_M.zero_()
        self.w_M.zero_()
        self.c_M.zero_()
        self.v_M.zero_()

    @torch.no_grad()
    def recall(self, x_emb: torch.Tensor) -> Tuple[torch.Tensor, float, int, float]:
        """
        Modern Hopfield softmax recall with similarity gate tau_sim and tanh(w_M) weighting.

        Returns:
            (m_som [32], v_som scalar float, tri_code {-1, 0, +1}, max_sim scalar float)
        """
        cfg = self.cfg
        device = self.V_M.device
        dtype = self.V_M.dtype

        if cfg.disable_somatic:
            return torch.zeros((cfg.d_z,), device=device, dtype=dtype), 0.0, 0, 0.0

        x = x_emb.to(device=device, dtype=dtype).flatten()
        x_norm = float(torch.linalg.vector_norm(x, ord=2).item())
        active = self.w_M > 1e-4
        if x_norm < 1e-8 or not bool(active.any().item()):
            return torch.zeros((cfg.d_z,), device=device, dtype=dtype), 0.0, 0, 0.0

        x_u = x / x_norm
        sims = torch.matmul(self.K_M, x_u)
        sims_masked = sims.masked_fill(~active, -1e9)
        best_val, _ = torch.max(sims_masked, dim=0)
        max_sim = float(best_val.item())
        if max_sim < cfg.tau_sim:
            return torch.zeros((cfg.d_z,), device=device, dtype=dtype), 0.0, 0, max(0.0, max_sim)

        hit_mask = active & (sims >= cfg.tau_sim)
        logits = cfg.beta_m * (sims[hit_mask] - best_val)
        attn = torch.exp(logits.clamp(min=-40.0, max=0.0)) * torch.tanh(self.w_M[hit_mask])
        denom = attn.sum()
        if float(denom.item()) < 1e-8:
            return torch.zeros((cfg.d_z,), device=device, dtype=dtype), 0.0, 0, max_sim

        weights = attn / denom
        m_som = torch.matmul(weights, self.V_M[hit_mask])
        v_som = float(torch.dot(weights, self.v_M[hit_mask]).clamp(-1.0, 1.0).item())
        return m_som, v_som, trivalent_code(v_som, cfg.tau_v), max_sim

    @torch.no_grad()
    def write(
        self,
        x_emb: torch.Tensor,
        z_delta: torch.Tensor,
        dv_gain: float,
        energy_cost: float,
        hostility: float = 0.0,
        repetition: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Write or merge a non-textual somatic trace with trivalent differential valence:
            raw_v = dv_gain / (energy_cost + 0.2) - (w_host * hostility + w_rep * repetition)
            v_new = tanh(valence_scale * raw_v)
        Merges if max_sim > 0.82; else fills empty slot or evicts weakest unconsolidated slot.
        """
        cfg = self.cfg
        if cfg.disable_somatic:
            return {"written": False, "merged": False, "slot": -1, "valence": 0.0, "trivalent_code": 0}

        device = self.K_M.device
        dtype = self.K_M.dtype
        x = x_emb.to(device=device, dtype=dtype).flatten()
        x_norm = float(torch.linalg.vector_norm(x, ord=2).item())
        if x_norm < 1e-8:
            return {"written": False, "merged": False, "slot": -1, "valence": 0.0, "trivalent_code": 0}

        x_u = x / x_norm
        zd = z_delta.to(device=device, dtype=dtype).flatten()
        zd_norm = float(torch.linalg.vector_norm(zd, ord=2).item())

        e_cost = max(0.0, float(energy_cost))
        host = max(0.0, float(hostility))
        rep = max(0.0, float(repetition))
        raw_v = float(dv_gain) / (e_cost + 0.2) - (cfg.hostility_weight * host + cfg.repetition_weight * rep)
        v_new = math.tanh(cfg.valence_scale * raw_v)
        salience = float(max(0.15, min(2.5, abs(raw_v) + 0.25 * zd_norm + 0.15 * host)))

        active = self.w_M > 1e-4
        if bool(active.any().item()):
            sims = torch.matmul(self.K_M, x_u).masked_fill(~active, -1e9)
            best_val, best_idx = torch.max(sims, dim=0)
            idx = int(best_idx.item())
            if float(best_val.item()) > cfg.merge_sim:
                c_val = float(self.c_M[idx].item())
                lr = max(0.08, min(0.45, 0.35 * (1.0 - 0.5 * c_val)))
                self.K_M[idx] = _l2_normalize_safe((1.0 - lr) * self.K_M[idx] + lr * x_u)
                self.V_M[idx] = (1.0 - lr) * self.V_M[idx] + lr * zd
                self.v_M[idx] = float(max(-1.0, min(1.0, (1.0 - lr) * float(self.v_M[idx].item()) + lr * v_new)))
                self.w_M[idx] = torch.clamp(self.w_M[idx] + 0.45 * salience, 0.0, cfg.max_weight)
                v_out = float(self.v_M[idx].item())
                return {
                    "written": True,
                    "merged": True,
                    "evicted": False,
                    "slot": idx,
                    "valence": v_out,
                    "trivalent_code": trivalent_code(v_out, cfg.tau_v),
                    "weight": float(self.w_M[idx].item()),
                }

        empty = torch.nonzero(~active, as_tuple=False).flatten()
        evicted = False
        if empty.numel() > 0:
            slot = int(empty[0].item())
        else:
            evict_score = self.w_M + 2.5 * self.c_M
            slot = int(torch.argmin(evict_score).item())
            evicted = True

        self.K_M[slot] = x_u
        self.V_M[slot] = zd
        self.w_M[slot] = salience
        self.c_M[slot] = 0.0
        self.v_M[slot] = v_new
        return {
            "written": True,
            "merged": False,
            "evicted": evicted,
            "slot": slot,
            "valence": v_new,
            "trivalent_code": trivalent_code(v_new, cfg.tau_v),
            "weight": salience,
        }

    @torch.no_grad()
    def sleep_consolidate(self, top_k: int | None = None) -> Dict[str, Any]:
        """
        Boost consolidation flags c_M for top-k salient slots, decay weights,
        prune noise slots (w_M < som_prune_w), and return top-k trace tensors (ZERO text).
        """
        cfg = self.cfg
        k_req = cfg.sleep_top_k if top_k is None else int(top_k)
        active_idx = torch.nonzero(self.w_M > 1e-4, as_tuple=False).flatten()
        if active_idx.numel() == 0:
            return {
                "replayed": 0,
                "pruned": 0,
                "active_slots": 0,
                "top_k_indices": torch.empty((0,), dtype=torch.long, device=self.w_M.device),
                "top_k_keys": torch.empty((0, cfg.d_e), dtype=self.K_M.dtype, device=self.K_M.device),
                "top_k_values": torch.empty((0, cfg.d_z), dtype=self.V_M.dtype, device=self.V_M.device),
                "top_k_weights": torch.empty((0,), dtype=self.w_M.dtype, device=self.w_M.device),
                "top_k_valences": torch.empty((0,), dtype=self.v_M.dtype, device=self.v_M.device),
                "replay_vec": torch.zeros((cfg.d_z,), dtype=self.V_M.dtype, device=self.V_M.device),
            }

        k = min(max(1, k_req), int(active_idx.numel()))
        # Rank salience by weight * (1 + 0.5 * |valence|)
        scores = self.w_M[active_idx] * (1.0 + 0.5 * torch.abs(self.v_M[active_idx]))
        _, rel_idx = torch.topk(scores, k=k)
        top_idx = active_idx[rel_idx]

        # Capture top-k snapshot before decay/prune
        top_k_keys = self.K_M[top_idx].clone()
        top_k_values = self.V_M[top_idx].clone()
        top_k_weights = self.w_M[top_idx].clone()
        top_k_valences = self.v_M[top_idx].clone()

        attn = torch.tanh(top_k_weights)
        replay_vec = torch.matmul(attn / (attn.sum() + 1e-8), top_k_values)

        # Boost consolidation flags on top-k salient slots
        self.c_M[top_idx] = torch.clamp(self.c_M[top_idx] + cfg.som_consolidate_boost, 0.0, 1.0)

        # Mild decay; consolidated traces decay slower
        decay_vec = torch.where(
            self.c_M > 0.2,
            torch.full_like(self.w_M, cfg.som_decay_consolidated),
            torch.full_like(self.w_M, cfg.som_decay_unconsolidated),
        )
        self.w_M.mul_(decay_vec)

        # Prune weak noise slots (w_M < som_prune_w)
        prune_mask = (self.w_M > 0.0) & (self.w_M < cfg.som_prune_w)
        pruned_count = int(prune_mask.sum().item())
        if pruned_count > 0:
            self.w_M[prune_mask] = 0.0
            self.c_M[prune_mask] = 0.0
            self.v_M[prune_mask] = 0.0
            self.K_M[prune_mask] = 0.0
            self.V_M[prune_mask] = 0.0

        return {
            "replayed": int(top_idx.numel()),
            "pruned": pruned_count,
            "active_slots": self.num_active_slots(),
            "top_k_indices": top_idx.clone(),
            "top_k_keys": top_k_keys,
            "top_k_values": top_k_values,
            "top_k_weights": top_k_weights,
            "top_k_valences": top_k_valences,
            "replay_vec": replay_vec.detach().clone(),
        }

    def export_bytes(self) -> bytes:
        """Serialize all five numeric buffers with SHA-256 checksum (ZERO text)."""
        cfg = self.cfg
        header = struct.pack(_HEADER_FMT, BANK_MAGIC, BANK_VERSION, cfg.n_slots, cfg.d_e, cfg.d_z)
        chunks = [header]
        for buf in (self.K_M, self.V_M, self.w_M, self.c_M, self.v_M):
            t_cpu = buf.detach().to(device="cpu", dtype=torch.float32).contiguous()
            chunks.append(t_cpu.numpy().astype("<f4", copy=False).tobytes())
        body = b"".join(chunks)
        return body + hashlib.sha256(body).digest()

    def load_bytes(self, data: Union[bytes, bytearray]) -> None:
        """Restore buffers from export_bytes() output with integrity verification."""
        raw = bytes(data)
        header_size = struct.calcsize(_HEADER_FMT)
        if len(raw) < header_size + 32:
            raise ValueError(f"Buffer too short for SomaticBank: {len(raw)} bytes")
        body, digest = raw[:-32], raw[-32:]
        if digest != hashlib.sha256(body).digest():
            raise ValueError("SomaticBank SHA-256 integrity check failed")

        magic, ver, n_slots, d_e, d_z = struct.unpack(_HEADER_FMT, body[:header_size])
        if magic != BANK_MAGIC:
            raise ValueError(f"Invalid SomaticBank magic: {magic!r}")
        if ver != BANK_VERSION:
            raise ValueError(f"Unsupported SomaticBank version: {ver}")
        if (n_slots, d_e, d_z) != (self.cfg.n_slots, self.cfg.d_e, self.cfg.d_z):
            raise ValueError(
                f"Shape mismatch: file has ({n_slots}, {d_e}, {d_z}), "
                f"bank expects ({self.cfg.n_slots}, {self.cfg.d_e}, {self.cfg.d_z})"
            )

        specs = [
            ("K_M", (n_slots, d_e)),
            ("V_M", (n_slots, d_z)),
            ("w_M", (n_slots,)),
            ("c_M", (n_slots,)),
            ("v_M", (n_slots,)),
        ]
        expected_bytes = sum(math.prod(s) * 4 for _, s in specs)
        payload = memoryview(body)[header_size:]
        if len(payload) != expected_bytes:
            raise ValueError(f"SomaticBank payload size mismatch: got {len(payload)}, expected {expected_bytes}")

        offset = 0
        for name, shape in specs:
            nb = math.prod(shape) * 4
            arr = bytearray(payload[offset : offset + nb])
            t = torch.frombuffer(arr, dtype=torch.float32).clone().reshape(shape)
            getattr(self, name).copy_(t.to(device=self.K_M.device, dtype=self.K_M.dtype))
            offset += nb
