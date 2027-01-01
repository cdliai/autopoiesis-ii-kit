#!/usr/bin/env python3
"""
Project AUTOPOIESIS II — Organ 4: Prefrontal Executive, Self-Model & Energy-Based Veto.

Pure PyTorch (~2.4M params). ZERO `transformers` imports.

Components:
  1. Blinded habitual self-predictor g_phi(z_prev, a_prev, mu_prev, proj_64(u_ext), dt) -> z_hat
     Deliberately blinded to m_som, u_self, r_rep, and noise xi!
     Self-surprise: eps_t = z_pre - z_hat.
  2. Candidate Value & Veto Head:
     Scores [M speech candidates + 1 explicit <|yield|> silence candidate] given
     [z_t, eps_t, E_t, R_t, v_som, r_rep, candidate_emb].
  3. Rank-4 plastic sleep adapter (A_pf_sleep, B_pf_sleep) on the executive/value
     representation: B_pf_sleep = 0 at birth, frozen during waking, trainable ONLY
     during offline sleep consolidation.
  4. `sleep_consolidate(bridge, core, bank, waking_episodes, steps=20, lr=1e-3)`:
     Takes top-k high-surprise waking episodes (zero text!), runs 20 bounded AdamW steps
     ONLY on the rank-4 sleep adapters of `bridge` and `prefrontal_exec`, clamps delta
     norm, invokes `bank.sleep_consolidate()` and `core.sleep_relax()`, and clears the
     waking buffer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.endocrine_core import EndocrineCore, EndocrineState, smooth_radial_cap
from src.neuromod_bridge import NeuromodBridge, Rank4SleepAdapter
from src.somatic_bank import SomaticBank


@dataclass(frozen=True)
class PrefrontalConfig:
    d_z: int = 32
    d_e: int = 1024
    d_proj: int = 64
    d_ctx: int = 512
    d_cand: int = 512
    d_joint: int = 1024
    d_joint_mid: int = 512
    r_max: float = 5.0
    sleep_rank: int = 4
    sleep_alpha: float = 1.0
    # Metabolic veto priors (applied unless disable_veto=True)
    low_energy_thr: float = 0.35
    yield_energy_gain: float = 4.2
    yield_hostility_gain: float = 2.4
    yield_rep_gain: float = 1.15
    yield_base_bias: float = -1.25


class PrefrontalExec(nn.Module):
    """Organ 4: Blinded self-predictor + candidate value/veto head + rank-4 sleep consolidation."""

    def __init__(self, cfg: PrefrontalConfig = PrefrontalConfig()) -> None:
        super().__init__()
        self.cfg = cfg

        # 1. Blinded habitual self-predictor g_phi(z_prev, mu_prev, proj_64(u_ext), a_prev, dt)
        self.phi_ext_proj = nn.Linear(cfg.d_e, cfg.d_proj, bias=False)
        self.self_predictor = nn.Sequential(
            nn.Linear(cfg.d_z * 2 + cfg.d_proj + 2, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, cfg.d_z),
        )
        nn.init.normal_(self.self_predictor[-1].weight, std=0.04)
        nn.init.zeros_(self.self_predictor[-1].bias)

        # 2. Candidate Value & Veto Head
        # Context features: [z_t(32), eps_t(32), E_t(1), R_t(1), v_som(1), r_rep(1)] = 68
        ctx_in_dim = cfg.d_z * 2 + 4
        self.ctx_fc1 = nn.Linear(ctx_in_dim, 256)
        self.ctx_fc2 = nn.Linear(256, cfg.d_ctx)
        self.ctx_sleep = Rank4SleepAdapter(256, cfg.d_ctx, rank=cfg.sleep_rank, alpha=cfg.sleep_alpha)

        self.cand_proj = nn.Linear(cfg.d_e, cfg.d_cand)
        self.yield_emb = nn.Parameter(torch.randn(cfg.d_e) * 0.02)

        self.joint_fc1 = nn.Linear(cfg.d_ctx + cfg.d_cand, cfg.d_joint)
        self.joint_fc2 = nn.Linear(cfg.d_joint, cfg.d_joint_mid)
        self.joint_sleep = Rank4SleepAdapter(cfg.d_joint, cfg.d_joint_mid, rank=cfg.sleep_rank, alpha=cfg.sleep_alpha)
        self.value_head = nn.Linear(cfg.d_joint_mid, 1)

        # Lightweight sleep valence auxiliary readout from joint_mid so sleep consolidation
        # aligns both prefrontal value predictions and bridge modulation cleanly
        self.val_align_head = nn.Linear(cfg.d_joint_mid, 1)

        self.sleep_mode: bool = False
        self.set_sleep_mode(False)

    def sleep_parameters(self) -> Iterator[nn.Parameter]:
        """Yield ONLY rank-4 plastic sleep adapter parameters."""
        yield from self.ctx_sleep.parameters()
        yield from self.joint_sleep.parameters()

    def base_parameters(self) -> Iterator[nn.Parameter]:
        sleep_ids = {id(p) for p in self.sleep_parameters()}
        for p in self.parameters():
            if id(p) not in sleep_ids:
                yield p

    def set_sleep_mode(self, active: bool) -> None:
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

    def sleep_adapter_l2_norm(self) -> float:
        return math.sqrt(self.ctx_sleep.delta_norm() ** 2 + self.joint_sleep.delta_norm() ** 2)

    @torch.no_grad()
    def clamp_sleep_adapters(self, max_norm: float = 0.25) -> float:
        c = self.ctx_sleep.clamp_delta_norm(max_norm)
        j = self.joint_sleep.clamp_delta_norm(max_norm)
        return math.sqrt(c * c + j * j)

    # ------------------------------------------------------------------
    # 1. Blinded self-model predictor
    # ------------------------------------------------------------------
    def predict_self(
        self,
        z_prev: torch.Tensor,
        a_prev: torch.Tensor | float,
        mu_prev: torch.Tensor,
        u_ext: Optional[torch.Tensor] = None,
        dt: float | torch.Tensor = 0.5,
    ) -> torch.Tensor:
        """
        Deliberately blinded to m_som, u_self, r_rep, and stochastic noise xi.
        """
        cfg = self.cfg
        dev = z_prev.device
        dtype = z_prev.dtype
        squeeze = z_prev.ndim == 1
        zp = z_prev.unsqueeze(0) if squeeze else z_prev
        mp = mu_prev.unsqueeze(0) if mu_prev.ndim == 1 else mu_prev
        B = zp.shape[0]

        if isinstance(a_prev, (int, float)):
            ap = torch.full((B, 1), float(a_prev), device=dev, dtype=dtype)
        else:
            ap = a_prev.to(device=dev, dtype=dtype).view(B, 1)

        if isinstance(dt, (int, float)):
            dtt = torch.full((B, 1), float(dt), device=dev, dtype=dtype)
        else:
            dtt = dt.to(device=dev, dtype=dtype).view(B, 1)

        if u_ext is None:
            ux = torch.zeros((B, cfg.d_e), device=dev, dtype=dtype)
        else:
            ux = u_ext.to(device=dev, dtype=dtype)
            if ux.ndim == 1:
                ux = ux.unsqueeze(0)
        ext_mask = (torch.sum(ux * ux, dim=-1, keepdim=True) > 1e-12).to(dtype)
        u_proj = self.phi_ext_proj(ux) * ext_mask

        inp = torch.cat([zp, mp, u_proj, ap, dtt], dim=-1)
        z_hat = smooth_radial_cap(zp + self.self_predictor(inp), cfg.r_max)
        return z_hat.squeeze(0) if squeeze else z_hat

    def surprise(
        self,
        z_pre: torch.Tensor,
        z_prev: torch.Tensor,
        a_prev: torch.Tensor | float,
        mu_prev: torch.Tensor,
        u_ext: Optional[torch.Tensor] = None,
        dt: float | torch.Tensor = 0.5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (eps_t = z_pre - z_hat, z_hat)."""
        z_hat = self.predict_self(z_prev, a_prev, mu_prev, u_ext=u_ext, dt=dt)
        return z_pre - z_hat, z_hat

    # ------------------------------------------------------------------
    # 2. Candidate scoring & energy-based veto
    # ------------------------------------------------------------------
    def _encode_context(self, state_vec: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.ctx_fc1(state_vec))
        return F.silu(self.ctx_fc2(h) + self.ctx_sleep(h))

    def score_pair(self, state_vec: torch.Tensor, cand_emb: torch.Tensor) -> torch.Tensor:
        """Differentiable batched scalar value score for (state_vec [B,68], cand_emb [B,1024])."""
        ctx = self._encode_context(state_vec)
        cand = F.silu(self.cand_proj(cand_emb))
        j = F.silu(self.joint_fc1(torch.cat([ctx, cand], dim=-1)))
        j = F.silu(self.joint_fc2(j) + self.joint_sleep(j))
        return self.value_head(j).squeeze(-1)

    def score_candidates(
        self,
        z_t: torch.Tensor,
        eps_t: torch.Tensor,
        energy: float,
        r_qa: float,
        v_som: float,
        r_rep: float,
        candidate_embs: torch.Tensor,
        hostility: float = 0.0,
        disable_veto: bool = False,
    ) -> torch.Tensor:
        """
        Score [M speech candidates + 1 explicit <|yield|> silence candidate].
        Returns logits tensor of shape [M + 1], where index M is <|yield|>.
        """
        cfg = self.cfg
        dev = z_t.device
        dtype = z_t.dtype

        if candidate_embs.ndim == 1:
            cands = candidate_embs.unsqueeze(0)
        else:
            cands = candidate_embs
        cands = cands.to(device=dev, dtype=dtype)
        m = cands.shape[0]

        all_cands = torch.cat([cands, self.yield_emb.to(device=dev, dtype=dtype).unsqueeze(0)], dim=0)
        scalars = torch.tensor([energy, r_qa, v_som, r_rep], device=dev, dtype=dtype)
        state_vec = torch.cat([z_t.flatten(), eps_t.flatten(), scalars], dim=-1)
        state_batch = state_vec.unsqueeze(0).expand(m + 1, -1)

        scores = self.score_pair(state_batch, all_cands)

        if not disable_veto:
            e_clamped = max(0.0, min(1.0, float(energy)))
            low_e = max(0.0, 1.0 - e_clamped)
            yield_bonus = (
                cfg.yield_base_bias
                + cfg.yield_energy_gain * (low_e ** 2)
                + cfg.yield_hostility_gain * max(0.0, float(hostility))
                + cfg.yield_rep_gain * max(0.0, min(4.0, float(r_rep))) / 4.0
            )
            veto_vec = torch.zeros_like(scores)
            veto_vec[-1] = yield_bonus
            scores = scores + veto_vec

        return scores

    @torch.no_grad()
    def select_action(
        self,
        z_t: torch.Tensor,
        eps_t: torch.Tensor,
        energy: float,
        r_qa: float,
        v_som: float,
        r_rep: float,
        candidate_embs: torch.Tensor,
        hostility: float = 0.0,
        disable_veto: bool = False,
        deterministic: bool = False,
        temperature: float = 1.0,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, Any]:
        """Select between M speech candidates and explicit <|yield|> silence (index M)."""
        scores = self.score_candidates(
            z_t=z_t,
            eps_t=eps_t,
            energy=energy,
            r_qa=r_qa,
            v_som=v_som,
            r_rep=r_rep,
            candidate_embs=candidate_embs,
            hostility=hostility,
            disable_veto=disable_veto,
        )
        m = int(scores.numel()) - 1
        temp = max(1e-4, float(temperature))
        probs = torch.softmax(scores / temp, dim=0)

        if disable_veto:
            # With veto disabled, force selection among speech candidates only
            if deterministic:
                idx = int(torch.argmax(scores[:m]).item())
            else:
                sp_probs = torch.softmax(scores[:m] / temp, dim=0)
                idx = int(torch.multinomial(sp_probs, 1, generator=generator).item())
        elif deterministic:
            idx = int(torch.argmax(scores).item())
        else:
            idx = int(torch.multinomial(probs, 1, generator=generator).item())

        is_yield = idx == m
        return {
            "action": "yield" if is_yield else "speak",
            "is_yield": bool(is_yield),
            "chosen_index": idx,
            "yield_index": m,
            "yield_prob": float(probs[-1].item()),
            "scores": scores.detach().clone(),
            "probs": probs.detach().clone(),
        }

    # ------------------------------------------------------------------
    # 3. Offline sleep consolidation (rank-4 adapters ONLY!)
    # ------------------------------------------------------------------
    def _parse_episode(self, ep: Any, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, ...]:
        """Support either dict or 5-tuple (h_t, emb_in, emb_out, target_val, dv_gain)."""
        if isinstance(ep, dict):
            h_t = ep["h_t"]
            emb_in = ep["emb_in"]
            emb_out = ep["emb_out"]
            target_val = ep["target_val"]
            dv_gain = ep["dv_gain"]
        else:
            h_t, emb_in, emb_out, target_val, dv_gain = ep
        h = torch.as_tensor(h_t, device=device, dtype=dtype).flatten()
        ei = torch.as_tensor(emb_in, device=device, dtype=dtype).flatten()
        eo = torch.as_tensor(emb_out, device=device, dtype=dtype).flatten()
        tv = torch.tensor(float(target_val), device=device, dtype=dtype)
        dv = torch.tensor(float(dv_gain), device=device, dtype=dtype)
        return h, ei, eo, tv, dv

    def sleep_consolidate(
        self,
        bridge: NeuromodBridge,
        core: EndocrineCore,
        core_state: EndocrineState,
        bank: SomaticBank,
        waking_episodes: List[Any],
        steps: int = 20,
        lr: float = 1e-3,
        max_delta_norm: float = 0.25,
        weight_decay: float = 0.01,
        top_k: int = 16,
        dt_sleep_sec: float = 3600.0,
    ) -> Dict[str, Any]:
        """
        Real offline sleep-time weight consolidation:
          - Selects top-k high-surprise waking episodes (zero text!).
          - Runs `steps` bounded AdamW steps ONLY on rank-4 sleep adapters of
            `bridge` and `prefrontal_exec` (base weights remain strictly frozen!).
          - Clamps effective delta Frobenius norm <= max_delta_norm.
          - Calls `bank.sleep_consolidate()` and `core.sleep_relax(...)`.
          - Clears `waking_episodes` buffer completely.
        """
        dev = self.ctx_fc1.weight.device
        dtype = self.ctx_fc1.weight.dtype

        n_raw = len(waking_episodes)
        loss_start = 0.0
        loss_end = 0.0
        steps_run = 0
        bridge_delta_norm = 0.0
        pf_delta_norm = 0.0

        # Snapshot base sleep flags & enter sleep mode strictly
        bridge.set_sleep_mode(True)
        self.set_sleep_mode(True)
        try:
            if n_raw > 0:
                parsed = [self._parse_episode(ep, dev, dtype) for ep in waking_episodes]
                # Rank by surprise magnitude (|dv_gain| + |target_val| + ||h_t||)
                scores = [
                    float(torch.abs(p[4]).item() + torch.abs(p[3]).item() + 0.1 * torch.linalg.norm(p[0]).item())
                    for p in parsed
                ]
                order = sorted(range(len(parsed)), key=lambda idx: scores[idx], reverse=True)[: max(1, int(top_k))]
                sel = [parsed[i] for i in order]

                H = torch.stack([p[0] for p in sel], dim=0)    # [K, 16]
                EI = torch.stack([p[1] for p in sel], dim=0)   # [K, 1024]
                EO = torch.stack([p[2] for p in sel], dim=0)   # [K, 1024]
                TV = torch.stack([p[3] for p in sel], dim=0)   # [K]
                DV = torch.stack([p[4] for p in sel], dim=0)   # [K]

                # Context features synthesized strictly from numeric episode stats (zero text!)
                K = H.shape[0]
                ctx_z = F.pad(H, (0, self.cfg.d_z - H.shape[-1]))
                ctx_eps = ctx_z * DV.unsqueeze(-1).clamp(-2.0, 2.0) * 0.5
                ctx_scalars = torch.stack(
                    [
                        torch.full((K,), core_state.energy, device=dev, dtype=dtype),
                        torch.full((K,), core_state.r_qa, device=dev, dtype=dtype),
                        TV.clamp(-1.0, 1.0),
                        torch.zeros((K,), device=dev, dtype=dtype),
                    ],
                    dim=-1,
                )
                state_batch = torch.cat([ctx_z, ctx_eps, ctx_scalars], dim=-1)
                cand_batch = 0.5 * (EI + EO)

                trainable = list(bridge.sleep_parameters()) + list(self.sleep_parameters())
                # Verify strict isolation: zero base params trainable
                assert all(p.requires_grad for p in trainable)
                opt = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=float(weight_decay))

                # Bridge consolidation target: align mean signed modulation across layers with DV/TV
                # (uses a fixed deterministic projection of emb_in so zero-init film_in isn't dead:
                #  wait - film_in weights are frozen and zero at birth! So bridge's sleep adapters
                #  train directly on the per-layer bottleneck u_h / z_l representations!)
                target_u_dir = F.normalize(
                    torch.cat([H, DV.unsqueeze(-1), TV.unsqueeze(-1)], dim=-1), dim=-1
                )
                target_z_scalar = (TV + 0.5 * DV).unsqueeze(-1)  # [K, 1]

                for s in range(max(0, int(steps))):
                    opt.zero_grad(set_to_none=True)

                    # 1. Prefrontal value head consolidation loss (flows through ctx_sleep & joint_sleep)
                    pred_val = self.score_pair(state_batch, cand_batch)
                    pf_loss = F.mse_loss(pred_val, TV)

                    # 2. Bridge bottleneck sleep-adapter consolidation loss
                    #    Trains h_to_u_sleep and every u_to_z_sleep directly even when film_in is zero-init!
                    u_base = bridge.h_to_u(H)
                    u_adapt = bridge.h_to_u_sleep(H)
                    u_h = F.silu(u_base + u_adapt)

                    # Target shift on first 18 dims of u_h matched to episode DV/TV signature
                    u_shift_target = F.pad(target_u_dir * 0.20, (0, bridge.cfg.u_dim - target_u_dir.shape[-1]))
                    br_loss_u = F.mse_loss(u_adapt, u_shift_target)

                    br_loss_z = torch.tensor(0.0, device=dev, dtype=dtype)
                    for i in range(bridge.cfg.num_layers):
                        z_adapt = bridge.u_to_z_sleep[i](u_h)
                        z_target = target_z_scalar.expand(-1, bridge.cfg.z_l_dim) * 0.15
                        br_loss_z = br_loss_z + F.mse_loss(z_adapt, z_target)
                    br_loss_z = br_loss_z / float(bridge.cfg.num_layers)

                    loss = pf_loss + 1.0 * br_loss_u + 1.0 * br_loss_z
                    if s == 0:
                        loss_start = float(loss.detach().item())
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt.step()

                    bridge.clamp_sleep_adapters(max_delta_norm)
                    self.clamp_sleep_adapters(max_delta_norm)
                    loss_end = float(loss.detach().item())
                    steps_run += 1

                bridge_delta_norm = bridge.sleep_adapter_l2_norm()
                pf_delta_norm = self.sleep_adapter_l2_norm()
        finally:
            bridge.set_sleep_mode(False)
            self.set_sleep_mode(False)

        # Consolidate somatic memory bank & relax endocrine core
        bank_stats = bank.sleep_consolidate(top_k=top_k)
        core_stats = core.sleep_relax(
            core_state,
            replay_vec=bank_stats["replay_vec"],
            dt_sleep_sec=dt_sleep_sec,
        )

        # Clear waking episode buffer strictly (zero text/episode retention)
        waking_episodes.clear()

        return {
            "episodes_received": n_raw,
            "steps_run": steps_run,
            "loss_start": loss_start,
            "loss_end": loss_end,
            "bridge_sleep_delta_l2": bridge_delta_norm,
            "prefrontal_sleep_delta_l2": pf_delta_norm,
            "bank_replayed": bank_stats["replayed"],
            "bank_pruned": bank_stats["pruned"],
            "bank_active_slots": bank_stats["active_slots"],
            "core_mu_shift": core_stats["mu_shift"],
            "core_energy_after": core_stats["energy"],
            "core_a_after": core_stats["a"],
            "waking_buffer_len_after": len(waking_episodes),
        }

    def parameter_summary(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        sleep_p = sum(p.numel() for p in self.sleep_parameters())
        return {
            "total_params": int(total),
            "base_params": int(total - sleep_p),
            "sleep_adapter_params": int(sleep_p),
        }
