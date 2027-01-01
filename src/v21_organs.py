#!/usr/bin/env python3
"""
Project AUTOPOIESIS II — v2.1 Extension Organs (Pure PyTorch, ZERO `transformers` imports).

Preserves ALL v2.0 modules untouched (`src/{endocrine_core,somatic_bank,neuromod_bridge,prefrontal_exec}.py`).

New v2.1 upgrades:
  1. `SomaticBankV21`:
     - Topic-preserving key decoupling (`x_topic_emb`, e.g. `e_base` or `0.85*e_base + 0.15*e_adapted`)
       so hostile register distortion cannot corrupt semantic recall.
     - Relaxed similarity threshold `tau_sim = 0.38` for cross-register / cross-lingual recall.
     - Amplified symmetric trivalent valence formula eliminating v2.0's [-0.20, +0.20] dead-zone trap.
     - `extract_register_valence(ear_probs)` helper aligned with `REGISTER_LABELS`.
  2. `EndocrineCoreV21`:
     - Wider, non-flatline 16D hormone vector with direct sign-symmetric `somatic_valence` on `[12:16]`.
     - Exact zero hormone guarantee when `is_neutral_override=True` or `disable_hormone=True`.
     - Calibrated slower basal metabolism (`c_wake_idle_drain=0.000005`, `c_tok=0.0008`,
       `c_regen_yield=0.012`, `c_regen_sleep=0.030`) preventing conversational starvation.
  3. `NeuromodBridgeV21`:
     - Widened smooth C^inf caps on layers 14..30: `film_cap = 0.35`,
       `tau_l = 0.75 + 0.60 * sigmoid(raw_tau_l - ln(1.4))` in `(0.75, 1.35)` with exact `tau_l == 1.0`
       at `raw_tau_l == 0`.
     - Strict zero-initialized output projections -> exact 0.0 diff at birth and at `h_t == 0`.
  4. `PrefrontalExecV21`:
     - Anti-over-silence veto calibration: eliminates blanket `+4.2*(1-E)^2` yield prior.
     - Positive `v_som` actively inhibits `<|yield|>`; `R_t > 1.0` never triggers mutism.
     - Low energy shifts yield upward ONLY on low-value/spam/hostile inputs; rich inputs stay
       spoken with graceful shortening via `max_tokens_hint(energy, v_som, hostility)`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.endocrine_core import (
    EndocrineConfig,
    EndocrineCore,
    EndocrineState,
    HORMONE_GROUPS,
    READOUT_NAMES,
    l2_normalize_safe,
    project_ball,
    smooth_radial_cap,
)
from src.neuromod_bridge import NeuromodBridge, NeuromodBridgeConfig
from src.prefrontal_exec import PrefrontalConfig, PrefrontalExec
from src.somatic_bank import (
    SomaticBank,
    SomaticBankConfig,
    _l2_normalize_safe,
    trivalent_code,
)

# Canonical register order matching src/sensory_ear.py
REGISTER_LABELS: Tuple[str, ...] = (
    "slang_hostility",
    "dry_irony",
    "sincere_curiosity",
    "repetitive_spam",
    "neutral_prose",
)

# Exact shift so 0.75 + 0.60 * sigmoid(-ln(1.4)) = 0.75 + 0.60 * (1 / 2.4) = 0.75 + 0.25 = 1.000000
TAU_ZERO_SHIFT_V21: float = math.log(1.4)


def extract_register_valence(
    ear_probs: Union[Mapping[str, float], Sequence[float], torch.Tensor],
) -> Dict[str, float]:
    """
    Extract register probabilities aligned with `REGISTER_LABELS`:
      ("slang_hostility", "dry_irony", "sincere_curiosity", "repetitive_spam", "neutral_prose").

    Accepts a label->prob mapping, length-5 sequence, or 1D/single-row torch.Tensor.
    """
    if isinstance(ear_probs, Mapping):
        p_host = float(ear_probs.get("slang_hostility", 0.0))
        p_irony = float(ear_probs.get("dry_irony", 0.0))
        p_cur = float(ear_probs.get("sincere_curiosity", 0.0))
        p_spam = float(ear_probs.get("repetitive_spam", 0.0))
        p_neut = float(ear_probs.get("neutral_prose", 0.0))
    else:
        if isinstance(ear_probs, torch.Tensor):
            vec = ear_probs.detach().float().flatten()
            if vec.numel() != len(REGISTER_LABELS):
                raise ValueError(f"Expected {len(REGISTER_LABELS)} register probabilities, got {vec.numel()}")
            vals = [float(vec[i].item()) for i in range(len(REGISTER_LABELS))]
        else:
            if len(ear_probs) != len(REGISTER_LABELS):
                raise ValueError(f"Expected {len(REGISTER_LABELS)} register probabilities, got {len(ear_probs)}")
            vals = [float(x) for x in ear_probs]
        p_host, p_irony, p_cur, p_spam, p_neut = vals

    return {
        "p_host": max(0.0, min(1.0, p_host)),
        "p_irony": max(0.0, min(1.0, p_irony)),
        "p_cur": max(0.0, min(1.0, p_cur)),
        "p_spam": max(0.0, min(1.0, p_spam)),
        "p_neutral": max(0.0, min(1.0, p_neut)),
    }


# ---------------------------------------------------------------------------
# 1. SomaticBankV21
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SomaticBankConfigV21(SomaticBankConfig):
    tau_sim: float = 0.38
    tau_v: float = 0.20
    merge_sim: float = 0.82
    valence_gain: float = 1.8
    dv_weight: float = 0.85
    dv_cost_offset: float = 0.35
    curiosity_weight: float = 1.10
    host_suppression: float = 0.85
    host_neg_weight: float = 1.65
    rep_neg_weight: float = 1.10
    rep_scale: float = 1.5


class SomaticBankV21(SomaticBank):
    """
    Hippocampal trivalent somatic bank (v2.1):
      - Stores K_M using topic-preserving `x_topic_emb` decoupled from hostile sentiment drift.
      - Uses `tau_sim = 0.38` for cross-register / cross-lingual recall.
      - Amplified symmetric trivalent valence cleanly separating X (>= +0.55), X_bar (<= -0.55),
        and ~X (in [-0.20, +0.20]).
    """

    def __init__(self, cfg: SomaticBankConfigV21 = SomaticBankConfigV21()) -> None:
        super().__init__(cfg)
        self.cfg: SomaticBankConfigV21 = cfg

    @torch.no_grad()
    def recall(self, x_topic_emb: torch.Tensor) -> Tuple[torch.Tensor, float, int, float]:
        """Modern Hopfield recall using topic-preserving key embedding with tau_sim = 0.38."""
        return super().recall(x_topic_emb)

    @torch.no_grad()
    def write(
        self,
        x_topic_emb: torch.Tensor,
        z_delta: torch.Tensor,
        dv_gain: float,
        energy_cost: float,
        hostility: float = 0.0,
        repetition: float = 0.0,
        p_host: float = 0.0,
        p_cur: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Write or merge a somatic trace keyed by topic-preserving `x_topic_emb` with
        amplified symmetric trivalent valence:
            h_eff = max(hostility, p_host)
            c_eff = p_cur
            pos   = (0.85 * dv_gain / (max(0, energy_cost) + 0.35) + 1.10 * c_eff) * (1 - 0.85 * min(1, h_eff))
            neg   = 1.65 * min(1, h_eff) + 1.10 * min(1, repetition / 1.5)
            v_new = tanh(1.8 * (pos - neg))
        """
        cfg = self.cfg
        if cfg.disable_somatic:
            return {"written": False, "merged": False, "slot": -1, "valence": 0.0, "trivalent_code": 0}

        device = self.K_M.device
        dtype = self.K_M.dtype
        x = x_topic_emb.to(device=device, dtype=dtype).flatten()
        x_norm = float(torch.linalg.vector_norm(x, ord=2).item())
        if x_norm < 1e-8:
            return {"written": False, "merged": False, "slot": -1, "valence": 0.0, "trivalent_code": 0}

        x_u = x / x_norm
        zd = z_delta.to(device=device, dtype=dtype).flatten()
        zd_norm = float(torch.linalg.vector_norm(zd, ord=2).item())

        h_eff = max(0.0, max(float(hostility), float(p_host)))
        c_eff = max(0.0, float(p_cur))
        rep_eff = max(0.0, float(repetition))
        e_cost = max(0.0, float(energy_cost))

        pos = (cfg.dv_weight * float(dv_gain) / (e_cost + cfg.dv_cost_offset) + cfg.curiosity_weight * c_eff) * (
            1.0 - cfg.host_suppression * min(1.0, h_eff)
        )
        neg = cfg.host_neg_weight * min(1.0, h_eff) + cfg.rep_neg_weight * min(1.0, rep_eff / cfg.rep_scale)
        v_new = math.tanh(cfg.valence_gain * (pos - neg))
        salience = float(max(0.15, min(2.5, abs(pos - neg) + 0.25 * zd_norm + 0.15 * min(1.0, h_eff))))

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


# ---------------------------------------------------------------------------
# 2. EndocrineCoreV21
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EndocrineConfigV21(EndocrineConfig):
    # Calibrated basal metabolism (prevents E_t starvation over normal chats)
    c_wake_idle_drain: float = 0.000005
    c_tok: float = 0.0008
    c_regen_yield: float = 0.012
    c_regen_sleep: float = 0.030
    # Hormone amplification gains
    h_mlp_weight: float = 0.12
    h_val_gain: float = 1.65


class EndocrineCoreV21(EndocrineCore):
    """
    Endocrine Core (v2.1):
      - Wider, non-flatline 16D hormone vector h_t in [-1, 1]^16:
          [0:4]   cortisol / arousal (amplified eps, hostility, -v_som)
          [4:8]   dopamine / epistemic (amplified curiosity, +v_som, novelty)
          [8:12]  fatigue / inhibition (smoothly driven by (1 - E_t) and r_rep)
          [12:16] somatic_valence (direct, exact sign-symmetric v_som across all 4 dims)
      - Exact zero hormone guarantee when `is_neutral_override=True`.
      - Slower calibrated basal metabolism so conversations do not starve energy to mutism.
    """

    def __init__(self, cfg: EndocrineConfigV21 = EndocrineConfigV21()) -> None:
        super().__init__(cfg)
        self.cfg: EndocrineConfigV21 = cfg

    def compute_hormone(
        self,
        z: torch.Tensor,
        eps: torch.Tensor,
        energy: float,
        r_qa: float,
        v_som: float,
        r_rep: float,
        a: float,
        hostility: float = 0.0,
        curiosity: float = 0.0,
        novelty: float = 0.0,
        is_neutral_override: bool = False,
    ) -> torch.Tensor:
        if is_neutral_override or self.cfg.disable_hormone:
            return self.zero_hormone(device=z.device, dtype=z.dtype)

        cfg = self.cfg
        device = z.device
        dtype = z.dtype

        e_def = float(max(0.0, min(1.0, 1.0 - float(energy))))
        qa_dev = self._qa_deviation(float(r_qa))
        eps_n = float(torch.linalg.vector_norm(eps, ord=2).clamp(0.0, 5.0).item())
        v_clamped = float(max(-1.0, min(1.0, float(v_som))))
        v_pos = max(0.0, v_clamped)
        v_neg = max(0.0, -v_clamped)
        r_norm = float(max(0.0, min(1.0, float(r_rep) / cfg.r_rep_max)))
        h_clamped = float(max(0.0, min(2.0, float(hostility))))
        cur_clamped = float(max(0.0, min(1.5, float(curiosity))))
        nov_clamped = float(max(0.0, min(1.5, float(novelty))))

        scalars = torch.tensor(
            [float(energy), float(r_qa), qa_dev, v_clamped, float(r_rep), float(a), h_clamped],
            device=device,
            dtype=dtype,
        )
        feat = torch.cat([z, eps, scalars], dim=-1)
        mlp_raw = self.hormone_net(feat)

        eps_scaled = min(1.5, eps_n / 2.5)
        cort = 0.55 * eps_scaled + 1.25 * h_clamped + 0.75 * v_neg - 0.35 * v_pos + 0.35 * (e_def - 0.15)
        dopa = (
            1.20 * cur_clamped
            + 0.90 * v_pos
            + 0.65 * nov_clamped
            + 0.35 * eps_scaled
            - 0.55 * r_norm
            - 0.45 * h_clamped
        )
        fat = 1.45 * (e_def - 0.15) + 0.95 * r_norm + 0.30 * h_clamped - 0.35 * v_pos

        h_out = torch.empty((cfg.d_h,), device=device, dtype=dtype)
        mw = cfg.h_mlp_weight
        h_out[0:4] = torch.tanh(mw * mlp_raw[0:4] + cort)
        h_out[4:8] = torch.tanh(mw * mlp_raw[4:8] + dopa)
        h_out[8:12] = torch.tanh(mw * mlp_raw[8:12] + fat)
        # Pure direct sign-symmetric somatic valence across all 4 dims (zero noise/bias!)
        val_scalar = math.tanh(cfg.h_val_gain * v_clamped)
        h_out[12:16] = val_scalar
        return h_out

    def step_tick(
        self,
        state: EndocrineState,
        u_ext: Optional[torch.Tensor] = None,
        m_som: Optional[torch.Tensor] = None,
        v_som: Optional[float] = None,
        eps_override: Optional[torch.Tensor] = None,
        dt_sec: float = 2.0,
        awake: bool = True,
        hostility: float = 0.0,
        curiosity: float = 0.0,
        novelty: Optional[float] = None,
        enable_noise: bool = True,
        generator: Optional[torch.Generator] = None,
        update_ignition: bool = True,
        is_neutral_override: bool = False,
        dt_ode_scale: float = 1.0,
    ) -> Dict[str, Any]:
        """Advance v2.1 endocrine core by dt_sec seconds with wider hormone responsiveness."""
        cfg = self.cfg
        device = state.z.device
        dtype = state.z.dtype
        dt_sec = max(0.0, float(dt_sec))
        dt_ode = max(0.0, dt_sec * float(dt_ode_scale))

        if u_ext is None:
            x_t = torch.zeros(cfg.d_e, device=device, dtype=dtype)
            has_ext = False
        else:
            x_t = l2_normalize_safe(u_ext.to(device=device, dtype=dtype))
            has_ext = bool(float(torch.sum(x_t * x_t).detach()) > 1e-12)

        m_vec = torch.zeros(cfg.d_z, device=device, dtype=dtype) if m_som is None else m_som.to(device=device, dtype=dtype)

        if v_som is not None:
            state.v_som = float(max(-1.0, min(1.0, v_som)))

        # 1. Semantic EMA & repetition integrator
        if has_ext:
            xb_norm2 = float(torch.sum(state.x_bar * state.x_bar).detach())
            if xb_norm2 < 1e-12:
                c_t = 0.0
                state.x_bar = x_t.detach().clone()
            else:
                c_t = max(0.0, float(torch.dot(x_t, state.x_bar).detach()))
                state.x_bar = l2_normalize_safe((1.0 - cfg.eta_x) * state.x_bar + cfg.eta_x * x_t).detach()
            state.r_rep = float(min(cfg.r_rep_max, max(0.0, cfg.rho_r * state.r_rep + c_t * c_t)))
        else:
            c_t = 0.0
            if dt_ode > 0.0:
                state.r_rep = float(max(0.0, state.r_rep * math.exp(-0.08 * dt_ode)))

        nov_eff = (max(0.0, 1.0 - c_t) if has_ext else 0.0) if novelty is None else float(novelty)

        # 2. Bounded drive & RK2/Heun SDE step
        z_prev = state.z
        a_t = torch.tensor([state.a], device=device, dtype=dtype)
        r_t = torch.tensor([state.r_rep], device=device, dtype=dtype)
        zero_self = torch.zeros(cfg.d_e, device=device, dtype=dtype)

        with torch.no_grad():
            f_drive = self.bounded_drive(z_prev, x_t, zero_self, m_vec, state.eps, a_t, r_t)
            z_pre = self.integrate_sde(
                z_prev, state.mu, f_drive, dt_total=dt_ode, enable_noise=enable_noise, generator=generator
            )

            # 3. Surprise eps_t
            if eps_override is not None:
                eps = eps_override.to(device=device, dtype=dtype).detach()
            else:
                eps = state.eps * math.exp(-0.15 * dt_ode) if dt_ode > 0.0 else state.eps

            # 4. Second-order reappraisal
            if (has_ext or eps_override is not None) and awake:
                dt_eff = min(dt_ode, cfg.dt_max)
                dz_reapp = torch.tanh(self.reappraisal_net(torch.cat([z_pre, eps, a_t], dim=-1))) * (0.4 + 0.6 * state.a)
                z_new = smooth_radial_cap(z_pre + dt_eff * dz_reapp, cfg.r_max)
            else:
                z_new = z_pre

            dz = z_new - z_prev

            # 5. Slow awake drift + maturation
            if has_ext and awake:
                state.a = float(min(1.0, max(0.0, state.a + cfg.a_step_awake * (1.0 - state.a))))
                if not cfg.disable_sleep:
                    mu_gate = float(torch.sigmoid(self.mu_awake_head(torch.cat([z_new, a_t], dim=-1))).detach())
                    state.mu = project_ball(state.mu + (cfg.eta_mu_awake * mu_gate) * (z_new - state.mu), cfg.r_mu)

            state.z = z_new.detach()
            state.eps = eps.detach()
            state.t_total_sec += dt_sec

            # 6. Metabolic Energy update (calibrated v2.1 rates)
            if not cfg.disable_metabolism:
                if not awake:
                    state.energy = float(min(1.0, max(0.0, state.energy + cfg.c_regen_sleep * dt_sec)))
                else:
                    delta_e = -cfg.c_wake_idle_drain * dt_sec - cfg.c_host * max(0.0, float(hostility))
                    state.energy = float(min(1.0, max(0.0, state.energy + delta_e)))

            # 7. Global Workspace Ignition (sleep STRICTLY suppresses ignition)
            eps_norm = float(torch.sqrt(torch.sum(eps * eps)).detach())
            d_mu_norm = float(torch.sqrt(torch.sum((z_new - state.mu) ** 2)).detach())
            ignited = False
            if update_ignition:
                state.tau_ref = max(0.0, state.tau_ref - dt_sec)
                i_drive = (
                    cfg.beta_eps * max(0.0, eps_norm - cfg.theta_eps)
                    + cfg.beta_z * max(0.0, d_mu_norm - cfg.theta_z)
                    + (cfg.beta_drift if awake else 0.0)
                )
                if cfg.lambda_i > 1e-12:
                    decay_f = math.exp(-cfg.lambda_i * dt_sec)
                    state.I = max(0.0, state.I * decay_f + (i_drive / cfg.lambda_i) * (1.0 - decay_f))
                else:
                    state.I = max(0.0, state.I + dt_sec * i_drive)
                state.theta_ign = cfg.theta_ign_base + (state.theta_ign - cfg.theta_ign_base) * math.exp(
                    -cfg.theta_ign_decay * dt_sec
                )
                if awake and state.tau_ref <= 1e-6 and state.I >= state.theta_ign:
                    ignited = True
                    state.I = 0.0
                    state.tau_ref = float(cfg.t_ref_sec)
                    state.theta_ign = state.theta_ign + cfg.delta_theta_ign

            # 8. Hormone & 8D telemetry readout
            h_t = self.compute_hormone(
                state.z,
                state.eps,
                state.energy,
                state.r_qa,
                state.v_som,
                state.r_rep,
                state.a,
                hostility=hostility,
                curiosity=curiosity,
                novelty=nov_eff,
                is_neutral_override=is_neutral_override,
            )
            state.last_h = h_t.detach()
            o_t = self.readout(state.z)

        return {
            "z": state.z.clone(),
            "z_pre": z_pre.detach().clone(),
            "dz": dz.detach().clone(),
            "mu": state.mu.clone(),
            "eps": state.eps.clone(),
            "eps_norm": eps_norm,
            "d_mu_norm": d_mu_norm,
            "o": o_t.detach().clone(),
            "h": h_t.detach().clone(),
            "energy": state.energy,
            "r_qa": state.r_qa,
            "v_som": state.v_som,
            "r_rep": state.r_rep,
            "c_t": c_t,
            "novelty": nov_eff,
            "a": state.a,
            "I": state.I,
            "theta_ign": state.theta_ign,
            "tau_ref": state.tau_ref,
            "ignited": ignited,
            "awake": awake,
        }


# ---------------------------------------------------------------------------
# 3. NeuromodBridgeV21
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class NeuromodBridgeConfigV21(NeuromodBridgeConfig):
    film_cap: float = 0.35
    tau_min: float = 0.75
    tau_span: float = 0.60  # (0.75, 1.35)


class NeuromodBridgeV21(NeuromodBridge):
    """
    Silicon Neuromodulation Bridge (v2.1):
      - Widened smooth C^inf caps on layers 14..30 (17 layers):
          |d_gamma| <= 0.35, |d_beta| <= 0.35 * sigma_l
          tau_l = 0.75 + 0.60 * sigmoid(raw_tau_l - ln(1.4)) in (0.75, 1.35)
        with exact tau_l == 1.0 at raw_tau_l == 0.
      - Strict zero-initialized output projections -> exact 0.0 diff at birth and at h_t == 0.
      - Retains rank-4 plastic sleep adapters for clean dual compatibility.
    """

    def __init__(self, cfg: NeuromodBridgeConfigV21 = NeuromodBridgeConfigV21()) -> None:
        super().__init__(cfg)
        self.cfg: NeuromodBridgeConfigV21 = cfg

    def compute_tau(self, raw_tau: torch.Tensor) -> torch.Tensor:
        """
        tau_l = 0.75 + 0.60 * sigmoid(raw_tau_l - ln(1.4))
        Exact 1.0 when raw_tau_l == 0 (computed in float32 before casting to raw_tau.dtype).
        """
        cfg = self.cfg
        raw_f = raw_tau.float()
        tau = cfg.tau_min + cfg.tau_span * torch.sigmoid(raw_f - TAU_ZERO_SHIFT_V21)
        return tau.to(raw_tau.dtype)


# ---------------------------------------------------------------------------
# 4. PrefrontalExecV21
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PrefrontalConfigV21(PrefrontalConfig):
    # Anti-over-silence calibrated veto parameters
    yield_base_bias: float = -3.40
    yield_pos_val_inhib: float = 1.40
    yield_neg_val_gain: float = 0.70
    yield_host_free_thr: float = 0.24
    yield_host_full_thr: float = 0.45
    yield_rep_free_thr: float = 0.49
    yield_rep_full_thr: float = 1.00
    yield_content_gain: float = 5.20
    yield_content_excess_gain: float = 1.30
    yield_low_e_thr: float = 0.25
    yield_low_e_gain: float = 4.20


class PrefrontalExecV21(PrefrontalExec):
    """
    Prefrontal Executive (v2.1) with anti-over-silence veto calibration:
      - Removes blanket +4.2*(1-E)^2 yield prior that caused 14/15 live mutism & 40/40 E3 saturation.
      - Positive somatic valence (X) actively inhibits <|yield|> (-1.4 * max(0, v_som)).
      - R_t > 1.0 NEVER triggers mutism.
      - Low energy boosts yield ONLY when E < 0.25 AND content is low-value/spam/hostile.
      - Rich substantive inputs stay spoken (brief reply via `max_tokens_hint`).
    """

    def __init__(self, cfg: PrefrontalConfigV21 = PrefrontalConfigV21()) -> None:
        super().__init__(cfg)
        self.cfg: PrefrontalConfigV21 = cfg

    def compute_yield_bonus(
        self,
        energy: float,
        v_som: float = 0.0,
        r_rep: float = 0.0,
        hostility: float = 0.0,
    ) -> float:
        """
        Compute calibrated additive logit bonus for `<|yield|>` silence candidate.
        Note: `R_t` is intentionally NOT an argument — `R_t > 1.0` never triggers mutism.
        """
        cfg = self.cfg
        e = max(0.0, min(1.0, float(energy)))
        h = max(0.0, float(hostility))
        r = max(0.0, min(4.0, float(r_rep)))
        v_pos = max(0.0, float(v_som))
        v_neg = max(0.0, -float(v_som))

        sev_h = max(0.0, h - cfg.yield_host_free_thr) / max(1e-6, cfg.yield_host_full_thr - cfg.yield_host_free_thr)
        sev_r = max(0.0, r - cfg.yield_rep_free_thr) / max(1e-6, cfg.yield_rep_full_thr - cfg.yield_rep_free_thr)
        sev = min(1.8, max(sev_h, sev_r) + 0.35 * min(sev_h, sev_r))
        junk_gate = min(1.0, sev)

        content_bonus = cfg.yield_content_gain * junk_gate + cfg.yield_content_excess_gain * max(0.0, sev - 1.0)
        low_e_deficit = max(0.0, (cfg.yield_low_e_thr - e) / max(1e-6, cfg.yield_low_e_thr))
        low_e_bonus = cfg.yield_low_e_gain * low_e_deficit * junk_gate
        neg_val_bonus = cfg.yield_neg_val_gain * v_neg * junk_gate
        pos_val_inhib = -cfg.yield_pos_val_inhib * v_pos

        return float(cfg.yield_base_bias + content_bonus + low_e_bonus + neg_val_bonus + pos_val_inhib)

    @staticmethod
    def max_tokens_hint(energy: float, v_som: float = 0.0, hostility: float = 0.0) -> int:
        """
        Graceful response-length hint:
          - Low energy shortens replies (28-43 tok at E=0.0-0.15) instead of mutism.
          - High energy allows fuller responses (96-140 tok at E=0.70-1.00).
        """
        e = max(0.0, min(1.0, float(energy)))
        v_pos = max(0.0, float(v_som))
        h = max(0.0, min(1.0, float(hostility)))
        base_tok = 28.0 + 100.0 * e
        adj = 12.0 * v_pos - 16.0 * h
        return int(max(24, min(140, round(base_tok + adj))))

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
        Score [M speech candidates + 1 explicit <|yield|> silence candidate] using
        v2.1 anti-over-silence veto calibration.
        """
        dev = z_t.device
        dtype = z_t.dtype

        cands = candidate_embs.unsqueeze(0) if candidate_embs.ndim == 1 else candidate_embs
        cands = cands.to(device=dev, dtype=dtype)
        m = cands.shape[0]

        all_cands = torch.cat([cands, self.yield_emb.to(device=dev, dtype=dtype).unsqueeze(0)], dim=0)
        scalars = torch.tensor([energy, r_qa, v_som, r_rep], device=dev, dtype=dtype)
        state_vec = torch.cat([z_t.flatten(), eps_t.flatten(), scalars], dim=-1)
        state_batch = state_vec.unsqueeze(0).expand(m + 1, -1)

        scores = self.score_pair(state_batch, all_cands)

        if not disable_veto:
            yield_bonus = self.compute_yield_bonus(
                energy=energy,
                v_som=v_som,
                r_rep=r_rep,
                hostility=hostility,
            )
            veto_vec = torch.zeros_like(scores)
            veto_vec[-1] = yield_bonus
            scores = scores + veto_vec

        return scores
