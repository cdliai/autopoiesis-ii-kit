#!/usr/bin/env python3
"""
Project AUTOPOIESIS II — Organ 1: Endocrine / Interoceptive Core (Pure PyTorch).

ZERO `transformers` imports. ZERO text strings inside state buffers.

Architecture:
  - Bounded 32D continuous-time SDE (z_t in R^32, ||z||_2 < R_max = 5.0).
  - Adaptive RK2/Heun + Euler-Maruyama sub-stepping (dt_max = 0.5 s, dt_wall = 0.05 s
    when ||z||_2 >= 2.8) with smooth C^inf radial cap on BOTH predictor z* and z_{n+1}.
  - Annular homeostatic field (alpha_rep=0.45 > gamma_min=0.25, gamma_max=0.85,
    gamma_wall=0.50, R_soft=3.0, R_max=5.0) + skew-symmetric circulation Omega = A - A^T.
  - Uniformly elliptic bounded diffusion sigma in [0.03, 0.10] with radial noise clipping
    ||xi||_2 <= 4.0 (0 NaN/Inf).
  - Slow temperament attractor mu_t in R^32 (||mu||_2 <= 2.0), monotonic maturation
    a_t in [0, 1], running semantic EMA x_bar in S^{1023}, repetition integrator r_rep in [0, 4.0].
  - Metabolic Energy E_t in [0, 1]: drains on speaking, regenerates on <|yield|> silence,
    and regenerates faster during sleep.
  - Inquiry-to-Answer Balance R_t = Q_t / (A_t + 1) (Karagoz 2024), target band [0.20, 0.85].
  - Global Workspace Ignition potential I_t, adaptive threshold Theta_ign, refractory timer
    tau_ref (t_ref_sec = 180.0); sleep strictly suppresses ignition.
  - 16D Hormone / Neuromodulator Vector h_t in [-1, 1]^16:
      [0:4]   cortisol / arousal
      [4:8]   dopamine / epistemic
      [8:12]  fatigue / inhibition
      [12:16] somatic_valence
    Strictly guarantees exact h_t == 0 when is_neutral_override=True (or via zero_hormone()).
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

READOUT_NAMES: List[str] = [
    "curiosity",
    "tension",
    "epistemic_doubt",
    "warmth",
    "fatigue",
    "irony",
    "self_coherence",
    "awe_uncertainty",
]
READOUT_INDEX: Dict[str, int] = {name: i for i, name in enumerate(READOUT_NAMES)}

HORMONE_GROUPS: Dict[str, Tuple[int, int]] = {
    "cortisol_arousal": (0, 4),
    "dopamine_epistemic": (4, 8),
    "fatigue_inhibition": (8, 12),
    "somatic_valence": (12, 16),
}

STATE_MAGIC = b"AUTOS201"
STATE_VERSION = 1
_HEADER_FMT = "<8sIIII14f"


@dataclass(frozen=True)
class EndocrineConfig:
    d_z: int = 32
    d_e: int = 1024
    d_o: int = 8
    d_h: int = 16
    hidden_dim: int = 128

    # Continuous-time SDE bounds
    dt_max: float = 0.5
    dt_wall: float = 0.05
    wall_substep_r: float = 2.8
    f_max: float = 1.6
    r_mu: float = 2.0
    r_soft: float = 3.0
    r_max: float = 5.0
    alpha_rep: float = 0.45
    r_0: float = 0.75
    gamma_min: float = 0.25
    gamma_max: float = 0.85
    gamma_wall: float = 0.50
    sigma_min: float = 0.03
    sigma_max: float = 0.10
    noise_clip: float = 4.0
    birth_mu_std: float = 0.02
    a_birth: float = 0.02

    # Repetition / EMA semantic prototype
    rho_r: float = 0.72
    r_rep_max: float = 4.0
    eta_x: float = 0.30

    # Metabolic Energy E_t in [0, 1]
    e_birth: float = 0.85
    c_tok: float = 0.0012          # energy cost per spoken token
    c_host: float = 0.06           # extra energy cost per unit hostility
    c_regen_yield: float = 0.008   # energy regen per second of <|yield|> silence
    c_regen_sleep: float = 0.025   # faster energy regen per second of sleep
    c_wake_idle_drain: float = 0.000012  # gentle wake basal metabolism (~0.69/16h if no yield)

    # Inquiry-to-Answer Balance R_t = Q_t / (A_t + 1) (Karagoz 2024)
    qa_decay: float = 0.92
    r_qa_low: float = 0.20
    r_qa_high: float = 0.85

    # Sleep / maturation plasticity
    eta_0_sleep: float = 0.25
    eta_mu_awake: float = 0.012
    a_step_awake: float = 0.002
    a_step_sleep: float = 0.03

    # Global Workspace Ignition
    beta_eps: float = 0.008
    theta_eps: float = 0.65
    beta_z: float = 0.005
    theta_z: float = 1.35
    beta_drift: float = 0.0014
    lambda_i: float = 0.0010
    theta_ign_base: float = 1.10
    delta_theta_ign: float = 0.35
    theta_ign_decay: float = 0.0004
    t_ref_sec: float = 180.0

    # Runtime ablation flags
    disable_reentrant: bool = False
    disable_metabolism: bool = False
    disable_sleep: bool = False
    disable_hormone: bool = False


def smooth_radial_cap(x: torch.Tensor, cap: float = 5.0, power: int = 6) -> torch.Tensor:
    """Smooth C^inf radial cap mapping R^d -> open ball B(0, cap) strictly."""
    norm = torch.sqrt(torch.sum(x * x, dim=-1, keepdim=True) + 1e-16)
    cap_t = norm.new_tensor(float(cap))
    m = torch.maximum(norm, cap_t)
    ratio_n = norm / m
    ratio_c = cap_t / m
    denom = m * torch.pow(ratio_n.pow(power) + ratio_c.pow(power), 1.0 / float(power))
    scale = cap_t / (denom + 1e-12)
    return x * scale


def smooth_radial_cap_l2(x: torch.Tensor, cap: float = 1.6) -> torch.Tensor:
    """Smooth bounded drive cap: cap * x / sqrt(cap^2 + ||x||^2)."""
    n2 = torch.sum(x * x, dim=-1, keepdim=True)
    return x * (float(cap) / torch.sqrt(float(cap * cap) + n2 + 1e-16))


def project_ball(x: torch.Tensor, radius: float) -> torch.Tensor:
    """Euclidean projection onto closed ball B(0, radius)."""
    norm = torch.sqrt(torch.sum(x * x, dim=-1, keepdim=True) + 1e-16)
    scale = torch.clamp(float(radius) / (norm + 1e-12), max=1.0)
    return x * scale


def l2_normalize_safe(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    n2 = torch.sum(x * x, dim=-1, keepdim=True)
    norm = torch.sqrt(n2 + eps * eps)
    active = (n2 > 1e-12).to(x.dtype)
    return (x / norm) * active


def clip_gaussian_noise(xi: torch.Tensor, clip_norm: float = 4.0) -> torch.Tensor:
    """Radial clipping ||xi||_2 <= clip_norm (avoids R^32 rejection bottleneck)."""
    norm = torch.linalg.vector_norm(xi, ord=2, dim=-1, keepdim=True)
    scale = torch.clamp(float(clip_norm) / (norm + 1e-8), max=1.0)
    return xi * scale


@dataclass
class EndocrineState:
    """Pure numeric, non-textual binary state for Organ 1 (ZERO text strings)."""

    z: torch.Tensor       # [32]
    mu: torch.Tensor      # [32]
    a: float              # maturation in [0, 1]
    x_bar: torch.Tensor   # [1024] running semantic EMA in S^{1023}
    r_rep: float          # repetition integrator in [0, 4.0]
    eps: torch.Tensor     # [32] last self-surprise vector
    energy: float         # metabolic energy E_t in [0, 1]
    q_ema: float          # rolling inquiry count EMA Q_t >= 0
    a_ema: float          # rolling answer count EMA A_t >= 0
    v_som: float          # last trivalent somatic valence scalar in [-1, 1]
    I: float              # global workspace ignition potential >= 0
    theta_ign: float      # adaptive ignition threshold >= theta_ign_base
    tau_ref: float        # refractory lock timer >= 0 (seconds)
    t_total_sec: float    # cumulative lifetime (seconds)
    last_h: torch.Tensor  # [16] last emitted hormone vector in [-1, 1]^16

    @property
    def r_qa(self) -> float:
        """Karagoz (2024) Inquiry-to-Answer balance R_t = Q_t / (A_t + 1)."""
        return float(self.q_ema / (self.a_ema + 1.0))

    @staticmethod
    def birth(
        cfg: EndocrineConfig = EndocrineConfig(),
        seed: Optional[int] = None,
        device: Union[str, torch.device] = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "EndocrineState":
        gen = None
        if seed is not None:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(seed))
        mu0 = torch.randn((cfg.d_z,), generator=gen, dtype=dtype) * cfg.birth_mu_std
        mu0 = project_ball(mu0, cfg.r_mu).to(device)
        return EndocrineState(
            z=mu0.clone(),
            mu=mu0.clone(),
            a=float(cfg.a_birth),
            x_bar=torch.zeros((cfg.d_e,), device=device, dtype=dtype),
            r_rep=0.0,
            eps=torch.zeros((cfg.d_z,), device=device, dtype=dtype),
            energy=float(cfg.e_birth),
            q_ema=0.5,
            a_ema=0.5,
            v_som=0.0,
            I=0.0,
            theta_ign=float(cfg.theta_ign_base),
            tau_ref=0.0,
            t_total_sec=0.0,
            last_h=torch.zeros((cfg.d_h,), device=device, dtype=dtype),
        )

    def clone(self) -> "EndocrineState":
        return EndocrineState(
            z=self.z.clone(),
            mu=self.mu.clone(),
            a=float(self.a),
            x_bar=self.x_bar.clone(),
            r_rep=float(self.r_rep),
            eps=self.eps.clone(),
            energy=float(self.energy),
            q_ema=float(self.q_ema),
            a_ema=float(self.a_ema),
            v_som=float(self.v_som),
            I=float(self.I),
            theta_ign=float(self.theta_ign),
            tau_ref=float(self.tau_ref),
            t_total_sec=float(self.t_total_sec),
            last_h=self.last_h.clone(),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "z": self.z.detach().clone(),
            "mu": self.mu.detach().clone(),
            "a": float(self.a),
            "x_bar": self.x_bar.detach().clone(),
            "r_rep": float(self.r_rep),
            "eps": self.eps.detach().clone(),
            "energy": float(self.energy),
            "q_ema": float(self.q_ema),
            "a_ema": float(self.a_ema),
            "v_som": float(self.v_som),
            "I": float(self.I),
            "theta_ign": float(self.theta_ign),
            "tau_ref": float(self.tau_ref),
            "t_total_sec": float(self.t_total_sec),
            "last_h": self.last_h.detach().clone(),
        }

    @classmethod
    def from_dict(
        cls,
        buf: Dict[str, Any],
        device: Union[str, torch.device] = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "EndocrineState":
        return cls(
            z=buf["z"].detach().to(device=device, dtype=dtype).clone(),
            mu=buf["mu"].detach().to(device=device, dtype=dtype).clone(),
            a=float(buf["a"]),
            x_bar=buf["x_bar"].detach().to(device=device, dtype=dtype).clone(),
            r_rep=float(buf["r_rep"]),
            eps=buf["eps"].detach().to(device=device, dtype=dtype).clone(),
            energy=float(buf["energy"]),
            q_ema=float(buf["q_ema"]),
            a_ema=float(buf["a_ema"]),
            v_som=float(buf["v_som"]),
            I=float(buf["I"]),
            theta_ign=float(buf["theta_ign"]),
            tau_ref=float(buf["tau_ref"]),
            t_total_sec=float(buf["t_total_sec"]),
            last_h=buf["last_h"].detach().to(device=device, dtype=dtype).clone(),
        )

    def to_bytes(self) -> bytes:
        header = struct.pack(
            _HEADER_FMT,
            STATE_MAGIC,
            STATE_VERSION,
            int(self.z.numel()),
            int(self.x_bar.numel()),
            int(self.last_h.numel()),
            float(self.a),
            float(self.r_rep),
            float(self.energy),
            float(self.q_ema),
            float(self.a_ema),
            float(self.v_som),
            float(self.I),
            float(self.theta_ign),
            float(self.tau_ref),
            float(self.t_total_sec),
            0.0,
            0.0,
            0.0,
            0.0,
        )
        chunks = [header]
        for t in (self.z, self.mu, self.x_bar, self.eps, self.last_h):
            t_cpu = t.detach().to(device="cpu", dtype=torch.float32).contiguous()
            chunks.append(t_cpu.numpy().astype("<f4", copy=False).tobytes())
        body = b"".join(chunks)
        return body + hashlib.sha256(body).digest()

    @classmethod
    def from_bytes(
        cls,
        data: bytes,
        device: Union[str, torch.device] = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "EndocrineState":
        header_size = struct.calcsize(_HEADER_FMT)
        if len(data) < header_size + 32:
            raise ValueError(f"Buffer too short for EndocrineState: {len(data)} bytes")
        body, digest = data[:-32], data[-32:]
        if digest != hashlib.sha256(body).digest():
            raise ValueError("EndocrineState SHA-256 integrity check failed")

        fields = struct.unpack(_HEADER_FMT, body[:header_size])
        magic, ver, d_z, d_e, d_h = fields[:5]
        a, r_rep, energy, q_ema, a_ema, v_som, ign, theta_ign, tau_ref, t_total_sec = fields[5:15]
        if magic != STATE_MAGIC:
            raise ValueError(f"Invalid EndocrineState magic: {magic!r}")
        if ver != STATE_VERSION:
            raise ValueError(f"Unsupported EndocrineState version: {ver}")

        specs = [
            ("z", (d_z,)),
            ("mu", (d_z,)),
            ("x_bar", (d_e,)),
            ("eps", (d_z,)),
            ("last_h", (d_h,)),
        ]
        expected_bytes = sum(math.prod(s) * 4 for _, s in specs)
        payload = memoryview(body)[header_size:]
        if len(payload) != expected_bytes:
            raise ValueError(f"Payload size mismatch: got {len(payload)}, expected {expected_bytes}")

        offset = 0
        out: Dict[str, torch.Tensor] = {}
        for name, shape in specs:
            nb = math.prod(shape) * 4
            arr = bytearray(payload[offset : offset + nb])
            out[name] = torch.frombuffer(arr, dtype=torch.float32).clone().reshape(shape).to(device=device, dtype=dtype)
            offset += nb

        return cls(
            z=out["z"],
            mu=out["mu"],
            a=float(a),
            x_bar=out["x_bar"],
            r_rep=float(r_rep),
            eps=out["eps"],
            energy=float(energy),
            q_ema=float(q_ema),
            a_ema=float(a_ema),
            v_som=float(v_som),
            I=float(ign),
            theta_ign=float(theta_ign),
            tau_ref=float(tau_ref),
            t_total_sec=float(t_total_sec),
            last_h=out["last_h"],
        )


class EndocrineCore(nn.Module):
    """
    Organ 1: Continuous-time 32D interoceptive core + metabolic energy + R_t balance
    + Global Workspace Ignition + 16D hormone / neuromodulator vector.
    """

    def __init__(self, cfg: EndocrineConfig = EndocrineConfig()) -> None:
        super().__init__()
        self.cfg = cfg
        d_z, d_e, d_o, d_h, h = cfg.d_z, cfg.d_e, cfg.d_o, cfg.d_h, cfg.hidden_dim

        # External drive (strictly zero when u_ext == 0, bias=False)
        self.ext_gate = nn.Sequential(
            nn.Linear(d_z + d_e + 2, h, bias=False),
            nn.SiLU(),
            nn.Linear(h, d_z, bias=False),
        )
        # Re-entrant self-perception drive (strictly zero when u_self == 0)
        self.self_branch = nn.Sequential(
            nn.Linear(d_e, h, bias=False),
            nn.SiLU(),
            nn.Linear(h, d_z, bias=False),
        )
        # Internal drive from [z, m_som, eps_prev, a, r_rep]
        self.int_branch = nn.Sequential(
            nn.Linear(d_z * 3 + 2, h),
            nn.SiLU(),
            nn.Linear(h, d_z),
        )
        nn.init.normal_(self.ext_gate[-1].weight, std=0.05)
        nn.init.normal_(self.self_branch[-1].weight, std=0.04)
        nn.init.normal_(self.int_branch[-1].weight, std=0.02)
        nn.init.zeros_(self.int_branch[-1].bias)

        # Homeostatic damping gate g_tilde(z) (low initial bias -> annular orbit)
        self.damp_net = nn.Sequential(
            nn.Linear(d_z, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.damp_net[-1].weight)
        nn.init.constant_(self.damp_net[-1].bias, -1.6)

        # Skew-symmetric intrinsic circulation Omega_theta = A - A^T
        self.A_omega = nn.Parameter(torch.randn(d_z, d_z) * 0.08)

        # Uniformly elliptic diffusion sigma in [sigma_min, sigma_max]
        self.sigma_net = nn.Sequential(
            nn.Linear(d_z, 32),
            nn.SiLU(),
            nn.Linear(32, d_z),
        )
        nn.init.zeros_(self.sigma_net[-1].weight)
        nn.init.constant_(self.sigma_net[-1].bias, -0.5)

        # Second-order reappraisal
        self.reappraisal_net = nn.Sequential(
            nn.Linear(d_z * 2 + 1, 64),
            nn.SiLU(),
            nn.Linear(64, d_z),
        )
        nn.init.normal_(self.reappraisal_net[-1].weight, std=0.04)
        nn.init.zeros_(self.reappraisal_net[-1].bias)

        # Awake temperament plasticity gate
        self.mu_awake_head = nn.Linear(d_z + 1, 1)
        nn.init.zeros_(self.mu_awake_head.weight)
        nn.init.zeros_(self.mu_awake_head.bias)

        # Somatic gain
        self.som_gain = nn.Parameter(torch.tensor(0.50))

        # 8D observable telemetry readout o(t) = tanh(W_obs z + b_obs)
        self.readout_head = nn.Linear(d_z, d_o)
        nn.init.orthogonal_(self.readout_head.weight, gain=1.2)
        nn.init.zeros_(self.readout_head.bias)

        # 16D Hormone / Neuromodulator smooth mapper:
        # input: [z(32), eps(32), energy(1), r_qa(1), qa_dev(1), v_som(1), r_rep(1), a(1), hostility(1)] = 71
        h_in_dim = d_z * 2 + 7
        self.hormone_net = nn.Sequential(
            nn.Linear(h_in_dim, 64),
            nn.SiLU(),
            nn.Linear(64, d_h),
        )
        nn.init.normal_(self.hormone_net[-1].weight, std=0.06)
        nn.init.zeros_(self.hormone_net[-1].bias)

        # Structured direct linear biases into the 4 hormone groups for clean interpretability
        # [cortisol (0:4), dopamine (4:8), fatigue (8:12), somatic_valence (12:16)]
        self.register_buffer("_grp_energy_sign", torch.tensor(
            [0.35, 0.35, 0.35, 0.35,   # low energy slightly raises arousal/cortisol
             0.10, 0.10, 0.10, 0.10,
             -1.10, -1.10, -1.10, -1.10,  # low energy strongly raises fatigue/inhibition
             0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32,
        ))
        self.register_buffer("_grp_host_sign", torch.tensor(
            [1.0, 1.0, 1.0, 1.0,
             -0.3, -0.3, -0.3, -0.3,
             0.25, 0.25, 0.25, 0.25,
             -0.8, -0.8, -0.8, -0.8],
            dtype=torch.float32,
        ))
        self.register_buffer("_grp_rep_sign", torch.tensor(
            [0.25, 0.25, 0.25, 0.25,
             -0.45, -0.45, -0.45, -0.45,
             0.45, 0.45, 0.45, 0.45,
             -0.25, -0.25, -0.25, -0.25],
            dtype=torch.float32,
        ))
        self.register_buffer("_grp_val_sign", torch.tensor(
            [-0.25, -0.25, -0.25, -0.25,
             0.30, 0.30, 0.30, 0.30,
             -0.15, -0.15, -0.15, -0.15,
             1.20, 1.20, 1.20, 1.20],
            dtype=torch.float32,
        ))
        self.register_buffer("_grp_eps_sign", torch.tensor(
            [0.35, 0.35, 0.35, 0.35,
             0.90, 0.90, 0.90, 0.90,
             -0.10, -0.10, -0.10, -0.10,
             0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32,
        ))

    # ------------------------------------------------------------------
    # Primitives
    # ------------------------------------------------------------------
    def zero_hormone(
        self,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Exact resting baseline zero hormone vector for strict neutral preservation."""
        dev = device if device is not None else self.A_omega.device
        return torch.zeros((self.cfg.d_h,), device=dev, dtype=dtype)

    def omega_matrix(self) -> torch.Tensor:
        return self.A_omega - self.A_omega.transpose(-1, -2)

    def gamma_field(self, z: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        gate = torch.sigmoid(self.damp_net(z))
        z2 = torch.sum(z * z, dim=-1, keepdim=True)
        wall = F.softplus(z2 - cfg.r_soft * cfg.r_soft)
        return cfg.gamma_min + (cfg.gamma_max - cfg.gamma_min) * gate + cfg.gamma_wall * wall

    def homeostatic_field(self, z: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        delta = z - mu
        d2 = torch.sum(delta * delta, dim=-1, keepdim=True)
        rep = cfg.alpha_rep * torch.exp(-d2 / (2.0 * cfg.r_0 * cfg.r_0))
        gamma = self.gamma_field(z)
        omega = self.omega_matrix()
        circ = torch.matmul(delta, omega.transpose(-1, -2))
        return (rep - gamma) * delta + circ

    def diffusion_scale(self, z: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        return cfg.sigma_min + (cfg.sigma_max - cfg.sigma_min) * torch.sigmoid(self.sigma_net(z))

    def bounded_drive(
        self,
        z: torch.Tensor,
        u_ext: torch.Tensor,
        u_self: torch.Tensor,
        m_som: torch.Tensor,
        eps_prev: torch.Tensor,
        a: torch.Tensor,
        r_rep: torch.Tensor,
    ) -> torch.Tensor:
        cfg = self.cfg
        ext_norm2 = torch.sum(u_ext * u_ext, dim=-1, keepdim=True)
        ext_mask = (ext_norm2 > 1e-12).to(z.dtype)
        ext_in = torch.cat([z * ext_mask, u_ext, a * ext_mask, r_rep * ext_mask], dim=-1)
        f_ext = self.ext_gate(ext_in) * ext_mask

        if cfg.disable_reentrant:
            f_self = torch.zeros_like(z)
        else:
            self_norm2 = torch.sum(u_self * u_self, dim=-1, keepdim=True)
            self_mask = (self_norm2 > 1e-12).to(z.dtype)
            f_self = self.self_branch(u_self) * self_mask

        m_eff = m_som * F.softplus(self.som_gain)
        int_in = torch.cat([z, m_eff, eps_prev, a, r_rep], dim=-1)
        f_int = self.int_branch(int_in) * ext_mask + (0.15 * m_eff + 0.08 * eps_prev) * (1.0 - ext_mask)
        return smooth_radial_cap_l2(f_ext + f_self + f_int, cfg.f_max)

    def readout(self, z: torch.Tensor) -> torch.Tensor:
        """8D observable telemetry readout o(t) in [-1, 1]^8."""
        return torch.tanh(self.readout_head(z))

    def _qa_deviation(self, r_qa: float) -> float:
        cfg = self.cfg
        if r_qa < cfg.r_qa_low:
            return float(r_qa - cfg.r_qa_low)
        if r_qa > cfg.r_qa_high:
            return float(r_qa - cfg.r_qa_high)
        return 0.0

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
        is_neutral_override: bool = False,
    ) -> torch.Tensor:
        """
        Smoothly maps interoceptive state into h_t in [-1, 1]^16:
          [0:4]   cortisol / arousal
          [4:8]   dopamine / epistemic
          [8:12]  fatigue / inhibition
          [12:16] somatic_valence

        Guarantees EXACT zero tensor when is_neutral_override=True or cfg.disable_hormone=True.
        """
        if is_neutral_override or self.cfg.disable_hormone:
            return self.zero_hormone(device=z.device, dtype=z.dtype)

        device = z.device
        dtype = z.dtype
        e_def = float(max(0.0, min(1.0, 1.0 - energy)))
        qa_dev = self._qa_deviation(r_qa)
        eps_n = torch.linalg.vector_norm(eps, ord=2).clamp(0.0, 5.0)
        v_clamped = float(max(-1.0, min(1.0, v_som)))
        r_norm = float(max(0.0, min(1.0, r_rep / self.cfg.r_rep_max)))
        h_clamped = float(max(0.0, min(2.0, hostility)))

        scalars = torch.tensor(
            [energy, r_qa, qa_dev, v_clamped, r_rep, a, h_clamped],
            device=device,
            dtype=dtype,
        )
        feat = torch.cat([z, eps, scalars], dim=-1)
        mlp_raw = self.hormone_net(feat)

        structured = (
            self._grp_energy_sign.to(device=device, dtype=dtype) * (e_def - 0.15)
            + self._grp_host_sign.to(device=device, dtype=dtype) * h_clamped
            + self._grp_rep_sign.to(device=device, dtype=dtype) * r_norm
            + self._grp_val_sign.to(device=device, dtype=dtype) * v_clamped
            + self._grp_eps_sign.to(device=device, dtype=dtype) * (eps_n / 2.0)
        )
        return torch.tanh(0.55 * mlp_raw + structured)

    # ------------------------------------------------------------------
    # Adaptive RK2/Heun + Euler-Maruyama SDE integrator
    # ------------------------------------------------------------------
    def integrate_sde(
        self,
        z_start: torch.Tensor,
        mu: torch.Tensor,
        f_drive: torch.Tensor,
        dt_total: float,
        enable_noise: bool = True,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        cfg = self.cfg
        if dt_total <= 0.0:
            return smooth_radial_cap(z_start, cfg.r_max)

        z = smooth_radial_cap(z_start, cfg.r_max)
        t_rem = float(dt_total)
        max_steps = max(16, int(math.ceil(dt_total / cfg.dt_wall)) + 4)
        steps_done = 0

        # Cache omega matrix outside substep loop for fast CPU 24h runs
        omega_t = self.omega_matrix().transpose(-1, -2)
        inv_2r02 = 1.0 / (2.0 * cfg.r_0 * cfg.r_0)
        r_soft2 = cfg.r_soft * cfg.r_soft
        g_span = cfg.gamma_max - cfg.gamma_min

        def _drift(zv: torch.Tensor) -> torch.Tensor:
            delta = zv - mu
            d2 = torch.sum(delta * delta, dim=-1, keepdim=True)
            rep = cfg.alpha_rep * torch.exp(-d2 * inv_2r02)
            gate = torch.sigmoid(self.damp_net(zv))
            z2 = torch.sum(zv * zv, dim=-1, keepdim=True)
            wall = F.softplus(z2 - r_soft2)
            gamma = cfg.gamma_min + g_span * gate + cfg.gamma_wall * wall
            circ = torch.matmul(delta, omega_t)
            return f_drive + (rep - gamma) * delta + circ

        while t_rem > 1e-9 and steps_done < max_steps:
            r_cur = float(torch.sqrt(torch.sum(z * z)).detach())
            dt_cap = cfg.dt_wall if r_cur >= cfg.wall_substep_r else cfg.dt_max
            h = min(t_rem, dt_cap)

            d1 = _drift(z)
            z_star = smooth_radial_cap(z + h * d1, cfg.r_max)
            d2 = _drift(z_star)
            z_next = z + (0.5 * h) * (d1 + d2)

            if enable_noise:
                sigma = cfg.sigma_min + (cfg.sigma_max - cfg.sigma_min) * torch.sigmoid(self.sigma_net(z))
                if generator is not None:
                    xi = torch.randn(z.shape, generator=generator, dtype=z.dtype).to(z.device)
                else:
                    xi = torch.randn_like(z)
                xi = clip_gaussian_noise(xi, cfg.noise_clip)
                z_next = z_next + math.sqrt(h) * sigma * xi

            z = smooth_radial_cap(z_next, cfg.r_max)
            t_rem -= h
            steps_done += 1

        return z

    # ------------------------------------------------------------------
    # Public stepping API
    # ------------------------------------------------------------------
    def register_qa(
        self,
        state: EndocrineState,
        n_questions: float = 0.0,
        n_answers: float = 0.0,
    ) -> float:
        """Update rolling EMA of questioning (Q_t) vs answering (A_t); return R_t = Q_t / (A_t + 1)."""
        d = self.cfg.qa_decay
        state.q_ema = float(max(0.0, d * state.q_ema + max(0.0, float(n_questions))))
        state.a_ema = float(max(0.0, d * state.a_ema + max(0.0, float(n_answers))))
        return state.r_qa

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
        enable_noise: bool = True,
        generator: Optional[torch.Generator] = None,
        update_ignition: bool = True,
        is_neutral_override: bool = False,
        dt_ode_scale: float = 1.0,
    ) -> Dict[str, Any]:
        """Advance endocrine/interoceptive core by dt_sec seconds."""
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

        if m_som is None:
            m_vec = torch.zeros(cfg.d_z, device=device, dtype=dtype)
        else:
            m_vec = m_som.to(device=device, dtype=dtype)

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

            # 3. Surprise eps_t (injected from blinded Organ 4 if provided, else decayed residual)
            if eps_override is not None:
                eps = eps_override.to(device=device, dtype=dtype).detach()
            else:
                eps = state.eps * math.exp(-0.15 * dt_ode) if dt_ode > 0.0 else state.eps

            # 4. Second-order re-appraisal when external event or surprise override arrives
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

            # 6. Metabolic Energy update
            if not cfg.disable_metabolism:
                if not awake:
                    state.energy = float(min(1.0, max(0.0, state.energy + cfg.c_regen_sleep * dt_sec)))
                else:
                    delta_e = -cfg.c_wake_idle_drain * dt_sec - cfg.c_host * max(0.0, float(hostility))
                    state.energy = float(min(1.0, max(0.0, state.energy + delta_e)))

            # 7. Global Workspace Ignition (sleep STRICTLY suppresses ignition!)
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
            "a": state.a,
            "I": state.I,
            "theta_ign": state.theta_ign,
            "tau_ref": state.tau_ref,
            "ignited": ignited,
            "awake": awake,
        }

    def step_speech(
        self,
        state: EndocrineState,
        n_tokens: int,
        hostility: float = 0.0,
        u_self: Optional[torch.Tensor] = None,
        dt_speech: float = 1.5,
        enable_noise: bool = True,
        generator: Optional[torch.Generator] = None,
        is_neutral_override: bool = False,
    ) -> Dict[str, Any]:
        """Drain metabolic energy on speaking and optionally process self-echo."""
        cfg = self.cfg
        n_tok = max(0, int(n_tokens))
        host = max(0.0, float(hostility))
        e_before = state.energy
        if not cfg.disable_metabolism:
            drain = cfg.c_tok * float(n_tok) + cfg.c_host * host
            state.energy = float(min(1.0, max(0.0, state.energy - drain)))

        echo_res: Optional[Dict[str, Any]] = None
        if u_self is not None:
            echo_res = self.step_self_echo(
                state,
                u_self=u_self,
                dt_speech=dt_speech,
                enable_noise=enable_noise,
                generator=generator,
                is_neutral_override=is_neutral_override,
            )
        else:
            state.t_total_sec += max(0.0, float(dt_speech))
            with torch.no_grad():
                state.last_h = self.compute_hormone(
                    state.z,
                    state.eps,
                    state.energy,
                    state.r_qa,
                    state.v_som,
                    state.r_rep,
                    state.a,
                    hostility=host,
                    is_neutral_override=is_neutral_override,
                ).detach()

        return {
            "energy_before": e_before,
            "energy": state.energy,
            "energy_delta": state.energy - e_before,
            "n_tokens": n_tok,
            "hostility": host,
            "h": state.last_h.clone(),
            "o": self.readout(state.z).detach().clone(),
            "echo": echo_res,
        }

    def step_yield(
        self,
        state: EndocrineState,
        dt_sec: float = 2.0,
        enable_noise: bool = True,
        generator: Optional[torch.Generator] = None,
        is_neutral_override: bool = False,
    ) -> Dict[str, Any]:
        """Voluntary silence <|yield|>: regenerates metabolic energy and ticks quietly."""
        cfg = self.cfg
        dt_eff = max(0.0, float(dt_sec))
        e_before = state.energy
        res = self.step_tick(
            state,
            u_ext=None,
            dt_sec=dt_eff,
            awake=True,
            hostility=0.0,
            enable_noise=enable_noise,
            generator=generator,
            update_ignition=True,
            is_neutral_override=is_neutral_override,
        )
        if not cfg.disable_metabolism:
            # Add yield regen on top (undoing tiny idle drain so net is +c_regen_yield * dt_eff)
            state.energy = float(min(1.0, max(0.0, e_before + cfg.c_regen_yield * dt_eff)))
            with torch.no_grad():
                res["h"] = self.compute_hormone(
                    state.z,
                    state.eps,
                    state.energy,
                    state.r_qa,
                    state.v_som,
                    state.r_rep,
                    state.a,
                    hostility=0.0,
                    is_neutral_override=is_neutral_override,
                ).detach()
                state.last_h = res["h"].clone()
            res["energy"] = state.energy
        res["energy_before"] = e_before
        res["energy_delta"] = state.energy - e_before
        res["yielded"] = True
        return res

    def step_self_echo(
        self,
        state: EndocrineState,
        u_self: torch.Tensor,
        dt_speech: float = 1.5,
        enable_noise: bool = True,
        generator: Optional[torch.Generator] = None,
        is_neutral_override: bool = False,
    ) -> Dict[str, Any]:
        """Re-entrant self-perception loop for own generated utterance / inner thought."""
        cfg = self.cfg
        if cfg.disable_reentrant:
            return {
                "z": state.z.clone(),
                "dz": torch.zeros_like(state.z),
                "eps": state.eps.clone(),
                "eps_norm": float(torch.linalg.vector_norm(state.eps, ord=2).detach()),
                "h": state.last_h.clone(),
                "o": self.readout(state.z).detach().clone(),
                "skipped": True,
            }

        device = state.z.device
        dtype = state.z.dtype
        dt_speech = max(0.05, float(dt_speech))
        u_s = l2_normalize_safe(u_self.to(device=device, dtype=dtype))
        z_prev = state.z
        zero_ext = torch.zeros(cfg.d_e, device=device, dtype=dtype)
        zero_m = torch.zeros(cfg.d_z, device=device, dtype=dtype)
        a_t = torch.tensor([state.a], device=device, dtype=dtype)
        r_t = torch.tensor([state.r_rep], device=device, dtype=dtype)

        with torch.no_grad():
            f_drive = self.bounded_drive(z_prev, zero_ext, u_s, zero_m, state.eps, a_t, r_t)
            z_pre = self.integrate_sde(
                z_prev, state.mu, f_drive, dt_total=dt_speech, enable_noise=enable_noise, generator=generator
            )
            eps = z_pre - z_prev
            dt_eff = min(dt_speech, cfg.dt_max)
            dz_reapp = torch.tanh(self.reappraisal_net(torch.cat([z_pre, eps, a_t], dim=-1))) * (0.4 + 0.6 * state.a)
            z_new = smooth_radial_cap(z_pre + dt_eff * dz_reapp, cfg.r_max)
            dz = z_new - z_prev
            state.z = z_new.detach()
            state.eps = eps.detach()
            state.t_total_sec += dt_speech
            h_t = self.compute_hormone(
                state.z,
                state.eps,
                state.energy,
                state.r_qa,
                state.v_som,
                state.r_rep,
                state.a,
                hostility=0.0,
                is_neutral_override=is_neutral_override,
            )
            state.last_h = h_t.detach()
            o_t = self.readout(state.z)

        return {
            "z": state.z.clone(),
            "dz": dz.detach().clone(),
            "eps": state.eps.clone(),
            "eps_norm": float(torch.linalg.vector_norm(eps, ord=2).detach()),
            "h": h_t.detach().clone(),
            "o": o_t.detach().clone(),
            "skipped": False,
        }

    def sleep_relax(
        self,
        state: EndocrineState,
        replay_vec: Optional[torch.Tensor] = None,
        dt_sleep_sec: float = 3600.0,
    ) -> Dict[str, Any]:
        """
        Sleep relaxation & critical-period temperament update:
          - Suppresses ignition strictly (drains I_t, relaxes Theta_ign, decrements tau_ref).
          - Fast metabolic energy regeneration (+c_regen_sleep * dt_sleep_sec).
          - Shifts mu_t irreversibly along replay_vec with decaying critical-period plasticity.
          - Advances maturation a_t monotonically.
          - Relaxes z_t toward updated mu_t and zeroes eps_t.
        """
        cfg = self.cfg
        dt_s = max(0.0, float(dt_sleep_sec))
        e_before = state.energy
        mu_before = state.mu.clone()

        if cfg.disable_sleep:
            state.t_total_sec += dt_s
            state.tau_ref = max(0.0, state.tau_ref - dt_s)
            state.I = max(0.0, state.I * math.exp(-cfg.lambda_i * dt_s))
            return {
                "mu_shift": 0.0,
                "a": state.a,
                "energy_before": e_before,
                "energy": state.energy,
                "ignited": False,
                "skipped": True,
            }

        with torch.no_grad():
            if replay_vec is not None:
                rv = replay_vec.to(device=state.mu.device, dtype=state.mu.dtype)
                eta_sleep = cfg.eta_0_sleep * (1.0 - 0.5 * state.a)
                state.mu = project_ball(state.mu + eta_sleep * rv, cfg.r_mu).detach()

            state.a = float(min(1.0, max(state.a, state.a + cfg.a_step_sleep * (1.0 - state.a))))
            state.z = smooth_radial_cap(state.z + 0.55 * (state.mu - state.z), cfg.r_max).detach()
            state.eps = torch.zeros_like(state.eps)
            state.I = max(0.0, state.I * math.exp(-cfg.lambda_i * dt_s))
            state.tau_ref = max(0.0, state.tau_ref - dt_s)
            state.theta_ign = cfg.theta_ign_base + (state.theta_ign - cfg.theta_ign_base) * math.exp(
                -cfg.theta_ign_decay * dt_s
            )
            if not cfg.disable_metabolism:
                state.energy = float(min(1.0, max(0.0, state.energy + cfg.c_regen_sleep * dt_s)))
            state.t_total_sec += dt_s
            state.last_h = self.zero_hormone(device=state.z.device, dtype=state.z.dtype)

        mu_shift = float(torch.linalg.vector_norm(state.mu - mu_before, ord=2).detach())
        return {
            "mu_shift": mu_shift,
            "a": state.a,
            "energy_before": e_before,
            "energy": state.energy,
            "ignited": False,
            "skipped": False,
        }

    # ------------------------------------------------------------------
    # State buffer serialization (ZERO text strings)
    # ------------------------------------------------------------------
    def state_dict_buffer(self, state: EndocrineState) -> Dict[str, Any]:
        """Return pure numeric state buffer dict (zero text values)."""
        return state.to_dict()

    def load_state_buffer(
        self,
        buf: Union[Dict[str, Any], bytes],
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
    ) -> EndocrineState:
        """Restore EndocrineState from either state_dict_buffer() dict or raw bytes."""
        dev = device if device is not None else self.A_omega.device
        if isinstance(buf, (bytes, bytearray)):
            return EndocrineState.from_bytes(bytes(buf), device=dev, dtype=dtype)
        return EndocrineState.from_dict(buf, device=dev, dtype=dtype)
