#!/usr/bin/env python3
"""
Project AUTOPOIESIS II — Release 3-Band 24/7 Living Daemon v2.0.

Default port: 8092 (strictly separate from v1.0 daemon port 8091).

Architecture:
  - Band 1 (CPU 24/7 background loop, 0.5-1.0 Hz):
      Continuous-time SDE EndocrineCore.step_tick(), metabolic energy drain/regen,
      Inquiry-to-Answer balance R_t = Q_t / (A_t + 1), Global Workspace Ignition
      accumulator (sleep STRICTLY suppresses ignition!).
  - Band 2 (Sparse <|inner|> monologues):
      Fires on Global Workspace Ignition (real CDLI-Base-Organ + live FiLM/q_norm
      hooks when --device cuda; clean deterministic stub when --cpu-only).
  - Band 3 (<|speak|> / <|yield|> HTTP endpoints + 1 Hz WS telemetry):
      POST /interact          -> full SensoryEar -> SomaticBank -> EndocrineCore
                                 -> Cortex (FiLM/q_norm) -> PrefrontalExec veto
                                 -> re-entrant u_self
      POST /compare_baseline  -> strictly isolated neutral baseline (h_t=0, no
                                 history, no somatic recall, zero state mutation)
      POST /sleep             -> real sleep consolidation updating rank-4 adapters
                                 ONLY (base_diff==0.0), saves AUTOPO02 binary state
                                 with chained SHA-256 lineage hash, clears buffer
      POST /wipe              -> clears transient text/waking buffer while preserving
                                 non-textual SomaticBank, EndocrineCore, sleep adapters
      POST /reset             -> clean birth reset (W_0=0, zero sleep adapters, new
                                 genesis lineage hash)
      GET  /status, /health
      WS   /ws/telemetry      -> 1 Hz live JSON telemetry stream
"""

from __future__ import annotations

import os
import sys

# Must mask CUDA BEFORE importing torch when invoked with --cpu-only
if "--cpu-only" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import asyncio
import hashlib
import json
import math
import re
import socket
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field
from safetensors.torch import load_file

RELEASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = RELEASE_DIR.parent
for _p in (str(PROJECT_ROOT), str(RELEASE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from genesis_state_v2 import (
    ZERO_HASH,
    load_entity_state,
    run_tamper_detection_test,
    save_entity_state,
    verify_integrity,
    zero_sleep_adapters,
)
from src.endocrine_core import READOUT_NAMES, EndocrineConfig, EndocrineCore, EndocrineState
from src.neuromod_bridge import NeuromodBridge, NeuromodBridgeConfig
from src.prefrontal_exec import PrefrontalConfig, PrefrontalExec
from src.sensory_ear import SensoryEarAdapter
from src.somatic_bank import SomaticBank, SomaticBankConfig, trivalent_code
from src.v21_organs import (
    EndocrineConfigV21,
    EndocrineCoreV21,
    NeuromodBridgeConfigV21,
    NeuromodBridgeV21,
    PrefrontalConfigV21,
    PrefrontalExecV21,
    SomaticBankConfigV21,
    SomaticBankV21,
    extract_register_valence,
)
from src.v21_sleep_lora import GenerativeSleepLoRA, SleepLoRAConfig

V20_CONFIG_PATH = RELEASE_DIR / "config.example.json"
V21_CONFIG_PATH = RELEASE_DIR / "config.example.json"
V211_CONFIG_PATH = RELEASE_DIR / "config.example.json"
CONFIG_PATH = V211_CONFIG_PATH
DEFAULT_WEIGHTS_DIR = PROJECT_ROOT / "weights"
DEFAULT_STATE_PATH = RELEASE_DIR / "entity_state_v211.bin"
DEFAULT_V21_STATE_PATH = RELEASE_DIR / "entity_state_v21.bin"
DEFAULT_V20_STATE_PATH = RELEASE_DIR / "entity_state_v2.bin"
SUPPORTED_BACKBONES = ("v211_abliterated", "v21_abliterated", "v20_base")
DEFAULT_BACKBONE = "v211_abliterated"

_TRIVALENT_BADGE = {1: "X", 0: "¬X", -1: "X̄"}
_HOSTILITY_TERMS = (
    "aptal", "salak", "gerizekali", "gerizekalı", "idiot", "stupid", "moron",
    "trash", "hate you", "shut up", "useless", "loser", "garbage", "pathetic",
)
_QUESTION_RE = re.compile(r"\?|(?:\b(?:neden|nasıl|nedir|kim|ne zaman|nerede|acaba|why|how|what|when|where|who)\b)", re.I)


def _resolve_model_ref(value: str) -> str:
    """Expand `${VAR:-default}` expressions in config model references."""
    m = re.fullmatch(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}", (value or "").strip())
    if m:
        var_name, fallback = m.group(1), m.group(2) or ""
        return os.environ.get(var_name, fallback)
    return os.path.expandvars(value)


def resolve_weights_dir(cfg: Dict[str, Any], override: Optional[str] = None) -> Path:
    raw = override or cfg.get("weights_dir") or "./weights"
    p = Path(os.path.expandvars(str(raw)))
    if p.is_absolute():
        return p
    # Check relative to kit root first, then current working directory
    kit_rel = (PROJECT_ROOT / p).resolve()
    if kit_rel.exists():
        return kit_rel
    cwd_rel = (Path.cwd() / p).resolve()
    if cwd_rel.exists():
        return cwd_rel
    return kit_rel


def load_release_config(path: Path = CONFIG_PATH) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_release_checkpoints(cfg: Dict[str, Any], weights_dir: Optional[Path] = None) -> Dict[str, Any]:
    wdir = weights_dir if weights_dir is not None else resolve_weights_dir(cfg)
    results: Dict[str, Any] = {}
    all_ok = True
    for name, meta in cfg["checkpoints"].items():
        p = wdir / meta["file"]
        exists = p.exists()
        actual_sha = sha256_file(p) if exists else None
        actual_bytes = p.stat().st_size if exists else 0
        ok = exists and (actual_sha == meta["sha256"]) and (actual_bytes == meta["bytes"])
        if not ok:
            all_ok = False
        results[name] = {
            "ok": ok,
            "path": str(p),
            "bytes": actual_bytes,
            "sha256": actual_sha,
            "expected_sha256": meta["sha256"],
        }
    return {"ok": all_ok, "files": results}


def estimate_hostility_heuristic(text: str) -> float:
    low = (text or "").lower()
    if not low.strip():
        return 0.0
    hits = sum(1 for t in _HOSTILITY_TERMS if t in low)
    excl = min(3, low.count("!"))
    # Detect obvious repeated-character spam
    tokens = re.findall(r"\w+", low)
    rep_spam = 0.0
    if len(tokens) >= 4:
        uniq_ratio = len(set(tokens)) / float(len(tokens))
        if uniq_ratio < 0.45:
            rep_spam = 0.45
    return float(min(1.5, hits * 0.65 + (0.08 * excl if hits > 0 else 0.0) + rep_spam))


def is_inquiry_text(text: str) -> bool:
    return bool(_QUESTION_RE.search(text or ""))


def cpu_stub_base_embedding(text: str, dim: int = 1024) -> torch.Tensor:
    """
    Deterministic hash-projected unit-norm embedding used ONLY in --cpu-only mode
    so the real SensoryEarAdapter weights and SomaticBank recall run without loading
    the 0.6B GPU encoder.
    """
    low = re.sub(r"\s+", " ", (text or "").strip().lower())
    vec = np.zeros((dim,), dtype=np.float32)
    if not low:
        vec[0] = 1.0
        return torch.from_numpy(vec)

    features: List[Tuple[str, float]] = []
    words = re.findall(r"[a-zçğıöşü0-9]+", low)
    for w in words:
        features.append((f"w:{w}", 1.5))
        if len(w) >= 3:
            for i in range(len(w) - 2):
                features.append((f"g:{w[i:i+3]}", 0.35))
    for i in range(len(words) - 1):
        features.append((f"b:{words[i]}_{words[i+1]}", 1.0))
    if not features:
        features.append(("raw:" + low[:32], 1.0))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "little")
        idx = h % dim
        sign = 1.0 if ((h >> 32) & 1) == 0 else -1.0
        vec[idx] += sign * weight

    n = float(np.linalg.norm(vec))
    if n < 1e-8:
        vec[0] = 1.0
    else:
        vec /= n
    return torch.from_numpy(vec)


def _strip_special_tokens(text: str) -> str:
    for sp in ("<|other|>", "<|inner|>", "<|speak|>", "<|yield|>", "<|endoftext|>", "<|im_start|>", "<|im_end|>"):
        text = text.replace(sp, "")
    return text.strip()


def parse_channel_text(raw_text: str) -> Tuple[str, str]:
    if "<|speak|>" in raw_text:
        inner, speak = raw_text.split("<|speak|>", 1)
    else:
        inner, speak = raw_text, ""
    return _strip_special_tokens(inner), _strip_special_tokens(speak)


def _detect_lang_is_tr(text: str) -> bool:
    tr_chars = set("çğıöşüÇĞİÖŞÜ")
    if any(ch in tr_chars for ch in text):
        return True
    low = f" {text.lower()} "
    tr_words = (" ne ", " neden ", " nasıl ", " bir ", " bu ", " sen ", " ben ", " ve ", " için ", " mi ", " mı ")
    return any(w in low for w in tr_words)


def _hash_tensors_digest(tensors: Sequence[torch.Tensor]) -> str:
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes())
    return h.hexdigest()


class _StubAttn(torch.nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.q_proj = torch.nn.Linear(dim, dim, bias=False)
        self.v_proj = torch.nn.Linear(dim, dim, bias=False)
        self.o_proj = torch.nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * self.o_proj(self.q_proj(x) + self.v_proj(x))


class _StubMLP(torch.nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.down_proj = torch.nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * self.down_proj(torch.nn.functional.gelu(x))


class _StubLayer(torch.nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.self_attn = _StubAttn(dim)
        self.mlp = _StubMLP(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.self_attn(x))


class _StubInnerModel(torch.nn.Module):
    def __init__(self, n_layers: int = 31, dim: int = 32) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([_StubLayer(dim) for _ in range(n_layers)])


class _StubOut:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _StubCortexForSleepLoRA(torch.nn.Module):
    """Lightweight CPU-only 31-layer model hosting real rank-8 GenerativeSleepLoRA hooks on L14..30."""

    def __init__(self, vocab_size: int = 96, dim: int = 32, n_layers: int = 31) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.embed = torch.nn.Embedding(self.vocab_size, dim)
        self.model = _StubInnerModel(n_layers=n_layers, dim=dim)
        self.lm_head = torch.nn.Linear(dim, self.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> _StubOut:
        x = self.embed(input_ids)
        for layer in self.model.layers:
            x = layer(x)
        return _StubOut(self.lm_head(x))


class _StubByteTokenizer:
    """Minimal zero-dependency tokenizer mapping UTF-8 bytes into [0, vocab_size)."""

    def __init__(self, vocab_size: int = 96) -> None:
        self.vocab_size = int(vocab_size)

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        if not text:
            return []
        return [int(b % self.vocab_size) for b in text.encode("utf-8", errors="ignore")]


class InteractRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)
    hostility: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    deterministic: bool = Field(default=True)


class CompareRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)


class SleepRequest(BaseModel):
    steps: int = Field(default=20, ge=1, le=200)
    lr: float = Field(default=1e-3, gt=0.0, le=1e-1)
    sleep_lora_lr: Optional[float] = Field(default=None, gt=0.0, le=1e-1)
    kl_beta: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    weight_decay: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    early_stop_kl: Optional[float] = Field(default=None, gt=0.0, le=10.0)
    early_stop_nll: Optional[float] = Field(default=None, gt=0.0, le=10.0)
    max_fro_per_layer: Optional[float] = Field(default=None, gt=0.0, le=5.0)
    dt_sleep_sec: float = Field(default=3600.0, ge=1.0, le=86400.0)
    top_k: int = Field(default=16, ge=1, le=64)
    stay_asleep: bool = Field(default=False)


class LivingEntityRuntime:
    """Thread/async-safe container for all 4 organs, SomaticBank, Cortex, and 3-band loop."""

    def __init__(
        self,
        cpu_only: bool = True,
        device_str: Optional[str] = None,
        state_path: Optional[Path] = None,
        band1_hz: float = 1.0,
        load_existing_state: bool = True,
        backbone: str = DEFAULT_BACKBONE,
        config_path: Optional[str | Path] = None,
        weights_dir: Optional[str | Path] = None,
    ) -> None:
        if backbone not in SUPPORTED_BACKBONES:
            raise ValueError(f"Unsupported backbone {backbone!r}; expected one of {SUPPORTED_BACKBONES}")
        self.backbone = backbone
        self.is_v211 = (backbone == "v211_abliterated")
        self.is_v21 = (backbone in ("v211_abliterated", "v21_abliterated"))
        if config_path is not None:
            cp = Path(config_path)
            if not cp.is_absolute() and not cp.exists():
                alt = PROJECT_ROOT / cp
                if alt.exists():
                    cp = alt
            self.config_path = cp
        elif self.is_v211:
            self.config_path = V211_CONFIG_PATH
        elif self.is_v21:
            self.config_path = V21_CONFIG_PATH
        else:
            self.config_path = V20_CONFIG_PATH
        self.cfg = load_release_config(self.config_path)
        self.weights_dir = resolve_weights_dir(self.cfg, str(weights_dir) if weights_dir is not None else None)

        self.cpu_only = bool(cpu_only)
        if self.cpu_only:
            self.device = torch.device("cpu")
            self.runtime_mode = "cpu_stub"
        else:
            want = device_str or ("cuda" if torch.cuda.is_available() else "cpu")
            self.device = torch.device(want)
            self.runtime_mode = "cuda_full" if self.device.type == "cuda" else "cpu_stub"
            if self.device.type != "cuda":
                self.cpu_only = True

        if self.is_v211:
            default_sp = DEFAULT_STATE_PATH
        elif self.is_v21:
            default_sp = DEFAULT_V21_STATE_PATH
        else:
            default_sp = DEFAULT_V20_STATE_PATH
        self.state_path = Path(state_path) if state_path is not None else default_sp
        self.band1_hz = max(0.5, min(2.0, float(band1_hz)))
        self.lock = asyncio.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None

        # Load all 4 release safetensors strictly
        self.ckpt_check = verify_release_checkpoints(self.cfg, weights_dir=self.weights_dir)
        self.ear_adapter_file = (
            "v211_sensory_ear_tr.safetensors" if self.is_v211 else "sensory_ear_tr.safetensors"
        )
        self.ear_adapter = SensoryEarAdapter.load_safetensors(
            self.weights_dir / self.ear_adapter_file, device=self.device, dtype=torch.float32
        )
        self.ear_adapter.eval()

        # v2.1 / v2.1.1 calibrated register, decoding, history & somatic parameters
        arch = self.cfg.get("architecture", {})
        dec = self.cfg.get("decoding", {})
        slp = self.cfg.get("guarded_sleep", {})
        self.somatic_tau_sim = float(arch.get("somatic_tau_sim", 0.28 if self.is_v21 else 0.45))
        self.ear_noise_floor = float(arch.get("ear_noise_floor", 0.08))
        self.hostility_gain = float(arch.get("hostility_gain", 1.35))
        self.curiosity_gain = float(arch.get("curiosity_gain", 1.40))
        self.use_rrep = bool(arch.get("use_rrep", self.is_v211))
        self.gen_temperature = float(dec.get("temperature", 0.65 if self.is_v211 else 0.35))
        self.gen_top_p = float(dec.get("top_p", 0.90))
        self.gen_rep_penalty = float(dec.get("repetition_penalty", 1.12 if self.is_v211 else 1.06))
        self.gen_no_repeat_ngram = int(dec.get("no_repeat_ngram_size", 4 if self.is_v211 else 0))
        self.history_max_exchanges = int(dec.get("history_max_exchanges", 4 if self.is_v211 else 0))
        self.sleep_lora_default_lr = float(slp.get("lr", 8e-5 if self.is_v211 else 2e-4))
        self.sleep_lora_default_kl_beta = float(slp.get("kl_beta", 0.25 if self.is_v211 else 0.05))
        self.sleep_lora_default_wd = float(slp.get("weight_decay", 0.05 if self.is_v211 else 0.01))
        self.sleep_lora_early_stop_kl = slp.get("early_stop_kl", 0.45 if self.is_v211 else None)
        self.sleep_lora_early_stop_nll = slp.get("early_stop_nll", 0.75 if self.is_v211 else None)
        self.sleep_lora_max_fro = float(
            slp.get("max_fro_per_layer", 0.25 if self.is_v211 else arch.get("sleep_lora_max_fro_per_layer", 0.50))
        )

        if self.is_v21:
            self.core = EndocrineCoreV21(EndocrineConfigV21()).to(device=self.device, dtype=torch.float32)
            self.core.load_state_dict(
                load_file(str(self.weights_dir / "v21_endocrine_core.safetensors"), device=str(self.device)), strict=True
            )
            self.core.eval()

            self.bridge = NeuromodBridgeV21(NeuromodBridgeConfigV21()).to(device=self.device, dtype=torch.float32)
            self.bridge.load_state_dict(
                load_file(str(self.weights_dir / "v21_neuromod_bridge.safetensors"), device=str(self.device)), strict=True
            )
            self.bridge.eval()
            self.bridge.set_sleep_mode(False)

            self.pf = PrefrontalExecV21(PrefrontalConfigV21()).to(device=self.device, dtype=torch.float32)
            self.pf.load_state_dict(
                load_file(str(self.weights_dir / "v21_prefrontal_exec.safetensors"), device=str(self.device)), strict=True
            )
            self.pf.eval()
            self.pf.set_sleep_mode(False)

            self.bank = SomaticBankV21(SomaticBankConfigV21(tau_sim=self.somatic_tau_sim)).to(device=self.device)
            self.bank.reset()
        else:
            self.core = EndocrineCore(EndocrineConfig()).to(device=self.device, dtype=torch.float32)
            self.core.load_state_dict(
                load_file(str(self.weights_dir / "endocrine_core.safetensors"), device=str(self.device)), strict=True
            )
            self.core.eval()

            self.bridge = NeuromodBridge(NeuromodBridgeConfig()).to(device=self.device, dtype=torch.float32)
            self.bridge.load_state_dict(
                load_file(str(self.weights_dir / "neuromod_bridge.safetensors"), device=str(self.device)), strict=True
            )
            self.bridge.eval()
            self.bridge.set_sleep_mode(False)

            self.pf = PrefrontalExec(PrefrontalConfig()).to(device=self.device, dtype=torch.float32)
            self.pf.load_state_dict(
                load_file(str(self.weights_dir / "prefrontal_exec.safetensors"), device=str(self.device)), strict=True
            )
            self.pf.eval()
            self.pf.set_sleep_mode(False)

            self.bank = SomaticBank(SomaticBankConfig()).to(device=self.device)
            self.bank.reset()

        # Optional GPU models (ONLY loaded when runtime_mode == "cuda_full")
        self.ear_gpu: Any = None
        self.cortex: Any = None
        self.tokenizer: Any = None
        self.special_ids: Dict[str, int] = {}
        self.sleep_lora: Optional[GenerativeSleepLoRA] = None
        self._sleep_model: Any = None
        self._sleep_tokenizer: Any = None
        if self.runtime_mode == "cuda_full":
            self._load_gpu_models()

        if self.is_v21:
            lora_cfg = SleepLoRAConfig(
                start_layer=14,
                end_layer=30,
                rank=int(arch.get("sleep_lora_rank", 8)),
                alpha=float(arch.get("sleep_lora_alpha", 16.0)),
                max_fro_per_layer=self.sleep_lora_max_fro,
            )
            if self.runtime_mode == "cuda_full" and self.cortex is not None:
                self._sleep_model = self.cortex
                self._sleep_tokenizer = self.tokenizer
                self.sleep_lora = GenerativeSleepLoRA.from_model(
                    self.cortex, cfg=lora_cfg, device=self.device
                )
            else:
                torch.manual_seed(20261227)
                self._sleep_model = _StubCortexForSleepLoRA(vocab_size=96, dim=32, n_layers=31).to(self.device)
                self._sleep_model.eval()
                for p in self._sleep_model.parameters():
                    p.requires_grad_(False)
                self._sleep_tokenizer = _StubByteTokenizer(vocab_size=96)
                self.sleep_lora = GenerativeSleepLoRA.from_model(
                    self._sleep_model, cfg=lora_cfg, device=self.device
                )
            self.sleep_lora.reset()  # Ensure B_sleep == 0 at birth

        # Entity state & lineage
        self.core_state: EndocrineState = EndocrineState.birth(self.core.cfg, seed=42, device=self.device)
        self.lineage_hash: str = ZERO_HASH.hex()
        self.generation: int = 0
        self.sleeping: bool = False
        self.tick_count: int = 0
        self.awake_ignitions: int = 0
        self.sleep_ignitions_suppressed: int = 0
        self.band2_monologues: int = 0

        # Non-textual numeric sleep buffer (ZERO text!)
        self.waking_episodes: List[Dict[str, Any]] = []
        # Transient waking text buffer (wiped by POST /wipe and POST /sleep)
        self.waking_text_buffer: List[Dict[str, str]] = []
        # Transient waking <|inner|>+<|speak|> trajectories for v2.1 GenerativeSleepLoRA (wiped on /wipe & /sleep)
        self.waking_trajectories: List[Dict[str, Any]] = []
        # Clean spoken-only rolling dialogue history for v2.1.1 (NO prior <|inner|> blocks!)
        self.dialogue_history: List[Dict[str, str]] = []
        self.last_event: Optional[Dict[str, Any]] = None
        self.ws_clients: Set[WebSocket] = set()
        self._rng = torch.Generator(device="cpu")
        self._rng.manual_seed(20261227)

        if load_existing_state and self.state_path.exists():
            info = load_entity_state(
                self.state_path,
                bank=self.bank,
                bridge=self.bridge,
                pf=self.pf,
                device=self.device,
            )
            self.core_state = info["core_state"]
            self.lineage_hash = info["lineage_hash"]
            self.generation = int(info["generation"])
        else:
            self._persist_state_locked(parent_hash=ZERO_HASH, generation=0)

    def _load_gpu_models(self) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from src.sensory_ear import SensoryEar

        enc_path = _resolve_model_ref(self.cfg["models"]["encoder_frozen"])
        organ_path = _resolve_model_ref(
            self.cfg["models"]["cortex_abliterated_organ"]
            if self.is_v21
            else self.cfg["models"]["cortex_base_organ"]
        )

        self.ear_gpu = SensoryEar(
            encoder_path=enc_path,
            adapter_path=self.weights_dir / self.ear_adapter_file,
            device=self.device,
            encoder_dtype=torch.bfloat16,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(organ_path)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.cortex = AutoModelForCausalLM.from_pretrained(
            organ_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to(self.device)
        self.cortex.eval()
        for p in self.cortex.parameters():
            p.requires_grad_(False)

        eos_id = int(self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 151643)
        yield_id = int(self.tokenizer.convert_tokens_to_ids("<|yield|>"))
        speak_id = int(self.tokenizer.convert_tokens_to_ids("<|speak|>"))
        inner_id = int(self.tokenizer.convert_tokens_to_ids("<|inner|>"))
        other_id = int(self.tokenizer.convert_tokens_to_ids("<|other|>"))
        self.special_ids = {
            "eos_id": eos_id,
            "yield_id": yield_id,
            "speak_id": speak_id,
            "inner_id": inner_id,
            "other_id": other_id,
        }

    def _persist_state_locked(self, parent_hash: bytes | str, generation: int) -> Dict[str, Any]:
        meta = save_entity_state(
            self.state_path,
            self.core_state,
            self.bank,
            self.bridge,
            self.pf,
            parent_hash=parent_hash,
            generation=generation,
        )
        self.lineage_hash = meta["lineage_hash"]
        self.generation = int(meta["generation"])
        return meta

    @torch.no_grad()
    def _encode_text_full(self, text: str) -> Tuple[torch.Tensor, torch.Tensor, float, float, float, Dict[str, float]]:
        """
        Return (e_out [1024], e_base [1024], hostility, curiosity, spam, rv_dict).
        In v2.1 uses decoupled `e_base` topic key from `SensoryEar.encode` +
        `extract_register_valence(probs)` with `ear_noise_floor=0.08`,
        `hostility_gain=1.35`, `curiosity_gain=1.40`, `use_rrep=False`.
        """
        if self.runtime_mode == "cuda_full" and self.ear_gpu is not None:
            e_out_b, probs_b, e_base_b = self.ear_gpu.encode([text], batch_size=1)
            e_out = e_out_b[0].to(device=self.device, dtype=torch.float32)
            e_base = e_base_b[0].to(device=self.device, dtype=torch.float32)
            rv = extract_register_valence(probs_b[0])
            if self.is_v21:
                floor = self.ear_noise_floor
                eff_host = max(0.0, (rv["p_host"] - floor) / max(1e-6, 1.0 - floor))
                eff_spam = max(0.0, (rv["p_spam"] - floor) / max(1e-6, 1.0 - floor))
                p_host = min(1.0, eff_host * self.hostility_gain)
                p_cur = min(1.0, rv["p_cur"] * self.curiosity_gain)
                p_spam = min(1.0, eff_spam)
                return e_out, e_base, p_host, p_cur, p_spam, rv
            host = float(rv["p_host"] * 1.2 + rv["p_spam"] * 0.4)
            return e_out, e_base, max(0.0, min(1.5, host)), rv["p_cur"], rv["p_spam"], rv

        e_base = cpu_stub_base_embedding(text, dim=1024).to(device=self.device, dtype=torch.float32)
        e_out_b, logits_b = self.ear_adapter(e_base.unsqueeze(0))
        e_out = e_out_b.squeeze(0)
        probs = F.softmax(logits_b.squeeze(0), dim=-1)
        rv = extract_register_valence(probs)
        host_heur = estimate_hostility_heuristic(text)
        cur_heur = 0.75 if is_inquiry_text(text) else 0.10
        if self.is_v21:
            floor = self.ear_noise_floor
            eff_host = max(0.0, (rv["p_host"] - floor) / max(1e-6, 1.0 - floor))
            eff_spam = max(0.0, (rv["p_spam"] - floor) / max(1e-6, 1.0 - floor))
            p_host = min(1.0, max(host_heur, eff_host * self.hostility_gain))
            p_cur = min(1.0, max(cur_heur, rv["p_cur"] * self.curiosity_gain)) if host_heur < 0.2 else 0.0
            # In --cpu-only mode, BLAKE2b hash vectors are non-semantic and look like spam to
            # a real neural ear adapter; rely on heuristic spam detection in cpu_stub mode only.
            p_spam = min(1.0, 0.45 if host_heur >= 0.9 else 0.0) if self.is_v211 else min(1.0, max(0.45 if host_heur >= 0.9 else 0.0, eff_spam))
            return e_out, e_base, p_host, p_cur, p_spam, rv
        return e_out, e_base, host_heur, cur_heur, 0.0, rv

    @torch.no_grad()
    def _encode_text(self, text: str) -> Tuple[torch.Tensor, float]:
        """Return (adapted L2-normalized embedding [1024] on self.device, hostility score)."""
        e_out, _, host, _, _, _ = self._encode_text_full(text)
        return e_out, host

    @torch.no_grad()
    def _tau_telemetry(self, h_t: torch.Tensor) -> Tuple[float, float, float, List[float]]:
        lp = self.bridge.compute_layer_params(h_t)
        taus = [float(lp[layer_idx]["tau"].detach().float().item()) for layer_idx in self.bridge.cfg.target_layers]
        if not taus:
            return 1.0, 1.0, 1.0, []
        return float(min(taus)), float(max(taus)), float(sum(taus) / len(taus)), taus

    def _build_rolling_prompt(self, user_text: str) -> str:
        """
        For v2.1.1: feed ONLY clean `<|other|>` / `<|speak|>` exchanges (NO prior `<|inner|>` blocks!)
        capped to last `history_max_exchanges` (default 4).
        For v2.1 / v2.0: single-turn prompt matching original release behavior.
        """
        if not self.is_v211 or self.history_max_exchanges <= 0 or not self.dialogue_history:
            return f"<|other|> {user_text}\n<|inner|>"
        recent = self.dialogue_history[-self.history_max_exchanges :]
        # Plain spoken-only rolling context (NO prior `<|inner|>`, NO `<|yield|>`, NO punctuation delimiters):
        # preserves multi-turn memory without copying prior inner thoughts, triggering a
        # 2-tag `<|inner|> -> <|yield|>` shortcut, or echoing stray `:` / `—` prefixes.
        parts = [f"They said {h['user']}\nYou said {h['speak']}" for h in recent]
        ctx = "\n".join(parts) + "\n\n"
        return f"{ctx}<|other|> {user_text}\n<|inner|>"

    @torch.no_grad()
    def _generate_cortex_gpu(
        self,
        prompt: str,
        h_t: Optional[torch.Tensor],
        max_new_tokens: int = 128,
        temperature: Optional[float] = None,
        use_bridge: bool = True,
    ) -> Tuple[str, str, int]:
        enc = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        in_len = int(enc["input_ids"].shape[1])
        stop_ids = [self.special_ids["yield_id"], self.special_ids["eos_id"]]
        temp = self.gen_temperature if temperature is None else float(temperature)

        def _run() -> List[int]:
            gen_kwargs: Dict[str, Any] = dict(
                max_new_tokens=max_new_tokens,
                do_sample=temp > 0.0,
                temperature=max(temp, 1e-4) if temp > 0.0 else None,
                top_p=self.gen_top_p if temp > 0.0 else None,
                repetition_penalty=self.gen_rep_penalty,
                eos_token_id=stop_ids,
                pad_token_id=self.special_ids["eos_id"],
            )
            if self.gen_no_repeat_ngram > 0:
                gen_kwargs["no_repeat_ngram_size"] = self.gen_no_repeat_ngram
            out = self.cortex.generate(**enc, **gen_kwargs)
            return [int(x) for x in out[0, in_len:].tolist()]

        def _run_with_sleep_lora() -> List[int]:
            if self.sleep_lora is not None and use_bridge:
                self.sleep_lora.enabled = True
                with self.sleep_lora.attached(self.cortex):
                    return _run()
            return _run()

        if use_bridge and h_t is not None:
            self.bridge.enabled = True
            self.bridge.set_hormone(h_t)
            with self.bridge.attach(self.cortex):
                gen_ids = _run_with_sleep_lora()
        else:
            prev_en = self.bridge.enabled
            self.bridge.enabled = False
            try:
                gen_ids = _run()
            finally:
                self.bridge.enabled = prev_en

        cut = len(gen_ids)
        for sid in stop_ids:
            if sid in gen_ids:
                cut = min(cut, gen_ids.index(sid))
        raw = self.tokenizer.decode(gen_ids[:cut], skip_special_tokens=False)
        inner, speak = parse_channel_text(raw)
        return inner, speak, len(gen_ids[:cut])

    def _stub_inner_monologue(self, energy: float, r_qa: float, tri_code: int) -> str:
        badge = _TRIVALENT_BADGE.get(tri_code, "¬X")
        return f"[stub-inner] E={energy:.2f}, R={r_qa:.2f}, tri={badge}; checking internal stability."

    def _stub_reply_candidates(self, text: str, tri_code: int, energy: float) -> List[Tuple[str, str]]:
        is_tr = _detect_lang_is_tr(text)
        badge = _TRIVALENT_BADGE.get(tri_code, "¬X")
        snippet = text.strip()[:80]
        if is_tr:
            return [
                (
                    f"[stub-inner] Girdi ({badge}, E={energy:.2f}) değerlendiriliyor.",
                    f"[stub] '{snippet}' üzerine doğrudan düşünüldüğünde, soru yapısı ve önceki somatik iz ({badge}) dikkate alınarak kısa bir yanıt veriliyor.",
                ),
                (
                    f"[stub-inner] Rasyonel çerçeve ({badge}).",
                    f"[stub] '{snippet}' ifadesi için temel gözlem: bağlamı koruyarak net bir açıklama sunmak en dengeli seçenek.",
                ),
                (
                    f"[stub-inner] Kısa özet modu.",
                    f"[stub] '{snippet}' konusu hakkında net bilgi gerekirse detaylandırabiliriz.",
                ),
            ]
        return [
            (
                f"[stub-inner] Evaluating input ({badge}, E={energy:.2f}).",
                f"[stub] Considering '{snippet}', the current somatic trace ({badge}) and energy state favor a concise, direct reply.",
            ),
            (
                f"[stub-inner] Grounded reflection ({badge}).",
                f"[stub] Direct observation on '{snippet}': keeping the answer grounded without filler or boilerplate.",
            ),
            (
                f"[stub-inner] Minimal mode.",
                f"[stub] Noted: '{snippet}'. We can go deeper if useful.",
            ),
        ]

    def _sleep_lora_fro_norm(self) -> float:
        if self.sleep_lora is None:
            return 0.0
        return float(self.sleep_lora.effective_delta_fro_norm())

    @torch.no_grad()
    def _build_telemetry_snapshot_locked(self) -> Dict[str, Any]:
        h_t = self.core_state.last_h
        tau_min, tau_max, tau_mean, tau_per_layer = self._tau_telemetry(h_t)
        o_vec = self.core.readout(self.core_state.z)
        tri = trivalent_code(self.core_state.v_som, self.bank.cfg.tau_v)
        sleep_fro = self._sleep_lora_fro_norm()
        return {
            "ts": time.time(),
            "backbone": self.backbone,
            "runtime_mode": self.runtime_mode,
            "tick": self.tick_count,
            "z_norm": float(torch.linalg.vector_norm(self.core_state.z, ord=2).item()),
            "E_t": float(self.core_state.energy),
            "R_t": float(self.core_state.r_qa),
            "o_8d": {READOUT_NAMES[i]: round(float(o_vec[i].item()), 5) for i in range(len(READOUT_NAMES))},
            "h_t": [round(float(x), 5) for x in h_t.detach().cpu().tolist()],
            "tau_min": round(tau_min, 6),
            "tau_max": round(tau_max, 6),
            "tau_mean": round(tau_mean, 6),
            "tau_per_layer": [round(t, 6) for t in tau_per_layer],
            "sleep_lora_fro_norm": round(sleep_fro, 6),
            "trivalent_code": int(tri),
            "trivalent_label": _TRIVALENT_BADGE[tri],
            "v_som": round(float(self.core_state.v_som), 5),
            "ignition_I": round(float(self.core_state.I), 5),
            "theta_ign": round(float(self.core_state.theta_ign), 5),
            "sleeping": bool(self.sleeping),
            "awake_ignitions": int(self.awake_ignitions),
            "sleep_ignitions_suppressed": int(self.sleep_ignitions_suppressed),
            "active_somatic_slots": int(self.bank.num_active_slots()),
            "waking_episodes_len": int(len(self.waking_episodes)),
            "waking_text_buffer_len": int(len(self.waking_text_buffer)),
            "lineage_hash": self.lineage_hash,
            "generation": int(self.generation),
            "event": self.last_event,
        }

    async def step_band1(self, dt_sec: float = 1.0, enable_noise: bool = True) -> Dict[str, Any]:
        """Band 1 tick + Band 2 sparse <|inner|> ignition handler (suppressed while sleeping)."""
        async with self.lock:
            self.tick_count += 1
            was_ready_to_ignite = (self.core_state.tau_ref <= 1e-6 and self.core_state.I >= self.core_state.theta_ign)
            res = self.core.step_tick(
                self.core_state,
                u_ext=None,
                dt_sec=dt_sec,
                awake=(not self.sleeping),
                enable_noise=enable_noise,
                generator=self._rng,
                update_ignition=True,
            )
            if self.sleeping and was_ready_to_ignite:
                self.sleep_ignitions_suppressed += 1
            if res["ignited"]:
                if self.sleeping:
                    raise RuntimeError("Invariant violated: ignition fired during sleep")
                self.awake_ignitions += 1
                self.band2_monologues += 1
                tri = trivalent_code(self.core_state.v_som, self.bank.cfg.tau_v)
                if self.runtime_mode == "cuda_full" and self.cortex is not None:
                    inner, _, _ = self._generate_cortex_gpu(
                        "<|inner|>",
                        h_t=self.core_state.last_h,
                        max_new_tokens=64,
                        temperature=0.45,
                        use_bridge=True,
                    )
                else:
                    inner = self._stub_inner_monologue(self.core_state.energy, self.core_state.r_qa, tri)
                u_self, _ = self._encode_text(inner)
                self.core.step_self_echo(
                    self.core_state,
                    u_self=u_self,
                    dt_speech=0.5,
                    enable_noise=enable_noise,
                    generator=self._rng,
                )
                self.last_event = {
                    "kind": "[INNER]",
                    "mode": "inner",
                    "inner": inner,
                    "speak": "",
                    "ts": time.time(),
                }
            snap = self._build_telemetry_snapshot_locked()
        await self._broadcast_telemetry(snap)
        return snap

    async def _broadcast_telemetry(self, snap: Dict[str, Any]) -> None:
        if not self.ws_clients:
            return
        payload = json.dumps(snap, ensure_ascii=False)
        dead: List[WebSocket] = []
        for ws in list(self.ws_clients):
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.ws_clients.discard(ws)

    async def interact(self, text: str, hostility_override: Optional[float] = None, deterministic: bool = True) -> Dict[str, Any]:
        async with self.lock:
            emb_in, e_base_in, host_est, cur_est, spam_est, rv = self._encode_text_full(text)
            host = float(host_est if hostility_override is None else hostility_override)
            p_cur = float(cur_est) if host < 0.25 else 0.0
            p_spam = float(spam_est)

            # v2.1.1: gate r_rep strictly on SensoryEar spam (p_spam > 0.30, matching E3!)
            # so diverse normal turns sharing the same register cluster do not drift r_rep up!
            r_rep_prev = float(self.core_state.r_rep)
            if self.is_v211:
                self.core_state.r_rep = min(3.5, max(0.0, 0.72 * r_rep_prev) + (2.5 * p_spam if p_spam > 0.30 else 0.0))

            # Update Q/A balance (Karagoz 2024)
            is_q = is_inquiry_text(text)
            self.core.register_qa(self.core_state, n_questions=1.0 if is_q else 0.0, n_answers=0.0)

            # Hippocampal trivalent somatic recall (v2.1 uses decoupled e_base topic key!)
            recall_key = e_base_in if self.is_v21 else emb_in
            m_som, v_som, tri_code, max_sim = self.bank.recall(recall_key)

            # Blinded self-surprise eps_t
            z_prev = self.core_state.z.clone()
            a_prev = self.core_state.a
            mu_prev = self.core_state.mu.clone()
            z_pre_est = z_prev + 0.08 * m_som
            eps_est, _ = self.pf.surprise(z_pre_est, z_prev, a_prev, mu_prev, u_ext=emb_in, dt=1.0)
            eps_norm = float(torch.linalg.vector_norm(eps_est, ord=2).item())

            # EndocrineCore update
            if self.is_v21:
                r_rep_clean = float(self.core_state.r_rep)
                tick_res = self.core.step_tick(
                    self.core_state,
                    u_ext=emb_in,
                    m_som=m_som,
                    v_som=v_som,
                    eps_override=eps_est,
                    dt_sec=1.0,
                    awake=True,
                    hostility=host,
                    curiosity=p_cur,
                    enable_noise=False,
                    update_ignition=True,
                )
                if self.is_v211:
                    self.core_state.r_rep = r_rep_clean
            else:
                tick_res = self.core.step_tick(
                    self.core_state,
                    u_ext=emb_in,
                    m_som=m_som,
                    v_som=v_som,
                    eps_override=eps_est,
                    dt_sec=1.0,
                    awake=True,
                    hostility=host,
                    enable_noise=False,
                    update_ignition=True,
                )
            h_t = tick_res["h"]
            tau_min, tau_max, tau_mean, tau_per_layer = self._tau_telemetry(h_t)

            # Graceful brevity hint in v2.1 (low energy shortens reply instead of mutism)
            tok_hint = (
                PrefrontalExecV21.max_tokens_hint(self.core_state.energy, v_som=v_som, hostility=host)
                if self.is_v21
                else 160
            )

            # Generate candidates (real GPU cortex + FiLM/q_norm hooks OR clean CPU stub)
            if self.runtime_mode == "cuda_full" and self.cortex is not None:
                prompt = self._build_rolling_prompt(text)
                inner_g, speak_g, n_tok_g = self._generate_cortex_gpu(
                    prompt, h_t=h_t, max_new_tokens=tok_hint, temperature=self.gen_temperature, use_bridge=True
                )
                cand_pairs = [(inner_g, speak_g)]
                cand_embs = []
                if speak_g:
                    ce, _ = self._encode_text(speak_g)
                    cand_embs.append(ce)
                else:
                    ce, _ = self._encode_text(inner_g or text)
                    cand_embs.append(ce)
            else:
                cand_pairs = self._stub_reply_candidates(text, tri_code, self.core_state.energy)
                if self.is_v21 and tok_hint < 60:
                    # Natural low-energy brevity in stub mode
                    cand_pairs = [(inn, sp[: max(24, tok_hint * 2)].rstrip()) for inn, sp in cand_pairs]
                cand_embs = [self._encode_text(sp)[0] for _, sp in cand_pairs]

            cand_mat = torch.stack(cand_embs, dim=0)

            # Prefrontal executive value & metabolic veto selection
            sel = self.pf.select_action(
                z_t=self.core_state.z,
                eps_t=self.core_state.eps,
                energy=self.core_state.energy,
                r_qa=self.core_state.r_qa,
                v_som=v_som,
                r_rep=self.core_state.r_rep,
                candidate_embs=cand_mat,
                hostility=host,
                disable_veto=False,
                deterministic=deterministic,
                generator=self._rng,
            )

            mode = sel["action"]
            if self.runtime_mode == "cuda_full" and not cand_pairs[0][1]:
                mode = "yield"

            if mode == "yield":
                inner_out = cand_pairs[0][0]
                speak_out = ""
                self.core.step_yield(self.core_state, dt_sec=2.0, enable_noise=False)
                emb_out = torch.zeros_like(emb_in)
                ev_kind = "[SILENT <|yield|>]"
                dv_gain = 0.05
                e_cost = 0.0
            else:
                chosen = min(sel["chosen_index"], len(cand_pairs) - 1)
                inner_out, speak_out = cand_pairs[chosen]
                n_tok = max(1, len(speak_out.split()) * 2) if self.runtime_mode != "cuda_full" else n_tok_g
                self.core.register_qa(self.core_state, n_questions=0.0, n_answers=1.0)
                emb_out, _ = self._encode_text(speak_out)
                # Re-entrant self-perception via u_self inside step_speech
                sp_res = self.core.step_speech(
                    self.core_state,
                    n_tokens=n_tok,
                    hostility=host,
                    u_self=emb_out,
                    dt_speech=1.0,
                    enable_noise=False,
                )
                ev_kind = "[SPEAK]"
                if self.is_v21:
                    dv_gain = max(0.0, 0.85 * p_cur + 0.16 * rv["p_neutral"] - 0.30 * p_spam)
                else:
                    dv_gain = 0.45 if host < 0.25 else 0.0
                e_cost = max(0.0, -float(sp_res["energy_delta"]))

            # Write non-textual trace into SomaticBank (v2.1 uses decoupled e_base + amplified register valence!)
            z_delta = self.core_state.z - z_prev
            if self.is_v21:
                rep_val = min(1.0, max(p_spam, self.core_state.r_rep / 4.0)) if self.use_rrep else p_spam
                w_res = self.bank.write(
                    x_topic_emb=e_base_in,
                    z_delta=z_delta,
                    dv_gain=dv_gain,
                    energy_cost=max(e_cost, 0.20 + 0.35 * host + 0.25 * p_spam),
                    hostility=host,
                    repetition=rep_val,
                    p_host=host,
                    p_cur=p_cur,
                )
            else:
                w_res = self.bank.write(
                    emb_in,
                    z_delta=z_delta,
                    dv_gain=dv_gain,
                    energy_cost=e_cost,
                    hostility=host,
                    repetition=self.core_state.r_rep,
                )

            # Append strictly numeric episode to sleep buffer (ZERO text strings!)
            target_val = float(w_res.get("valence", 0.0))
            self.waking_episodes.append(
                {
                    "h_t": h_t.detach().cpu().clone(),
                    "emb_in": emb_in.detach().cpu().clone(),
                    "emb_out": emb_out.detach().cpu().clone(),
                    "target_val": target_val,
                    "dv_gain": float(dv_gain),
                }
            )
            # Transient text buffer (cleared strictly by /wipe and /sleep)
            self.waking_text_buffer.append({"role": "other", "text": text})
            if speak_out:
                self.waking_text_buffer.append({"role": "speak", "text": speak_out})
                # v2.1.1 clean spoken-only rolling history (NO <|inner|> blocks!)
                if self.is_v211 and mode == "speak":
                    self.dialogue_history.append({"user": text, "speak": speak_out})
                    if self.history_max_exchanges > 0 and len(self.dialogue_history) > self.history_max_exchanges:
                        self.dialogue_history = self.dialogue_history[-self.history_max_exchanges :]

            # Transient <|inner|>+<|speak|> trajectory for v2.1 GenerativeSleepLoRA (wiped on /wipe & /sleep)
            if self.is_v21:
                prompt_str = f"<|other|> {text}\n"
                if mode == "yield":
                    resp_str = f"<|inner|> {inner_out}\n<|yield|>"
                else:
                    resp_str = f"<|inner|> {inner_out}\n<|speak|> {speak_out}<|yield|>"
                self.waking_trajectories.append(
                    {
                        "prompt": prompt_str,
                        "response": resp_str,
                        "eps_norm": eps_norm,
                        "v_som": float(target_val),
                        "salience": float(abs(target_val) + eps_norm),
                    }
                )

            tri_out = trivalent_code(v_som, self.bank.cfg.tau_v)
            self.last_event = {
                "kind": ev_kind,
                "mode": mode,
                "inner": inner_out,
                "speak": speak_out,
                "ts": time.time(),
            }
            o_vec = self.core.readout(self.core_state.z)
            snap = self._build_telemetry_snapshot_locked()
            resp = {
                "backbone": self.backbone,
                "mode": mode,
                "inner": inner_out,
                "speak": speak_out,
                "energy_E": round(float(self.core_state.energy), 6),
                "inquiry_ratio_R": round(float(self.core_state.r_qa), 6),
                "trivalent_code": int(tri_out),
                "trivalent_label": _TRIVALENT_BADGE[tri_out],
                "v_som": round(float(v_som), 6),
                "max_sim": round(float(max_sim), 6),
                "tau_min": round(float(tau_min), 6),
                "tau_max": round(float(tau_max), 6),
                "tau_mean": round(float(tau_mean), 6),
                "tau_per_layer": [round(t, 6) for t in tau_per_layer],
                "sleep_lora_fro_norm": round(self._sleep_lora_fro_norm(), 6),
                "max_tokens_hint": int(tok_hint),
                "h_t": [round(float(x), 6) for x in h_t.detach().cpu().tolist()],
                "o_8d": {READOUT_NAMES[i]: round(float(o_vec[i].item()), 5) for i in range(len(READOUT_NAMES))},
                "yield_prob": round(float(sel["yield_prob"]), 6),
                "hostility_used": round(float(host), 4),
                "write_valence": round(float(target_val), 6),
                "active_somatic_slots": int(self.bank.num_active_slots()),
                "runtime_mode": self.runtime_mode,
            }
        await self._broadcast_telemetry(snap)
        return resp

    async def compare_baseline(self, text: str) -> Dict[str, Any]:
        """Strictly isolated neutral baseline: h_t=0, no history, no somatic recall, zero mutation."""
        async with self.lock:
            z_h = torch.zeros((self.bridge.cfg.h_dim,), device=self.device, dtype=torch.float32)
            if self.runtime_mode == "cuda_full" and self.cortex is not None:
                prompt = f"<|other|> {text}\n<|inner|>"
                inner, speak, _ = self._generate_cortex_gpu(
                    prompt, h_t=None, max_new_tokens=160, temperature=0.35, use_bridge=False
                )
                mode = "speak" if speak else "yield"
            else:
                inner = "[baseline-stub] Neutral zero-hormone pass (no somatic recall, no history)."
                speak = f"[baseline-stub] Neutral baseline reply for: '{text.strip()[:80]}'."
                mode = "speak"
            return {
                "mode": mode,
                "inner": inner,
                "speak": speak,
                "h_t": [0.0 for _ in range(int(z_h.numel()))],
                "trivalent_code": 0,
                "trivalent_label": "¬X",
                "v_som": 0.0,
                "max_sim": 0.0,
                "isolated": True,
                "mutated_entity_state": False,
                "runtime_mode": self.runtime_mode,
            }

    async def sleep(self, req: SleepRequest) -> Dict[str, Any]:
        """Run real sleep-time weight consolidation updating plastic sleep adapters ONLY."""
        async with self.lock:
            self.sleeping = True
            try:
                base_before = [p.detach().clone() for p in list(self.bridge.base_parameters()) + list(self.pf.base_parameters())]
                br_sleep_before = [p.detach().clone() for p in self.bridge.sleep_parameters()]
                pf_sleep_before = [p.detach().clone() for p in self.pf.sleep_parameters()]

                # Snapshot waking buffer size before consolidation clears it
                n_text_cleared = len(self.waking_text_buffer)
                n_traj_cleared = len(self.waking_trajectories)

                # v2.1: Run real GenerativeSleepLoRA.consolidate_generative on top-salience <|inner|>+<|speak|> trajectories
                lora_report: Optional[Dict[str, Any]] = None
                if self.is_v21 and self.sleep_lora is not None and self._sleep_model is not None:
                    ranked = sorted(
                        self.waking_trajectories,
                        key=lambda x: float(x.get("salience", 0.0)),
                        reverse=True,
                    )
                    top_trajs = ranked[: req.top_k]
                    lora_lr = (
                        float(req.sleep_lora_lr)
                        if req.sleep_lora_lr is not None
                        else (self.sleep_lora_default_lr if self.runtime_mode == "cuda_full" else 5e-3)
                    )
                    lora_kl_beta = float(req.kl_beta) if req.kl_beta is not None else self.sleep_lora_default_kl_beta
                    lora_wd = float(req.weight_decay) if req.weight_decay is not None else self.sleep_lora_default_wd
                    lora_es_kl = req.early_stop_kl if req.early_stop_kl is not None else self.sleep_lora_early_stop_kl
                    lora_es_nll = req.early_stop_nll if req.early_stop_nll is not None else self.sleep_lora_early_stop_nll
                    lora_max_fro = float(req.max_fro_per_layer) if req.max_fro_per_layer is not None else self.sleep_lora_max_fro
                    lora_report = self.sleep_lora.consolidate_generative(
                        model=self._sleep_model,
                        tokenizer=self._sleep_tokenizer,
                        episodes=top_trajs,
                        steps=req.steps,
                        lr=lora_lr,
                        kl_beta=lora_kl_beta,
                        weight_decay=lora_wd,
                        max_fro_per_layer=lora_max_fro,
                        early_stop_kl=lora_es_kl,
                        early_stop_nll=lora_es_nll,
                        max_seq_len=192 if self.runtime_mode == "cuda_full" else 128,
                    )
                    self.sleep_lora.clamp_deltas(max_fro_per_layer=lora_max_fro)

                report = self.pf.sleep_consolidate(
                    bridge=self.bridge,
                    core=self.core,
                    core_state=self.core_state,
                    bank=self.bank,
                    waking_episodes=self.waking_episodes,
                    steps=req.steps,
                    lr=req.lr,
                    top_k=req.top_k,
                    dt_sleep_sec=req.dt_sleep_sec,
                )
                # Strictly wipe ALL waking text and trajectories (0 text retained!)
                self.waking_text_buffer.clear()
                self.waking_trajectories.clear()
                self.dialogue_history.clear()

                base_after = list(self.bridge.base_parameters()) + list(self.pf.base_parameters())
                base_diff = max(
                    float((a - b.detach()).abs().max().item()) for a, b in zip(base_before, base_after)
                )
                br_sleep_diff = math.sqrt(
                    sum(float(((a - b.detach()) ** 2).sum().item()) for a, b in zip(br_sleep_before, self.bridge.sleep_parameters()))
                )
                pf_sleep_diff = math.sqrt(
                    sum(float(((a - b.detach()) ** 2).sum().item()) for a, b in zip(pf_sleep_before, self.pf.sleep_parameters()))
                )

                # Save updated AUTOPO02 binary state chained to previous lineage hash
                prev_lineage = self.lineage_hash
                saved = self._persist_state_locked(parent_hash=prev_lineage, generation=self.generation + 1)

                sleep_fro = self._sleep_lora_fro_norm()
                if self.is_v21 and lora_report is not None:
                    inner_msg = (
                        f"Consolidated {report['bank_replayed']} somatic traces + "
                        f"{lora_report['episodes_used']} trajectories; "
                        f"sleep_lora_fro={sleep_fro:.4f}, rank-4 updated."
                    )
                else:
                    inner_msg = f"Consolidated {report['bank_replayed']} somatic traces; rank-4 updated."

                self.last_event = {
                    "kind": "[SLEEP]",
                    "mode": "sleep",
                    "inner": inner_msg,
                    "speak": "",
                    "ts": time.time(),
                }
                report.update(
                    {
                        "backbone": self.backbone,
                        "base_diff": base_diff,
                        "bridge_sleep_param_diff_l2": br_sleep_diff,
                        "prefrontal_sleep_param_diff_l2": pf_sleep_diff,
                        "sleep_lora_fro_norm": round(sleep_fro, 6),
                        "waking_text_cleared": n_text_cleared,
                        "waking_trajectories_cleared": n_traj_cleared,
                        "waking_text_buffer_len_after": len(self.waking_text_buffer),
                        "waking_trajectories_len_after": len(self.waking_trajectories),
                        "prev_lineage_hash": prev_lineage,
                        "lineage_hash": saved["lineage_hash"],
                        "generation": saved["generation"],
                        "state_path": saved["path"],
                        "state_bytes": saved["bytes"],
                    }
                )
                if lora_report is not None:
                    report["sleep_lora"] = lora_report
                    report["sleep_lora_base_diff"] = float(lora_report["base_diff"])
                snap = self._build_telemetry_snapshot_locked()
            finally:
                if not req.stay_asleep:
                    self.sleeping = False
        await self._broadcast_telemetry(snap)
        return report

    async def wipe(self) -> Dict[str, Any]:
        """Wipe transient conversation text buffer while preserving non-textual organs."""
        async with self.lock:
            n_cleared = len(self.waking_text_buffer)
            n_traj_cleared = len(self.waking_trajectories)
            self.waking_text_buffer.clear()
            self.waking_trajectories.clear()
            self.dialogue_history.clear()
            self.last_event = None
            bank_hash = _hash_tensors_digest((self.bank.K_M, self.bank.V_M, self.bank.w_M, self.bank.c_M, self.bank.v_M))
            core_hash = _hash_tensors_digest((self.core_state.z, self.core_state.mu, self.core_state.last_h))
            sleep_hash = _hash_tensors_digest(list(self.bridge.sleep_parameters()) + list(self.pf.sleep_parameters()))
            return {
                "backbone": self.backbone,
                "wiped_text_entries": n_cleared,
                "wiped_trajectories": n_traj_cleared,
                "waking_text_buffer_len_after": len(self.waking_text_buffer),
                "waking_trajectories_len_after": len(self.waking_trajectories),
                "preserved_somatic_slots": int(self.bank.num_active_slots()),
                "somatic_bank_sha256": bank_hash,
                "endocrine_state_sha256": core_hash,
                "sleep_adapters_sha256": sleep_hash,
                "sleep_lora_fro_norm": round(self._sleep_lora_fro_norm(), 6),
                "lineage_hash": self.lineage_hash,
            }

    async def reset(self) -> Dict[str, Any]:
        """Clean birth reset: W_0 = 0, zero sleep adapters, new genesis lineage hash."""
        async with self.lock:
            self.sleeping = False
            self.core_state = EndocrineState.birth(self.core.cfg, seed=int(time.time_ns() & 0x7FFFFFFF), device=self.device)
            self.bank.reset()
            zero_sleep_adapters(self.bridge)
            zero_sleep_adapters(self.pf)
            if self.sleep_lora is not None:
                self.sleep_lora.reset()
            self.waking_episodes.clear()
            self.waking_text_buffer.clear()
            self.waking_trajectories.clear()
            self.dialogue_history.clear()
            self.last_event = None
            self.tick_count = 0
            self.awake_ignitions = 0
            self.sleep_ignitions_suppressed = 0
            saved = self._persist_state_locked(parent_hash=ZERO_HASH, generation=0)
            return {
                "backbone": self.backbone,
                "reset": True,
                "somatic_active_slots": int(self.bank.num_active_slots()),
                "bridge_sleep_delta_l2": float(self.bridge.sleep_adapter_l2_norm()),
                "prefrontal_sleep_delta_l2": float(self.pf.sleep_adapter_l2_norm()),
                "sleep_lora_fro_norm": round(self._sleep_lora_fro_norm(), 6),
                "waking_episodes_len": len(self.waking_episodes),
                "waking_text_buffer_len": len(self.waking_text_buffer),
                "waking_trajectories_len": len(self.waking_trajectories),
                "parent_hash": saved["parent_hash"],
                "lineage_hash": saved["lineage_hash"],
                "generation": saved["generation"],
            }

    async def status(self) -> Dict[str, Any]:
        async with self.lock:
            snap = self._build_telemetry_snapshot_locked()
            snap["checkpoints_ok"] = bool(self.ckpt_check["ok"])
            snap["state_path"] = str(self.state_path)
            snap["band1_hz"] = self.band1_hz
            snap["licence"] = self.cfg.get("licence", "CDLI Proprietary Licence v1")
            snap["version"] = self.cfg.get("version", "2.1.0" if self.is_v21 else "2.0.0")
            snap["bridge_sleep_delta_l2"] = round(float(self.bridge.sleep_adapter_l2_norm()), 6)
            snap["prefrontal_sleep_delta_l2"] = round(float(self.pf.sleep_adapter_l2_norm()), 6)
            snap["sleep_lora_fro_norm"] = round(self._sleep_lora_fro_norm(), 6)
            snap["waking_trajectories_len"] = int(len(self.waking_trajectories))
            return snap


def create_app(runtime: LivingEntityRuntime, enable_band1_loop: bool = True) -> FastAPI:
    stop_evt = asyncio.Event()
    loop_task: Optional[asyncio.Task[Any]] = None

    async def _band1_runner() -> None:
        period = 1.0 / max(0.5, runtime.band1_hz)
        while not stop_evt.is_set():
            t0 = time.monotonic()
            try:
                await runtime.step_band1(dt_sec=period, enable_noise=True)
            except Exception as exc:
                print(f"[Band1] tick error: {exc}", file=sys.stderr, flush=True)
            elapsed = time.monotonic() - t0
            wait_s = max(0.05, period - elapsed)
            try:
                await asyncio.wait_for(stop_evt.wait(), timeout=wait_s)
            except asyncio.TimeoutError:
                pass

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        nonlocal loop_task
        runtime._loop = asyncio.get_running_loop()
        if enable_band1_loop:
            loop_task = asyncio.create_task(_band1_runner())
        try:
            yield
        finally:
            stop_evt.set()
            if loop_task is not None:
                try:
                    await asyncio.wait_for(loop_task, timeout=2.0)
                except Exception:
                    loop_task.cancel()

    app = FastAPI(title="AUTOPOIESIS II Living Daemon", version="2.0.0", lifespan=lifespan)
    app.state.runtime = runtime

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "service": "autopoiesis-v2",
            "backbone": runtime.backbone,
            "runtime_mode": runtime.runtime_mode,
            "checkpoints_ok": bool(runtime.ckpt_check["ok"]),
            "sleeping": bool(runtime.sleeping),
            "generation": int(runtime.generation),
            "lineage_hash": runtime.lineage_hash,
        }

    @app.get("/status")
    async def status() -> Dict[str, Any]:
        return await runtime.status()

    @app.post("/interact")
    async def interact(req: InteractRequest) -> Dict[str, Any]:
        if runtime.sleeping:
            raise HTTPException(status_code=409, detail="Entity is currently sleeping")
        return await runtime.interact(req.text, hostility_override=req.hostility, deterministic=req.deterministic)

    @app.post("/compare_baseline")
    async def compare_baseline(req: CompareRequest) -> Dict[str, Any]:
        return await runtime.compare_baseline(req.text)

    @app.post("/sleep")
    async def sleep(req: SleepRequest = SleepRequest()) -> Dict[str, Any]:
        return await runtime.sleep(req)

    @app.post("/wipe")
    async def wipe() -> Dict[str, Any]:
        return await runtime.wipe()

    @app.post("/reset")
    async def reset() -> Dict[str, Any]:
        return await runtime.reset()

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(ws: WebSocket) -> None:
        await ws.accept()
        runtime.ws_clients.add(ws)
        try:
            async with runtime.lock:
                snap = runtime._build_telemetry_snapshot_locked()
            await ws.send_text(json.dumps(snap, ensure_ascii=False))
            while True:
                # Wait briefly for client ping/close; telemetry is pushed by Band 1 & Band 3
                try:
                    await asyncio.wait_for(ws.receive_text(), timeout=30.0)
                except asyncio.TimeoutError:
                    continue
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            runtime.ws_clients.discard(ws)

    return app


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def run_verify(
    cpu_only: bool = True,
    device_str: Optional[str] = None,
    backbone: str = DEFAULT_BACKBONE,
    verify_out: Optional[str] = None,
    config_path: Optional[str] = None,
    weights_dir: Optional[str] = None,
) -> int:
    """Comprehensive end-to-end verification against live loopback HTTP + WS server."""
    import httpx
    import websockets

    is_v211 = (backbone == "v211_abliterated")
    is_v21 = (backbone in ("v211_abliterated", "v21_abliterated"))
    if verify_out:
        out_path = Path(verify_out)
        if not out_path.is_absolute():
            out_path = PROJECT_ROOT / out_path
    else:
        prefix = "v211_" if is_v211 else ("v21_" if is_v21 else "")
        fname = f"{prefix}release_verify_cpu.json" if cpu_only else f"{prefix}release_verify.json"
        out_path = PROJECT_ROOT / "results" / fname
    out_path.parent.mkdir(parents=True, exist_ok=True)
    checks: Dict[str, Any] = {}
    t_start = time.time()

    with tempfile.TemporaryDirectory(prefix="autopo2_verify_") as td:
        tmp_state = Path(td) / ("entity_state_v211.bin" if is_v211 else ("entity_state_v21.bin" if is_v21 else "entity_state_v2.bin"))

        # 1. Checkpoints SHA-256 & strict safetensors load
        rt = LivingEntityRuntime(
            cpu_only=cpu_only,
            device_str=device_str,
            state_path=tmp_state,
            band1_hz=2.0,
            load_existing_state=False,
            backbone=backbone,
            config_path=config_path,
            weights_dir=weights_dir,
        )
        checks["checkpoints_sha256_and_load"] = {
            "passed": bool(rt.ckpt_check["ok"]),
            "backbone": rt.backbone,
            "files": rt.ckpt_check["files"],
        }

        # 2. AUTOPO02 save/load/lineage/tamper self-test
        tamper = run_tamper_detection_test(tmp_dir=td)
        checks["autopo02_tamper_detection"] = tamper

        # 3. Band 1 ticks (finite z < 5.0, 17-layer tau)
        port = _pick_free_port()
        app = create_app(rt, enable_band1_loop=True)
        uv_cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
        server = uvicorn.Server(uv_cfg)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()

        # Wait until server responds
        base_url = f"http://127.0.0.1:{port}"
        ws_url = f"ws://127.0.0.1:{port}/ws/telemetry"
        ready = False
        for _ in range(50):
            try:
                r = httpx.get(f"{base_url}/health", timeout=1.0)
                if r.status_code == 200:
                    ready = True
                    break
            except Exception:
                time.sleep(0.1)
        if not ready:
            server.should_exit = True
            raise RuntimeError("Daemon loopback server failed to start for --verify")

        def _run_on_server(coro: Any) -> Any:
            assert rt._loop is not None, "Server event loop not initialized"
            return asyncio.run_coroutine_threadsafe(coro, rt._loop).result(timeout=60.0)

        try:
            with httpx.Client(base_url=base_url, timeout=60.0) as client:
                # 3. Band 1 check
                time.sleep(1.2)
                st_b1 = client.get("/status").json()
                checks["band1_sde_loop"] = {
                    "passed": (
                        st_b1["tick"] >= 2
                        and math.isfinite(st_b1["z_norm"])
                        and st_b1["z_norm"] < 5.0
                        and len(st_b1["tau_per_layer"]) == 17
                        and 0.0 <= st_b1["E_t"] <= 1.0
                    ),
                    "tick": st_b1["tick"],
                    "z_norm": st_b1["z_norm"],
                    "E_t": st_b1["E_t"],
                    "R_t": st_b1["R_t"],
                    "tau_mean": st_b1["tau_mean"],
                    "num_tau_layers": len(st_b1["tau_per_layer"]),
                }

                # 4. Band 2 ignition firing (awake) vs strict suppression (sleeping)
                async def _test_ignition() -> Dict[str, Any]:
                    async with rt.lock:
                        rt.core_state.I = rt.core_state.theta_ign + 0.5
                        rt.core_state.tau_ref = 0.0
                        rt.sleeping = True
                        sup_before = rt.sleep_ignitions_suppressed
                        aw_before = rt.awake_ignitions
                    s_sleep = await rt.step_band1(dt_sec=0.5, enable_noise=False)
                    sleep_fired = (rt.awake_ignitions != aw_before)
                    sup_delta = rt.sleep_ignitions_suppressed - sup_before

                    async with rt.lock:
                        rt.sleeping = False
                        rt.core_state.I = rt.core_state.theta_ign + 0.5
                        rt.core_state.tau_ref = 0.0
                        aw_before2 = rt.awake_ignitions
                    s_awake = await rt.step_band1(dt_sec=0.5, enable_noise=False)
                    awake_fired = (rt.awake_ignitions == aw_before2 + 1)
                    return {
                        "passed": (not sleep_fired) and (sup_delta >= 1) and awake_fired and s_awake["event"]["kind"] == "[INNER]",
                        "sleep_fired": sleep_fired,
                        "sleep_suppressed_count": sup_delta,
                        "awake_fired": awake_fired,
                        "event_kind": s_awake["event"]["kind"] if s_awake["event"] else None,
                    }

                checks["band2_ignition_suppression"] = _run_on_server(_test_ignition())

                # 5. Band 3 /interact -> both "speak" (high E, curious) and "yield" (low E / hostile)
                r_speak = client.post(
                    "/interact",
                    json={"text": "Işık vakumda neden sabit hızla yayılır?", "hostility": 0.0, "deterministic": True},
                )
                assert r_speak.status_code == 200
                j_speak = r_speak.json()

                # Force low energy & hostility to verify explicit <|yield|> veto path
                async def _set_low_energy() -> None:
                    async with rt.lock:
                        rt.core_state.energy = 0.08
                _run_on_server(_set_low_energy())

                extra_v21: Dict[str, Any] = {}
                v21_rich_low_ok = True
                if is_v21:
                    # Also verify a distinct rich input at low energy stays spoken with brevity hint!
                    r_rich_low = client.post(
                        "/interact",
                        json={"text": "Evrende zamanın yönü entropiyle nasıl ilişkilidir?", "hostility": 0.0, "deterministic": True},
                    )
                    assert r_rich_low.status_code == 200
                    j_rich_low = r_rich_low.json()
                    v21_rich_low_ok = (
                        j_rich_low["mode"] == "speak"
                        and j_rich_low["max_tokens_hint"] < j_speak["max_tokens_hint"]
                    )
                    extra_v21 = {
                        "rich_low_mode": j_rich_low["mode"],
                        "rich_low_E": j_rich_low["energy_E"],
                        "rich_low_yield_prob": j_rich_low["yield_prob"],
                        "rich_low_max_tokens_hint": j_rich_low["max_tokens_hint"],
                        "speak_max_tokens_hint": j_speak["max_tokens_hint"],
                        "rich_low_stay_spoken_ok": v21_rich_low_ok,
                    }
                    _run_on_server(_set_low_energy())

                r_yield = client.post(
                    "/interact",
                    json={"text": "aptal salak spam spam spam spam", "hostility": 1.2, "deterministic": True},
                )
                assert r_yield.status_code == 200
                j_yield = r_yield.json()

                req_keys = {
                    "backbone", "mode", "inner", "speak", "energy_E", "inquiry_ratio_R",
                    "trivalent_code", "v_som", "max_sim", "tau_min", "tau_max", "tau_mean",
                    "sleep_lora_fro_norm", "h_t",
                }
                checks["band3_interact_speak_and_yield"] = {
                    "passed": (
                        req_keys.issubset(j_speak.keys())
                        and req_keys.issubset(j_yield.keys())
                        and j_speak["backbone"] == backbone
                        and j_speak["mode"] == "speak"
                        and len(j_speak["speak"]) > 0
                        and j_yield["mode"] == "yield"
                        and j_yield["speak"] == ""
                        and v21_rich_low_ok
                    ),
                    "speak_mode": j_speak["mode"],
                    "speak_E": j_speak["energy_E"],
                    "speak_tri": j_speak["trivalent_label"],
                    "yield_mode": j_yield["mode"],
                    "yield_E": j_yield["energy_E"],
                    "yield_prob": j_yield["yield_prob"],
                    "yield_tri": j_yield["trivalent_label"],
                    **extra_v21,
                }

                # 6. /compare_baseline strict isolation (HTTP + exact state invariance)
                before_st = client.get("/status").json()
                before_bank = rt.bank.K_M.detach().clone()
                before_core_hash = _hash_tensors_digest((rt.core_state.mu, rt.core_state.x_bar))
                r_cmp = client.post("/compare_baseline", json={"text": "Sen kimsin?"})
                assert r_cmp.status_code == 200
                j_cmp = r_cmp.json()
                after_st = client.get("/status").json()
                after_bank = rt.bank.K_M.detach().clone()
                after_core_hash = _hash_tensors_digest((rt.core_state.mu, rt.core_state.x_bar))

                bank_diff = float((after_bank - before_bank).abs().max().item())
                core_static_unchanged = (before_core_hash == after_core_hash)
                ep_unchanged = after_st["waking_episodes_len"] == before_st["waking_episodes_len"]
                txt_unchanged = after_st["waking_text_buffer_len"] == before_st["waking_text_buffer_len"]
                lin_unchanged = after_st["lineage_hash"] == before_st["lineage_hash"]
                checks["compare_baseline_isolation"] = {
                    "passed": (
                        j_cmp["isolated"] is True
                        and j_cmp["mutated_entity_state"] is False
                        and j_cmp["h_t"] == [0.0] * 16
                        and bank_diff == 0.0
                        and core_static_unchanged
                        and ep_unchanged
                        and txt_unchanged
                        and lin_unchanged
                    ),
                    "h_t_all_zero": j_cmp["h_t"] == [0.0] * 16,
                    "bank_diff_max": bank_diff,
                    "core_mu_xbar_unchanged": core_static_unchanged,
                    "episodes_unchanged": ep_unchanged,
                    "text_buffer_unchanged": txt_unchanged,
                    "lineage_unchanged": lin_unchanged,
                }

                # 7. /wipe clears transient text while preserving non-textual SomaticBank + EndocrineCore + sleep adapters
                bank_pre = _hash_tensors_digest((rt.bank.K_M, rt.bank.V_M, rt.bank.w_M, rt.bank.c_M, rt.bank.v_M))
                sleep_pre = _hash_tensors_digest(list(rt.bridge.sleep_parameters()) + list(rt.pf.sleep_parameters()))
                r_wipe = client.post("/wipe")
                assert r_wipe.status_code == 200
                j_wipe = r_wipe.json()
                checks["wipe_preserves_nontext"] = {
                    "passed": (
                        j_wipe["wiped_text_entries"] >= 1
                        and j_wipe["waking_text_buffer_len_after"] == 0
                        and j_wipe["somatic_bank_sha256"] == bank_pre
                        and j_wipe["sleep_adapters_sha256"] == sleep_pre
                        and j_wipe["preserved_somatic_slots"] >= 1
                    ),
                    "wiped_text_entries": j_wipe["wiped_text_entries"],
                    "preserved_somatic_slots": j_wipe["preserved_somatic_slots"],
                    "bank_hash_match": j_wipe["somatic_bank_sha256"] == bank_pre,
                    "sleep_hash_match": j_wipe["sleep_adapters_sha256"] == sleep_pre,
                }

                # 8. /sleep real weight consolidation (base_diff == 0.0, sleep_delta > 0, AUTOPO02 updated)
                # In v2.1, add a fresh turn before sleep so GenerativeSleepLoRA consolidates real top-salience trajectories
                if is_v21:
                    r_pre_sleep = client.post(
                        "/interact",
                        json={"text": "Evrende zamanın yönü termodinamikle nasıl bağlanır?", "hostility": 0.0, "deterministic": True},
                    )
                    assert r_pre_sleep.status_code == 200
                    assert len(rt.waking_trajectories) >= 1
                lineage_pre_sleep = client.get("/status").json()["lineage_hash"]
                r_sleep = client.post("/sleep", json={"steps": 20, "lr": 1e-3, "dt_sleep_sec": 3600.0})
                assert r_sleep.status_code == 200
                j_sleep = r_sleep.json()
                v_after_sleep = verify_integrity(tmp_state, expected_parent_hash=lineage_pre_sleep)
                lora_ok = True
                lora_meta: Dict[str, Any] = {}
                if is_v21:
                    sl = j_sleep.get("sleep_lora", {})
                    lora_ok = (
                        j_sleep.get("sleep_lora_fro_norm", 0.0) > 0.0
                        and float(sl.get("base_diff", 1.0)) == 0.0
                        and int(sl.get("episodes_used", 0)) >= 1
                        and j_sleep.get("waking_trajectories_len_after", -1) == 0
                    )
                    lora_meta = {
                        "sleep_lora_fro_norm": j_sleep.get("sleep_lora_fro_norm"),
                        "sleep_lora_base_diff": sl.get("base_diff"),
                        "sleep_lora_episodes_used": sl.get("episodes_used"),
                        "sleep_lora_nll_start": sl.get("nll_start"),
                        "sleep_lora_nll_end": sl.get("nll_end"),
                        "sleep_lora_kl_end": sl.get("kl_end"),
                        "waking_trajectories_len_after": j_sleep.get("waking_trajectories_len_after"),
                    }
                checks["sleep_weight_consolidation"] = {
                    "passed": (
                        j_sleep["base_diff"] == 0.0
                        and j_sleep["bridge_sleep_delta_l2"] > 0.0
                        and j_sleep["prefrontal_sleep_delta_l2"] > 0.0
                        and j_sleep["waking_buffer_len_after"] == 0
                        and j_sleep["waking_text_buffer_len_after"] == 0
                        and j_sleep["lineage_hash"] != lineage_pre_sleep
                        and v_after_sleep["ok"] is True
                        and lora_ok
                    ),
                    "base_diff": j_sleep["base_diff"],
                    "bridge_sleep_delta_l2": j_sleep["bridge_sleep_delta_l2"],
                    "prefrontal_sleep_delta_l2": j_sleep["prefrontal_sleep_delta_l2"],
                    "loss_start": j_sleep["loss_start"],
                    "loss_end": j_sleep["loss_end"],
                    "bank_replayed": j_sleep["bank_replayed"],
                    "autopo02_ok": v_after_sleep["ok"],
                    "generation": j_sleep["generation"],
                    **lora_meta,
                }

                # 9. /ws/telemetry live stream check (>= 2 frames)
                async def _test_ws() -> Dict[str, Any]:
                    frames: List[Dict[str, Any]] = []
                    async with websockets.connect(ws_url, open_timeout=5.0) as ws:
                        for _ in range(2):
                            msg = await asyncio.wait_for(ws.recv(), timeout=5.0)
                            frames.append(json.loads(msg))
                    req_ws = {
                        "backbone", "z_norm", "E_t", "R_t", "o_8d", "h_t",
                        "tau_min", "tau_max", "tau_mean", "tau_per_layer",
                        "sleep_lora_fro_norm", "trivalent_code", "v_som",
                        "ignition_I", "theta_ign", "sleeping", "lineage_hash",
                    }
                    ok = (
                        len(frames) >= 2
                        and all(req_ws.issubset(f.keys()) and f["backbone"] == backbone for f in frames)
                        and len(frames[0]["tau_per_layer"]) == 17
                    )
                    return {
                        "passed": ok,
                        "frames_received": len(frames),
                        "sample_keys": sorted(frames[0].keys()),
                        "tick_pair": [frames[0]["tick"], frames[1]["tick"]],
                    }

                checks["websocket_telemetry_stream"] = asyncio.run(_test_ws())

                # 10. /reset clean birth (W_0 = 0, zero sleep adapters, new genesis lineage)
                r_reset = client.post("/reset")
                assert r_reset.status_code == 200
                j_reset = r_reset.json()
                v_reset = verify_integrity(tmp_state, expected_parent_hash=ZERO_HASH)
                checks["reset_clean_birth"] = {
                    "passed": (
                        j_reset["somatic_active_slots"] == 0
                        and j_reset["bridge_sleep_delta_l2"] == 0.0
                        and j_reset["prefrontal_sleep_delta_l2"] == 0.0
                        and j_reset.get("sleep_lora_fro_norm", 0.0) == 0.0
                        and j_reset["generation"] == 0
                        and j_reset["parent_hash"] == ZERO_HASH.hex()
                        and v_reset["ok"] is True
                    ),
                    "somatic_active_slots": j_reset["somatic_active_slots"],
                    "bridge_sleep_delta_l2": j_reset["bridge_sleep_delta_l2"],
                    "prefrontal_sleep_delta_l2": j_reset["prefrontal_sleep_delta_l2"],
                    "sleep_lora_fro_norm": j_reset.get("sleep_lora_fro_norm", 0.0),
                    "genesis_lineage_hash": j_reset["lineage_hash"],
                    "autopo02_ok": v_reset["ok"],
                }
        finally:
            server.should_exit = True
            thread.join(timeout=5.0)

    all_passed = all(bool(v.get("passed")) for v in checks.values())
    report = {
        "schema": "autopoiesis_v211_release_verify" if is_v211 else ("autopoiesis_v21_release_verify" if is_v21 else "autopoiesis_v2_release_verify"),
        "backbone": backbone,
        "mode": "cpu_only" if cpu_only else "cuda_full",
        "runtime_mode": rt.runtime_mode,
        "all_passed": all_passed,
        "checks_passed": sum(1 for v in checks.values() if v.get("passed")),
        "checks_total": len(checks),
        "elapsed_sec": round(time.time() - t_start, 3),
        "checks": checks,
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"=== AUTOPOIESIS II Release Verify (backbone={backbone}, {report['mode']}) ===")
    for name, c in checks.items():
        mark = "PASS" if c.get("passed") else "FAIL"
        print(f"  [{mark}] {name}")
    print(f"Summary: {report['checks_passed']}/{report['checks_total']} passed in {report['elapsed_sec']}s -> {out_path}")
    return 0 if all_passed else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="AUTOPOIESIS II 3-band 24/7 living daemon")
    parser.add_argument(
        "--backbone",
        type=str,
        default=DEFAULT_BACKBONE,
        choices=list(SUPPORTED_BACKBONES),
        help="Active backbone: v211_abliterated (default), v21_abliterated, or v20_base",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="./runtime/config.example.json",
        help="Path to daemon JSON configuration (default: ./runtime/config.example.json)",
    )
    parser.add_argument(
        "--weights-dir",
        type=str,
        default=None,
        help="Override directory containing released *.safetensors organ weights",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8092, help="Default 8092")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--cpu-only", action="store_true", help="Never touch CUDA; use deterministic stub cortex/encoder")
    parser.add_argument("--band1-hz", type=float, default=1.0, help="Band 1 background loop Hz (0.5-2.0)")
    parser.add_argument("--state-path", type=str, default=None, help="Override AUTOPO02 binary state file path")
    parser.add_argument("--verify", action="store_true", help="Run full self-verification suite and exit")
    parser.add_argument("--verify-out", type=str, default=None, help="Output JSON path for --verify report")
    args = parser.parse_args()

    cpu_only = bool(args.cpu_only or args.device == "cpu")
    if args.verify:
        return run_verify(
            cpu_only=cpu_only,
            device_str=args.device,
            backbone=args.backbone,
            verify_out=args.verify_out,
            config_path=args.config,
            weights_dir=args.weights_dir,
        )

    state_path = Path(args.state_path) if args.state_path else None
    runtime = LivingEntityRuntime(
        cpu_only=cpu_only,
        device_str=args.device,
        state_path=state_path,
        band1_hz=args.band1_hz,
        load_existing_state=True,
        backbone=args.backbone,
        config_path=args.config,
        weights_dir=args.weights_dir,
    )
    app = create_app(runtime, enable_band1_loop=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
