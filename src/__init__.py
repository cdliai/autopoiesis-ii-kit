"""
AUTOPOIESIS II Modular Neuromodulatory Organs (CDLI-451 v1.0 Release).

Exports the four released organ families (total ~37.06 MiB safetensors):
  - EndocrineCore / EndocrineCoreV21     (continuous-time SDE homeostasis)
  - SomaticBank / SomaticBankV21         (zero-text trivalent Modern Hopfield memory)
  - NeuromodBridge / NeuromodBridgeV21   (zero-identity q_norm + FiLM hooks, L14..L30)
  - PrefrontalExec / PrefrontalExecV21   (channel & silence veto executive gate)
  - SensoryEarAdapter / SensoryEar       (register adapter over frozen Qwen3-Embedding-0.6B)
  - GenerativeSleepLoRA                  (rank-8 KL-guarded sleep consolidation adapters)
"""

from __future__ import annotations

from .endocrine_core import EndocrineConfig, EndocrineCore, EndocrineState
from .neuromod_bridge import NeuromodBridge, NeuromodBridgeConfig
from .prefrontal_exec import PrefrontalConfig, PrefrontalExec
from .sensory_ear import SensoryEar, SensoryEarAdapter
from .somatic_bank import SomaticBank, SomaticBankConfig, trivalent_code
from .v21_organs import (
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
from .v21_sleep_lora import GenerativeSleepLoRA, SleepLoRAConfig

__all__ = [
    "EndocrineConfig",
    "EndocrineCore",
    "EndocrineState",
    "EndocrineConfigV21",
    "EndocrineCoreV21",
    "SomaticBank",
    "SomaticBankConfig",
    "SomaticBankConfigV21",
    "SomaticBankV21",
    "trivalent_code",
    "NeuromodBridge",
    "NeuromodBridgeConfig",
    "NeuromodBridgeConfigV21",
    "NeuromodBridgeV21",
    "PrefrontalConfig",
    "PrefrontalExec",
    "PrefrontalConfigV21",
    "PrefrontalExecV21",
    "SensoryEar",
    "SensoryEarAdapter",
    "extract_register_valence",
    "GenerativeSleepLoRA",
    "SleepLoRAConfig",
]
