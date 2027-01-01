"""
Organ 1: Turkish Sensory Ear (Qwen3-Embedding-0.6B + Residual Register Adapter).

Architecture:
  Frozen Qwen3-Embedding-0.6B (d_e = 1024, L2-normalized)
  Residual adapter:
    e_out = F.normalize(e + 0.35 * mlp(ln(e)), dim=-1)
    where ln = LayerNorm(1024)
          mlp = Linear(1024, 512) -> GELU -> Dropout(0.1) -> Linear(512, 1024) [zero-init]
  Auxiliary 5-class register head:
    Linear(1024, 5) over:
      0: slang_hostility
      1: dry_irony
      2: sincere_curiosity
      3: repetitive_spam
      4: neutral_prose
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

DEFAULT_ENCODER_PATH = os.environ.get("AUTOPO_ENCODER_PATH", "Qwen/Qwen3-Embedding-0.6B")
DEFAULT_ADAPTER_PATH = os.environ.get("AUTOPO_EAR_ADAPTER_PATH", "./weights/v211_sensory_ear_tr.safetensors")

REGISTER_LABELS: Tuple[str, ...] = (
    "slang_hostility",
    "dry_irony",
    "sincere_curiosity",
    "repetitive_spam",
    "neutral_prose",
)
LABEL_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(REGISTER_LABELS)}
ID_TO_LABEL: Dict[int, str] = {i: name for i, name in enumerate(REGISTER_LABELS)}

EMBED_DIM = 1024
HIDDEN_DIM = 512
RESIDUAL_SCALE = 0.35
NUM_CLASSES = len(REGISTER_LABELS)


class SensoryEarAdapter(nn.Module):
    """Tiny residual register adapter + auxiliary 5-class head over frozen 1024-d embeddings."""

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        hidden_dim: int = HIDDEN_DIM,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.1,
        residual_scale: float = RESIDUAL_SCALE,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.residual_scale = residual_scale

        self.ln = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        # Zero-init final linear layer so initial output equals normalized base embedding
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

        self.reg_head = nn.Linear(embed_dim, num_classes)

    def forward(self, e: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            e: L2-normalized frozen embeddings of shape [..., embed_dim]
        Returns:
            e_out: L2-normalized adapted embeddings of shape [..., embed_dim]
            logits: Register classification logits of shape [..., num_classes]
        """
        h = self.ln(e)
        h = self.drop(self.act(self.fc1(h)))
        delta = self.fc2(h)
        e_out = F.normalize(e + self.residual_scale * delta, dim=-1)
        logits = self.reg_head(e_out)
        return e_out, logits

    def adapter_param_count(self) -> int:
        """Parameter count of the residual adapter only (excluding auxiliary head)."""
        return sum(
            p.numel()
            for name, p in self.named_parameters()
            if not name.startswith("reg_head.")
        )

    def total_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def save_safetensors(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(
            sd,
            str(out_path),
            metadata={
                "embed_dim": str(self.embed_dim),
                "hidden_dim": str(self.hidden_dim),
                "num_classes": str(self.num_classes),
                "residual_scale": str(self.residual_scale),
                "labels": ",".join(REGISTER_LABELS),
            },
        )
        return out_path

    @classmethod
    def load_safetensors(
        cls,
        path: str | Path = DEFAULT_ADAPTER_PATH,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "SensoryEarAdapter":
        sd = load_file(str(path), device=str(device))
        adapter = cls()
        adapter.load_state_dict(sd, strict=True)
        return adapter.to(device=device, dtype=dtype)


def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Standard Qwen3-Embedding last-token pooling (handles left or right padding)."""
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths
    ]


class SensoryEar(nn.Module):
    """End-to-end Sensory Ear wrapping frozen Qwen3-Embedding-0.6B + SensoryEarAdapter."""

    def __init__(
        self,
        encoder_path: Optional[str | Path] = None,
        adapter_path: Optional[str | Path] = DEFAULT_ADAPTER_PATH,
        device: str | torch.device = "cuda",
        encoder_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        resolved_encoder = str(encoder_path) if encoder_path is not None else DEFAULT_ENCODER_PATH
        self.device_obj = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(resolved_encoder, padding_side="left")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.encoder = AutoModel.from_pretrained(
            resolved_encoder,
            torch_dtype=encoder_dtype,
            attn_implementation="sdpa",
        ).to(self.device_obj)
        self.encoder.eval()
        for p in self.encoder.parameters():
            p.requires_grad_(False)

        if adapter_path is not None and Path(adapter_path).exists():
            self.adapter = SensoryEarAdapter.load_safetensors(
                adapter_path, device=self.device_obj, dtype=torch.float32
            )
        else:
            self.adapter = SensoryEarAdapter().to(device=self.device_obj, dtype=torch.float32)

    @torch.no_grad()
    def encode_base(
        self,
        texts: Sequence[str],
        batch_size: int = 64,
        max_length: int = 256,
    ) -> torch.Tensor:
        """Return L2-normalized frozen Qwen3-Embedding-0.6B vectors [N, 1024] in float32."""
        outs: List[torch.Tensor] = []
        for i in range(0, len(texts), batch_size):
            batch = list(texts[i : i + batch_size])
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(self.device_obj)
            hid = self.encoder(**enc).last_hidden_state
            vec = last_token_pool(hid, enc["attention_mask"]).float()
            vec = F.normalize(vec, p=2, dim=-1)
            outs.append(vec.cpu())
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 64,
        max_length: int = 256,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            e_out: [N, 1024] adapted L2-normalized embeddings (float32 on CPU)
            probs: [N, 5] register class probabilities (float32 on CPU)
            e_base: [N, 1024] frozen base embeddings (float32 on CPU)
        """
        self.adapter.eval()
        e_base = self.encode_base(texts, batch_size=batch_size, max_length=max_length)
        e_out, logits = self.adapter(e_base.to(self.device_obj))
        probs = F.softmax(logits, dim=-1)
        return e_out.cpu(), probs.cpu(), e_base

    def predict_register(self, text: str) -> Dict[str, object]:
        e_out, probs, _ = self.encode([text], batch_size=1)
        p = probs[0]
        idx = int(torch.argmax(p).item())
        return {
            "label": ID_TO_LABEL[idx],
            "label_id": idx,
            "confidence": float(p[idx].item()),
            "probs": {REGISTER_LABELS[i]: float(p[i].item()) for i in range(NUM_CLASSES)},
            "embedding": e_out[0],
        }
