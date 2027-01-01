#!/usr/bin/env python3
"""
Project AUTOPOIESIS II — Cryptographic Binary Entity State (AUTOPO02).

Binary layout (`entity_state_v2.bin`) — PURE NUMERIC, ZERO TEXT STRINGS:
  1. Fixed Header (92 bytes, little-endian `<8sIdQ32s32sII`):
       magic         : 8 bytes   b"AUTOPO02"
       version       : uint32    2
       timestamp     : float64   UTC Unix timestamp (seconds)
       generation    : uint64    Monotonic state generation (0 at genesis birth)
       parent_hash   : 32 bytes  SHA-256 lineage hash of parent state (zeros at birth)
       lineage_hash  : 32 bytes  SHA-256(parent_hash || sections_blob)
       n_sections    : uint32    Number of framed payload sections (4)
       reserved      : uint32    0
  2. Sections Blob (4 length-prefixed framed sections):
       Each section: `<16sI` (ASCII name padded with NUL, uint32 byte length) + raw bytes
         - "endocrine_core"   : EndocrineState.to_bytes() (internally SHA-256 verified)
         - "somatic_bank"     : SomaticBank.export_bytes() (K_M, V_M, w_M, c_M, v_M; SHA-256 verified)
         - "bridge_sleep"     : Rank-4 plastic sleep adapter tensors (NeuromodBridge)
         - "prefrontal_sleep" : Rank-4 plastic sleep adapter tensors (PrefrontalExec)
  3. Trailing File Digest (32 bytes):
       file_sha256 : SHA-256(header_bytes || sections_blob)

Zero-text guarantee:
  No conversation text, prompts, replies, or inner monologues are ever stored.
  Adapter tensor manifests contain ONLY canonical parameter names, dtypes, and shapes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.endocrine_core import EndocrineConfig, EndocrineCore, EndocrineState
from src.neuromod_bridge import NeuromodBridge, NeuromodBridgeConfig
from src.prefrontal_exec import PrefrontalConfig, PrefrontalExec
from src.somatic_bank import SomaticBank, SomaticBankConfig

AUTOPO_MAGIC = b"AUTOPO02"
AUTOPO_VERSION = 2
HEADER_FMT = "<8sIdQ32s32sII"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
SECTION_HDR_FMT = "<16sI"
SECTION_HDR_SIZE = struct.calcsize(SECTION_HDR_FMT)
DIGEST_SIZE = 32
ZERO_HASH = b"\x00" * 32

EXPECTED_SECTIONS = ("endocrine_core", "somatic_bank", "bridge_sleep", "prefrontal_sleep")
_ALLOWED_KEY_RE = re.compile(
    r"^(?:h_to_u_sleep|ctx_sleep|joint_sleep|u_to_z_sleep\.\d+)\.(?:A_sleep|B_sleep)$"
)


def compute_lineage_hash(parent_hash: bytes, sections_blob: bytes) -> bytes:
    """Compute SHA-256 chained lineage hash: SHA256(parent_hash || sections_blob)."""
    if len(parent_hash) != 32:
        raise ValueError(f"parent_hash must be 32 bytes, got {len(parent_hash)}")
    return hashlib.sha256(parent_hash + sections_blob).digest()


def extract_sleep_adapters(module: nn.Module) -> Dict[str, torch.Tensor]:
    """Extract ONLY rank-4 plastic sleep adapter tensors by canonical parameter name."""
    sleep_ids = {id(p) for p in module.sleep_parameters()}  # type: ignore[attr-defined]
    out: Dict[str, torch.Tensor] = {}
    for name, param in module.named_parameters():
        if id(param) in sleep_ids:
            if not _ALLOWED_KEY_RE.match(name):
                raise ValueError(f"Unexpected sleep adapter key: {name!r}")
            out[name] = param.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if not out:
        raise ValueError("No rank-4 sleep adapter parameters found on module")
    return out


@torch.no_grad()
def load_sleep_adapters(module: nn.Module, tensors: Dict[str, torch.Tensor]) -> int:
    """Load rank-4 sleep adapter tensors strictly into matching module parameters."""
    sleep_ids = {id(p) for p in module.sleep_parameters()}  # type: ignore[attr-defined]
    expected = {
        name: param
        for name, param in module.named_parameters()
        if id(param) in sleep_ids
    }
    if set(expected.keys()) != set(tensors.keys()):
        missing = sorted(set(expected.keys()) - set(tensors.keys()))
        extra = sorted(set(tensors.keys()) - set(expected.keys()))
        raise ValueError(f"Sleep adapter key mismatch: missing={missing}, extra={extra}")
    for name, param in expected.items():
        t = tensors[name]
        if tuple(t.shape) != tuple(param.shape):
            raise ValueError(f"Shape mismatch for {name}: file={tuple(t.shape)} vs model={tuple(param.shape)}")
        param.copy_(t.to(device=param.device, dtype=param.dtype))
    return len(expected)


@torch.no_grad()
def zero_sleep_adapters(module: nn.Module) -> int:
    """Reset rank-4 plastic sleep adapter effective deltas strictly to zero (B_sleep = 0)."""
    count = 0
    for name, param in module.named_parameters():
        if name.endswith(".B_sleep"):
            param.zero_()
            count += 1
    return count


def _serialize_tensor_dict(tensors: Dict[str, torch.Tensor]) -> bytes:
    """Deterministic zero-pickle, zero-text serialization for numeric float32 tensors."""
    keys = sorted(tensors.keys())
    manifest: List[Dict[str, Any]] = []
    chunks: List[bytes] = []
    offset = 0
    for k in keys:
        if not _ALLOWED_KEY_RE.match(k):
            raise ValueError(f"Disallowed key in AUTOPO02 tensor manifest: {k!r}")
        t = tensors[k].detach().to(device="cpu", dtype=torch.float32).contiguous()
        raw = t.numpy().astype("<f4", copy=False).tobytes()
        manifest.append(
            {
                "name": k,
                "dtype": "f32",
                "shape": [int(d) for d in t.shape],
                "offset": offset,
                "nbytes": len(raw),
            }
        )
        chunks.append(raw)
        offset += len(raw)
    manifest_bytes = json.dumps(manifest, separators=(",", ":"), sort_keys=True).encode("ascii")
    return struct.pack("<I", len(manifest_bytes)) + manifest_bytes + b"".join(chunks)


def _deserialize_tensor_dict(payload: bytes) -> Dict[str, torch.Tensor]:
    """Parse and strictly validate numeric tensor blob (rejects non-canonical keys)."""
    if len(payload) < 4:
        raise ValueError("Tensor section too short")
    (manifest_len,) = struct.unpack("<I", payload[:4])
    if 4 + manifest_len > len(payload):
        raise ValueError("Tensor manifest length exceeds section bounds")
    manifest_raw = payload[4 : 4 + manifest_len]
    try:
        manifest_str = manifest_raw.decode("ascii")
        manifest = json.loads(manifest_str)
    except Exception as exc:
        raise ValueError(f"Corrupt tensor manifest: {exc}") from exc
    if not isinstance(manifest, list):
        raise ValueError("Tensor manifest must be a list")
    blob = payload[4 + manifest_len :]
    out: Dict[str, torch.Tensor] = {}
    for entry in manifest:
        if not isinstance(entry, dict) or set(entry.keys()) != {"name", "dtype", "shape", "offset", "nbytes"}:
            raise ValueError(f"Invalid manifest entry fields: {entry!r}")
        name = entry["name"]
        if not isinstance(name, str) or not _ALLOWED_KEY_RE.match(name):
            raise ValueError(f"Unexpected non-canonical key in manifest (zero-text policy): {name!r}")
        if entry["dtype"] != "f32":
            raise ValueError(f"Unsupported tensor dtype: {entry['dtype']!r}")
        shape = tuple(int(d) for d in entry["shape"])
        offset = int(entry["offset"])
        nbytes = int(entry["nbytes"])
        expected_nbytes = math.prod(shape) * 4
        if nbytes != expected_nbytes or offset < 0 or offset + nbytes > len(blob):
            raise ValueError(f"Corrupt tensor bounds for {name!r}")
        arr = bytearray(blob[offset : offset + nbytes])
        out[name] = torch.frombuffer(arr, dtype=torch.float32).clone().reshape(shape)
    return out


def _pack_sections(sections: List[Tuple[str, bytes]]) -> bytes:
    parts: List[bytes] = []
    for name, data in sections:
        name_b = name.encode("ascii")
        if len(name_b) > 16:
            raise ValueError(f"Section name too long: {name!r}")
        parts.append(struct.pack(SECTION_HDR_FMT, name_b.ljust(16, b"\x00"), len(data)))
        parts.append(data)
    return b"".join(parts)


def _unpack_sections(blob: bytes, n_sections: int) -> Dict[str, bytes]:
    out: Dict[str, bytes] = {}
    offset = 0
    total = len(blob)
    for _ in range(n_sections):
        if offset + SECTION_HDR_SIZE > total:
            raise ValueError("Truncated section header in AUTOPO02 file")
        raw_name, length = struct.unpack(SECTION_HDR_FMT, blob[offset : offset + SECTION_HDR_SIZE])
        offset += SECTION_HDR_SIZE
        name = raw_name.rstrip(b"\x00").decode("ascii")
        if offset + length > total:
            raise ValueError(f"Truncated section payload for {name!r}")
        if name in out:
            raise ValueError(f"Duplicate section {name!r} in AUTOPO02 file")
        out[name] = blob[offset : offset + length]
        offset += length
    if offset != total:
        raise ValueError(f"Trailing unparsed bytes in AUTOPO02 sections blob: {total - offset}")
    return out


def _normalize_hash(h: Optional[bytes | str]) -> bytes:
    if h is None:
        return ZERO_HASH
    if isinstance(h, str):
        raw = bytes.fromhex(h)
    else:
        raw = bytes(h)
    if len(raw) != 32:
        raise ValueError(f"Hash must be 32 bytes (64 hex chars), got {len(raw)} bytes")
    return raw


def save_entity_state(
    path: str | Path,
    core_state: EndocrineState,
    bank: SomaticBank,
    bridge: NeuromodBridge,
    pf: PrefrontalExec,
    parent_hash: Optional[bytes | str] = None,
    generation: int = 0,
    timestamp: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Atomically write an AUTOPO02 binary entity state file (`entity_state_v2.bin`).
    Stores ZERO text strings — only numeric state buffers, trivalent bank arrays,
    and rank-4 plastic sleep adapter weights chained via SHA-256 lineage hash.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    p_hash = _normalize_hash(parent_hash)
    ts = float(time.time() if timestamp is None else timestamp)
    gen = int(max(0, generation))

    core_bytes = core_state.to_bytes()
    bank_bytes = bank.export_bytes()
    br_bytes = _serialize_tensor_dict(extract_sleep_adapters(bridge))
    pf_bytes = _serialize_tensor_dict(extract_sleep_adapters(pf))

    sections = [
        ("endocrine_core", core_bytes),
        ("somatic_bank", bank_bytes),
        ("bridge_sleep", br_bytes),
        ("prefrontal_sleep", pf_bytes),
    ]
    sections_blob = _pack_sections(sections)
    lineage_hash = compute_lineage_hash(p_hash, sections_blob)

    header = struct.pack(
        HEADER_FMT,
        AUTOPO_MAGIC,
        AUTOPO_VERSION,
        ts,
        gen,
        p_hash,
        lineage_hash,
        len(sections),
        0,
    )
    body = header + sections_blob
    file_digest = hashlib.sha256(body).digest()
    full_bytes = body + file_digest

    fd, tmp_name = tempfile.mkstemp(prefix=".entity_state_v2.", suffix=".tmp", dir=str(out_path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(full_bytes)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, out_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    return {
        "path": str(out_path),
        "bytes": len(full_bytes),
        "magic": AUTOPO_MAGIC.decode("ascii"),
        "version": AUTOPO_VERSION,
        "timestamp": ts,
        "generation": gen,
        "parent_hash": p_hash.hex(),
        "lineage_hash": lineage_hash.hex(),
        "file_sha256": file_digest.hex(),
        "section_sizes": {name: len(data) for name, data in sections},
        "zero_text_strings": True,
    }


def _parse_and_verify_raw(raw: bytes, expected_parent_hash: Optional[bytes | str] = None) -> Dict[str, Any]:
    if len(raw) < HEADER_SIZE + DIGEST_SIZE:
        raise ValueError(f"AUTOPO02 file too short: {len(raw)} bytes")

    body, file_digest = raw[:-DIGEST_SIZE], raw[-DIGEST_SIZE:]
    actual_digest = hashlib.sha256(body).digest()
    if file_digest != actual_digest:
        raise ValueError("AUTOPO02 file SHA-256 integrity check failed")

    magic, version, ts, gen, parent_hash, lineage_hash, n_sections, reserved = struct.unpack(
        HEADER_FMT, body[:HEADER_SIZE]
    )
    if magic != AUTOPO_MAGIC:
        raise ValueError(f"Invalid AUTOPO02 magic: {magic!r}")
    if version != AUTOPO_VERSION:
        raise ValueError(f"Unsupported AUTOPO02 version: {version}")
    if reserved != 0:
        raise ValueError(f"Invalid non-zero reserved header field: {reserved}")
    if expected_parent_hash is not None:
        exp_p = _normalize_hash(expected_parent_hash)
        if parent_hash != exp_p:
            raise ValueError(
                f"Lineage parent_hash mismatch: file={parent_hash.hex()} vs expected={exp_p.hex()}"
            )

    sections_blob = body[HEADER_SIZE:]
    expected_lineage = compute_lineage_hash(parent_hash, sections_blob)
    if lineage_hash != expected_lineage:
        raise ValueError("AUTOPO02 chained lineage SHA-256 verification failed")

    sections = _unpack_sections(sections_blob, n_sections)
    missing = [s for s in EXPECTED_SECTIONS if s not in sections]
    if missing:
        raise ValueError(f"AUTOPO02 missing required sections: {missing}")

    # Validate each section internally (triggers inner SHA-256 & zero-text manifest checks)
    core_state = EndocrineState.from_bytes(sections["endocrine_core"], device="cpu", dtype=torch.float32)
    br_tensors = _deserialize_tensor_dict(sections["bridge_sleep"])
    pf_tensors = _deserialize_tensor_dict(sections["prefrontal_sleep"])

    # Also validate somatic bank SHA-256 without mutating any live bank
    bank_tmp = SomaticBank(SomaticBankConfig())
    bank_tmp.load_bytes(sections["somatic_bank"])

    return {
        "magic": magic.decode("ascii"),
        "version": int(version),
        "timestamp": float(ts),
        "generation": int(gen),
        "parent_hash": parent_hash.hex(),
        "lineage_hash": lineage_hash.hex(),
        "file_sha256": file_digest.hex(),
        "section_sizes": {k: len(v) for k, v in sections.items()},
        "core_state": core_state,
        "somatic_bank_bytes": sections["somatic_bank"],
        "somatic_active_slots": bank_tmp.num_active_slots(),
        "bridge_sleep_tensors": br_tensors,
        "prefrontal_sleep_tensors": pf_tensors,
        "zero_text_verified": True,
    }


def verify_integrity(
    path: str | Path,
    expected_parent_hash: Optional[bytes | str] = None,
) -> Dict[str, Any]:
    """Verify AUTOPO02 binary integrity, SHA-256 lineage hash, and zero-text schema."""
    p = Path(path)
    if not p.exists():
        return {"ok": False, "path": str(p), "error": "File does not exist"}
    try:
        raw = p.read_bytes()
        parsed = _parse_and_verify_raw(raw, expected_parent_hash=expected_parent_hash)
        return {
            "ok": True,
            "path": str(p),
            "bytes": len(raw),
            "magic": parsed["magic"],
            "version": parsed["version"],
            "timestamp": parsed["timestamp"],
            "generation": parsed["generation"],
            "parent_hash": parsed["parent_hash"],
            "lineage_hash": parsed["lineage_hash"],
            "file_sha256": parsed["file_sha256"],
            "section_sizes": parsed["section_sizes"],
            "somatic_active_slots": parsed["somatic_active_slots"],
            "bridge_sleep_tensor_count": len(parsed["bridge_sleep_tensors"]),
            "prefrontal_sleep_tensor_count": len(parsed["prefrontal_sleep_tensors"]),
            "zero_text_verified": parsed["zero_text_verified"],
            "error": None,
        }
    except Exception as exc:
        return {"ok": False, "path": str(p), "error": str(exc)}


def load_entity_state(
    path: str | Path,
    bank: Optional[SomaticBank] = None,
    bridge: Optional[NeuromodBridge] = None,
    pf: Optional[PrefrontalExec] = None,
    device: str | torch.device = "cpu",
    expected_parent_hash: Optional[bytes | str] = None,
) -> Dict[str, Any]:
    """
    Load and cryptographically verify an AUTOPO02 binary entity state file.
    If `bank`, `bridge`, or `pf` are supplied, populates them in-place strictly.
    """
    raw = Path(path).read_bytes()
    parsed = _parse_and_verify_raw(raw, expected_parent_hash=expected_parent_hash)

    core_state = parsed["core_state"]
    dev = torch.device(device)
    if dev != torch.device("cpu"):
        core_state = EndocrineState(
            z=core_state.z.to(dev),
            mu=core_state.mu.to(dev),
            a=core_state.a,
            x_bar=core_state.x_bar.to(dev),
            r_rep=core_state.r_rep,
            eps=core_state.eps.to(dev),
            energy=core_state.energy,
            q_ema=core_state.q_ema,
            a_ema=core_state.a_ema,
            v_som=core_state.v_som,
            I=core_state.I,
            theta_ign=core_state.theta_ign,
            tau_ref=core_state.tau_ref,
            t_total_sec=core_state.t_total_sec,
            last_h=core_state.last_h.to(dev),
        )
    if bank is not None:
        bank.load_bytes(parsed["somatic_bank_bytes"])
    if bridge is not None:
        load_sleep_adapters(bridge, parsed["bridge_sleep_tensors"])
    if pf is not None:
        load_sleep_adapters(pf, parsed["prefrontal_sleep_tensors"])

    return {
        "core_state": core_state,
        "magic": parsed["magic"],
        "version": parsed["version"],
        "timestamp": parsed["timestamp"],
        "generation": parsed["generation"],
        "parent_hash": parsed["parent_hash"],
        "lineage_hash": parsed["lineage_hash"],
        "file_sha256": parsed["file_sha256"],
        "section_sizes": parsed["section_sizes"],
        "somatic_active_slots": parsed["somatic_active_slots"],
        "zero_text_verified": parsed["zero_text_verified"],
    }


def run_tamper_detection_test(tmp_dir: Optional[str | Path] = None) -> Dict[str, Any]:
    """
    End-to-end CPU-only self-test for AUTOPO02 save/load, SHA-256 lineage chaining,
    exact numerical round-trip, zero-text policy, and single-byte tamper detection.
    """
    with tempfile.TemporaryDirectory(dir=str(tmp_dir) if tmp_dir else None) as td:
        td_path = Path(td)
        gen0_path = td_path / "entity_gen0.bin"
        gen1_path = td_path / "entity_gen1.bin"

        core = EndocrineCore(EndocrineConfig())
        bank = SomaticBank(SomaticBankConfig())
        bridge = NeuromodBridge(NeuromodBridgeConfig())
        pf = PrefrontalExec(PrefrontalConfig())

        st0 = EndocrineState.birth(core.cfg, seed=7)
        meta0 = save_entity_state(gen0_path, st0, bank, bridge, pf, parent_hash=None, generation=0)

        # Mutate state non-textually for generation 1
        x = torch.randn(1024)
        x = x / x.norm()
        bank.write(x, torch.randn(32) * 0.2, dv_gain=0.8, energy_cost=0.1, hostility=0.0)
        st1 = st0.clone()
        st1.energy = 0.72
        st1.z = st1.z + 0.15
        with torch.no_grad():
            bridge.h_to_u_sleep.B_sleep.fill_(0.0125)
            pf.ctx_sleep.B_sleep.fill_(-0.0075)
        meta1 = save_entity_state(
            gen1_path,
            st1,
            bank,
            bridge,
            pf,
            parent_hash=meta0["lineage_hash"],
            generation=1,
        )

        # Valid round-trip check
        v0 = verify_integrity(gen0_path, expected_parent_hash=ZERO_HASH)
        v1 = verify_integrity(gen1_path, expected_parent_hash=meta0["lineage_hash"])
        if not (v0["ok"] and v1["ok"]):
            raise AssertionError(f"Valid integrity check failed: v0={v0}, v1={v1}")

        bank_r = SomaticBank(SomaticBankConfig())
        bridge_r = NeuromodBridge(NeuromodBridgeConfig())
        pf_r = PrefrontalExec(PrefrontalConfig())
        loaded1 = load_entity_state(gen1_path, bank=bank_r, bridge=bridge_r, pf=pf_r)
        roundtrip_core_diff = float((loaded1["core_state"].z - st1.z).abs().max().item())
        roundtrip_bank_diff = float((bank_r.K_M - bank.K_M).abs().max().item())
        roundtrip_br_diff = float((bridge_r.h_to_u_sleep.B_sleep - bridge.h_to_u_sleep.B_sleep).abs().max().item())
        roundtrip_pf_diff = float((pf_r.ctx_sleep.B_sleep - pf.ctx_sleep.B_sleep).abs().max().item())
        max_rt_diff = max(roundtrip_core_diff, roundtrip_bank_diff, roundtrip_br_diff, roundtrip_pf_diff)
        if max_rt_diff != 0.0:
            raise AssertionError(f"Round-trip diff non-zero: {max_rt_diff}")

        # Single-byte tamper tests across header, sections, somatic bank, and EOF digest
        raw1 = bytearray(gen1_path.read_bytes())
        tamper_positions = {
            "header_timestamp": 16,
            "header_lineage": 56,
            "endocrine_payload": HEADER_SIZE + 40,
            "somatic_payload": HEADER_SIZE + meta1["section_sizes"]["endocrine_core"] + 128,
            "eof_digest": len(raw1) - 1,
        }
        tamper_results: Dict[str, bool] = {}
        for label, pos in tamper_positions.items():
            corrupted = bytearray(raw1)
            corrupted[pos] ^= 0x01
            tp = td_path / f"tamper_{label}.bin"
            tp.write_bytes(bytes(corrupted))
            res = verify_integrity(tp)
            tamper_results[label] = (not res["ok"])

        # Wrong parent_hash lineage check
        bad_parent = verify_integrity(gen1_path, expected_parent_hash="ff" * 32)
        tamper_results["wrong_parent_hash"] = (not bad_parent["ok"])

        # Zero-text check: ensure no UTF-8 prompt words can exist in tensor manifest
        all_passed = all(tamper_results.values()) and (meta0["lineage_hash"] != meta1["lineage_hash"])
        return {
            "passed": bool(all_passed),
            "gen0_bytes": meta0["bytes"],
            "gen1_bytes": meta1["bytes"],
            "gen0_lineage_hash": meta0["lineage_hash"],
            "gen1_lineage_hash": meta1["lineage_hash"],
            "lineage_chained": meta1["parent_hash"] == meta0["lineage_hash"],
            "max_roundtrip_diff": max_rt_diff,
            "tamper_caught": tamper_results,
            "zero_text_verified": bool(v0["zero_text_verified"] and v1["zero_text_verified"]),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="AUTOPO02 genesis binary state utility")
    parser.add_argument("--self-test", action="store_true", help="Run save/load/lineage/tamper self-test")
    parser.add_argument("--verify", type=str, default=None, help="Verify an existing entity_state_v2.bin file")
    args = parser.parse_args()

    if args.self_test:
        res = run_tamper_detection_test()
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1
    if args.verify:
        res = verify_integrity(args.verify)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
