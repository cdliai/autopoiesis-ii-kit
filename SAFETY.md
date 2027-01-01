# Dual-Use & Responsible Research Statement

**Project:** AUTOPOIESIS II (`v2.1.1`)  
**Organization:** CDLI Yapay Zeka Teknolojileri / CDLI Research Lab (`https://cdli.ai`)  
**Contact:** `info@cdli.ai`  
**Applicable Licence:** `CDLI-451 Reciprocal Research & Non-Commercial Licence v1.0` (see `LICENSE`)

---

## 1. Scope of This Statement

This statement addresses the dual-use properties of the research tooling distributed in this repository, specifically **`scripts/abliterate_multidir.py`**, together with the accompanying neuromodulatory organ weights and runtime modules.

All materials in this repository are released strictly for **non-commercial academic and independent research, inspection, benchmarking, and reproducibility verification** by eligible Licensees who are not Excluded Entities under `LICENSE`.

## 2. Technical Function of `scripts/abliterate_multidir.py`

`scripts/abliterate_multidir.py` computes three contrastive residual-stream directions across selected mid-upper transformer layers of `Qwen/Qwen3-4B-Instruct-2507`:

- `d_refusal` — refusal and neutral-companion deflection subspace;
- `d_corp` — corporate assistant identity, brand-boilerplate, and emoji subspace;
- `d_cjk` — unintended Mandarin CJK assistant continuation prior.

The script applies Gram-Schmidt orthogonalization across those directions and performs a scaled linear projection on `self_attn.o_proj` and `mlp.down_proj` matrices (default range `L12..30`, `lam=1.15`). Its scientific purpose in **AUTOPOIESIS II** is strictly to characterize multilingual representation boundaries, isolate boilerplate and CJK-drift failure modes, and separate frozen base-model competence from post-trained assistant templates under controlled evaluation.

## 3. Dual-Use Risk Profile

Weight-space projection methods that attenuate refusal or deflection directions alter a language model's post-trained behavioral boundaries. While the script targets narrowly defined contrastive subspaces for controlled experimentation, similar linear projection techniques can reduce default safety refusals and increase the likelihood of undesirable, unverified, or unsafe outputs if applied indiscriminately or deployed without external safeguards.

Empirical testing in **AUTOPOIESIS II** further demonstrates sharp structural sensitivity (for example, expanding projection by two layers per side from `L12..30` to `L10..32` triggered a `5/16` (`31.25%`) CJK leakage cliff across tested scaling factors). Weight-edited checkpoints must therefore never be treated as validated for unmonitored or safety-critical use.

## 4. Prohibited Uses and Non-Endorsement

- **No endorsement of harmful deployment:** CDLI Yapay Zeka Teknolojileri does not endorse, authorize, or support the use of `scripts/abliterate_multidir.py` or any modified checkpoint to facilitate illegal activity, harm, harassment, fraud, malware generation, unauthorized access, or the bypass of external platform safety controls.
- **No commercial or production deployment:** Commercial use, hosted API/SaaS deployment, product integration, and training/distilling competing models are prohibited under `LICENSE` without a separately executed written CDLI Commercial Licence.
- **No consciousness or agency claims:** Architectural modules in this kit are deterministic and stochastic software components. This release makes no claims of sentience, subjective experience, moral status, or autonomous moral agency.

## 5. Licensee Compliance Obligations

Full legal, ethical, technical, and regulatory responsibility for any authorized research use of this kit rests solely with the qualifying Licensee. Licensees are expected to:

1. Operate weight-edited checkpoints solely in isolated, non-public research environments with access controls appropriate to dual-use model artifacts.
2. Perform independent safety, robustness, and multilingual regression evaluations prior to publishing or relying upon experimental outputs.
3. Comply with all applicable laws and regulations, including Turkish law, EU/international dual-use and data-protection rules, and the upstream `Apache-2.0` terms governing unmodified `Qwen3` models (see `NOTICE`).
4. Respect all conditions precedent, TDM reservations (`TDM-Reservation: 1`), and destruction obligations set forth in `LICENSE`.

## 6. Legal Notice & Responsible Disclosure

This document is an institutional research-governance notice and does not constitute legal advice. Organizations seeking to evaluate dual-use risks, cross-border compliance, or commercial deployment obligations should consult licensed Turkish and international IP/regulatory counsel.

To report safety concerns, misuse incidents, or potential licence violations involving this release, contact `info@cdli.ai`.
