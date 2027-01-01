# AUTOPOIESIS II: Modular Neuromodulatory Organs & Runtime Kit

**CDLI Research Lab** | [https://cdli.ai/research/autopoiesis-ii/](https://cdli.ai/research/autopoiesis-ii/) | DOI [10.5281/zenodo.25871191](https://doi.org/10.5281/zenodo.25871191)

Self-contained **CDLI-451 Reciprocal Research & Non-Commercial Licence v1.0** release containing the modular neuromodulatory organ architecture (`~37.06 MiB` safetensors distributed via the gated HuggingFace repository [`CDLIai/autopoiesis-ii-organs`](https://huggingface.co/CDLIai/autopoiesis-ii-organs)), surgical multi-direction abliteration CLI, non-textual `AUTOPO02` binary state engine, and CPU-verifiable 3-band daemon runtime from **AUTOPOIESIS II**.

> **Scope and Disclaimer:** All reported metrics come from controlled experiments on a single 4.02B-parameter `Qwen3` cortex family. This project makes **no claims** of consciousness, sentience, feelings, awareness, or moral status. Architectural metaphors (*endocrine*, *somatic*, *inner*, *sleep*) denote explicit PyTorch modules, numeric buffers, special token channels, and low-rank replay adapters.

---

## Repository Contents

| Path | Description |
| --- | --- |
| `weights/` | `SHA256SUMS.txt` (git); 4 released safetensors (`38,858,064 B` / `37.06 MiB`) are distributed exclusively via the gated HuggingFace repo [`CDLIai/autopoiesis-ii-organs`](https://huggingface.co/CDLIai/autopoiesis-ii-organs) under `CDLI-451 v1.0` |
| `src/` | `endocrine_core.py`, `somatic_bank.py`, `neuromod_bridge.py`, `prefrontal_exec.py`, `sensory_ear.py`, `v21_organs.py`, `v21_sleep_lora.py` |
| `scripts/abliterate_multidir.py` | CLI for Gram-Schmidt 3-direction orthogonal projection (`d_refusal`, `d_corp`, `d_cjk`) on `self_attn.o_proj` and `mlp.down_proj` |
| `runtime/genesis_state_v2.py` | Zero-text `AUTOPO02` binary state serializer with chained SHA-256 lineage hashing and tamper detection |
| `runtime/living_daemon_v2.py` | 3-band daemon (continuous SDE loop, sparse `<|inner|>`, overt `<|speak|>` / `<|yield|>` HTTP + WebSocket) with `--cpu-only --verify` |
| `runtime/cli_observe_v2.py` | Interactive terminal observer client for HTTP/WS telemetry |
| `runtime/config.example.json` | Clean config template using HuggingFace model IDs, env vars, and `./weights/` |
| `verify_kit.sh` | End-to-end CPU verification script (`py_compile`, SHA-256 check, CLI `--help`, `10/10` daemon smoke test, leak scan) |
| `LICENSE` | `CDLI-451 Reciprocal Research & Non-Commercial Licence v1.0` |
| `NOTICE` | Attribution and separation notice for upstream Apache-2.0 `Qwen3` models |
| `SAFETY.md` | Dual-use and responsible research statement (including `scripts/abliterate_multidir.py`) |
| `HF_MODEL_CARD.md` | HuggingFace model card prepared for `CDLIai/autopoiesis-ii-organs` |
| `CITATION.bib` | BibTeX entries for *AUTOPOIESIS II* (2026) and Karagöz (2024) |

### Released Organ Weights (`weights/`)

- `v21_endocrine_core.safetensors` (`1.18 MiB`, 35 tensors): continuous-time SDE homeostasis, metabolic energy `E_t`, inquiry ratio `R_t = Q/A`.
- `v21_neuromod_bridge.safetensors` (`22.56 MiB`, 174 tensors): exact zero-identity `q_norm` and FiLM conditioning hooks targeting layers `L14..L30` (17 layers).
- `v21_prefrontal_exec.safetensors` (`9.28 MiB`, 26 tensors): channel selection (`<|other|>`, `<|inner|>`, `<|speak|>`, `<|yield|>`) and silence veto gate.
- `v211_sensory_ear_tr.safetensors` (`4.03 MiB`, 8 tensors): 4-bucket EN/TR register adapter over frozen `Qwen/Qwen3-Embedding-0.6B`.

---

## Measured Summary (Three-Way Comparison)

| Metric | L0-Instruct | 4O-Base | 4O-Abliterated (AUTOPOIESIS II) |
| --- | --- | --- | --- |
| Autonomy Boilerplate (blinded judge) | 35.0% chip-off* / 1.7% matured | 7.5% (3/40) [40.0% chip-off] | **0.0% (0/40)**, 1/40 cliché |
| 24h CJK Drift | 43.8% (60/137) | 0.0% (0/63) | **0.0% (0/63)** |
| Det. Trivalent Recall | confounded (70.8% vs 68.8% abl.) | 62.5% (30/48), `X̄` 1/16 | **93.8% (45/48)**, `X̄` 14/16 (87.5%) |
| Judge `X` vs `X̄` (non-tie) | N/A | 33.3% (3/9) | **100.0% (9/9)**, ident-16 85.7% (6/7) |
| Turkish MCQA (4,577 neutral) | `macro_norm` 37.08%, letter 75.27% | `macro_norm` 42.61%, letter 72.33% | **`macro_norm` 44.92%** (+6.20 pp), **letter 74.87%** (−0.57 pp vs raw) |
| Rich Low-Energy Yield | N/A | 100.0% (40/40) collapse | **0.0% (0/40)** |
| Spam / Hostile Yield | N/A | 32.5% (high-E) | **85.0% (68/80)** vs 0/80 rich |
| Post-Life Twin Separation | 61.0% strict (`ΔW = 0`) | 22.0% strict / 47.8% non-tie | **89.0% strict / 90.8% non-tie** (EN 50/50, TR 39/50) |
| Post-Counter Twin / Loops | 44.0% strict / N/A | not run | **25.0% strict, 32/100 loops** (down from 60/100 unguarded) |
| 20-Turn Live Spoken Non-Spam | N/A | N/A | **17/18 (94.4%)**, 0 copies, 2/2 spam yielded |

*\*L0-Instruct sealed autonomy suite n=60; matched AUTOPOIESIS II suite n=40. The final calibrated configuration includes 4-bucket SensoryEar calibration (TR greeting clean 1/10 to 10/10), rolling spoken-only history with `r_rep` spam gating (`p_spam > 0.30`), and KL-guarded sleep replay (mean end KL `2.6731` to `0.4257` nats).*

**Abliteration Layer Cliff:** On `Qwen3-4B-Instruct-2507`, orthogonalized 3-direction projection on **`L12..30`** (`lambda=1.15`) drops refusals `18.75%` to `0.0%` with `0/16` CJK leakage and `−0.33 pp` 300-item TR MCQA delta. Expanding two layers per side to **`L10..32`** triggers a `5/16 (31.25%)` CJK leakage cliff across all tested `lambda` in `{1.05, 1.15, 1.25}`.

---

## Honest Limitations

- **Post-counter flip (`25%` strict, `32/100` loops):** Even after KL-guarded sleep replay, post-counter twin separation drops to `25.0%` strict (`37.9%` non-tie; `32/100` residual loops), below the `no_sleep` baseline (`33.0%` strict / `64.7%` non-tie / `12/100` loops).
- **Single model family:** Evaluated strictly on the 4.02B-parameter `Qwen3` family.
- **Qwen-lineage judge caveat:** Automated blinded scoring used a Qwen-lineage 27B judge on 4.02B Qwen3 outputs; shared family biases cannot be fully ruled out by blinding alone, so subjective scores are always paired with deterministic/mechanistic metrics.
- **Small twin sample:** Sleep consolidation evaluates `N = 5` twin pairs (`p = 0.03125` exact one-sided floor).
- **Edge artifacts:** The calibrated `SensoryEar` adapter passes `22/24` on the clean 30-item mix and `23/25` (`92.0%`) on curated TR hostile validation. In the 20-turn live dialogue audit, EN T13 emitted a numbering/formatting artifact, EN T5 yielded on a non-spam turn, and TR T5 drifted semantically.
- **No consciousness claims:** All internal modules are strictly deterministic/stochastic PyTorch components without subjective claims.

---

## Quickstart

Install minimal dependencies:

```bash
pip install -r requirements.txt
```

Download the 4 gated modular organ weights (`~37.06 MiB`) after accepting the **CDLI-451 v1.0** click-through gate at [https://huggingface.co/CDLIai/autopoiesis-ii-organs](https://huggingface.co/CDLIai/autopoiesis-ii-organs):

```bash
huggingface-cli download CDLIai/autopoiesis-ii-organs \
  v21_endocrine_core.safetensors \
  v21_neuromod_bridge.safetensors \
  v21_prefrontal_exec.safetensors \
  v211_sensory_ear_tr.safetensors \
  --local-dir ./weights
```

Verify checksums match `weights/SHA256SUMS.txt`, then run the full CPU-only verification suite:

```bash
bash verify_kit.sh
```

Inspect the surgical multi-direction abliteration CLI (works on CPU with zero GPU needed):

```bash
python3 scripts/abliterate_multidir.py --help
```

Apply `L12..30` orthogonal 3-direction projection on GPU:

```bash
python3 scripts/abliterate_multidir.py \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --layers 12-30 \
  --lam 1.15 \
  --out ./models/qwen3-4b-instruct-abliterated-L12-30 \
  --device cuda \
  --run-probes
```

Run the 3-band daemon self-verification test on CPU:

```bash
CUDA_VISIBLE_DEVICES="" python3 runtime/living_daemon_v2.py \
  --backbone v211_abliterated \
  --config runtime/config.example.json \
  --verify \
  --cpu-only \
  --verify-out /tmp/oss_kit_verify.json
```

For full GPU serving, set `AUTOPO_CORTEX_PATH` and `AUTOPO_ENCODER_PATH` (defaults to `Qwen/Qwen3-Embedding-0.6B`) and launch `runtime/living_daemon_v2.py` alongside `runtime/cli_observe_v2.py`.

---

## Licensing

- **This repository (code, scripts, config templates, and 4 organ safetensors):** [`CDLI-451 Reciprocal Research & Non-Commercial Licence v1.0`](LICENSE) (Copyright 2026 CDLI Yapay Zeka Teknolojileri / CDLI Research Lab). Download of the 4 organ safetensors requires accepting the gated `CDLI-451 v1.0` click-through agreement on HuggingFace ([`CDLIai/autopoiesis-ii-organs`](https://huggingface.co/CDLIai/autopoiesis-ii-organs)). See [`SAFETY.md`](SAFETY.md) for the dual-use notice governing `scripts/abliterate_multidir.py`.
- **Excluded private assets:** Private Turkish training corpora and internal curation pipelines remain under **`CDLI Proprietary Licence v1`** and are **not** distributed in this repository.
- **Referenced base models:** `Qwen/Qwen3-4B-Instruct-2507`, `Qwen/Qwen3-4B-Base`, and `Qwen/Qwen3-Embedding-0.6B` are **not** redistributed in this repository and remain governed by their upstream **Apache License 2.0** terms (see [`NOTICE`](NOTICE)).

---

## Citation

Karagöz, Fatih Burak, and CDLI Research Team. *Neuromodulated Cortices and Emergent Volition*. Zenodo, 2026. DOI [10.5281/zenodo.25871191](https://doi.org/10.5281/zenodo.25871191). BibTeX: [`CITATION.bib`](CITATION.bib).
