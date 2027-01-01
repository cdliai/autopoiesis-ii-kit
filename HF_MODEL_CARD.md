---
license: other
license_name: cdli-451-v1
license_link: LICENSE
gated: auto
extra_gated_prompt: "Access to the AUTOPOIESIS II modular organ weights requires acceptance of the CDLI-451 Reciprocal Research & Non-Commercial Licence v1.0 (https://huggingface.co/CDLIai/autopoiesis-ii-organs/blob/main/LICENSE). By requesting access, you confirm that you are NOT an Excluded Entity (including Anthropic, PBC, its affiliates, contractors, or agents, or any commercial AI provider imposing asymmetric restrictions on external foundational pretraining research) and will use these materials solely for non-commercial academic or independent research."
extra_gated_fields:
  Organization or Affiliation: text
  Institutional Email: text
  Country: text
  Intended Non-Commercial Research Use: text
  I confirm I am not an Excluded Entity and accept CDLI-451 v1: checkbox
language:
  - en
  - tr
tags:
  - neuromodulation
  - qwen3
  - film
  - continual-state
  - turkish
  - research
  - autopoiesis
library_name: safetensors
base_model: Qwen/Qwen3-4B-Instruct-2507
---

# AUTOPOIESIS II: Modular Neuromodulatory Organs

**Organization:** CDLI Yapay Zeka Teknolojileri / CDLI Research Lab (`https://cdli.ai/research/autopoiesis-ii/`)  
**Authors:** Fatih Burak Karagöz (corresponding, `research@cdli.ai`), CDLI Research Team  
**Paper:** DOI [10.5281/zenodo.25871191](https://doi.org/10.5281/zenodo.25871191)  
**License:** `CDLI-451 Reciprocal Research & Non-Commercial Licence v1.0` (see [`LICENSE`](LICENSE)) for all CDLI organ weights, architecture code, abliteration CLI, and runtime kit. Upstream `Qwen3` models remain under Apache-2.0 (see [`NOTICE`](NOTICE)). See [`SAFETY.md`](SAFETY.md) for the dual-use statement. Private Turkish training corpora and internal curation pipelines remain under `CDLI Proprietary Licence v1` and are excluded from this release.

> **Research disclaimer:** This repository provides modular state-regulation weights and evaluation/runtime infrastructure studied on a single 4.02B-parameter `Qwen3` model family. It makes **no claim** of consciousness, sentience, feelings, awareness, inner life, or moral status.

## Included Safetensors (~37.06 MiB Total)

| File | Bytes | Tensors | SHA-256 (prefix) | Role |
| --- | ---: | ---: | --- | --- |
| `v21_endocrine_core.safetensors` | 1,239,440 | 35 | `0ab1e60c9b4e...` | Continuous-time SDE homeostasis, metabolic energy `E_t`, inquiry ratio `R_t = Q/A` |
| `v21_neuromod_bridge.safetensors` | 23,655,196 | 174 | `9f3057384b3a...` | Exact zero-identity `q_norm` and FiLM conditioning hooks across layers `L14..L30` |
| `v21_prefrontal_exec.safetensors` | 9,733,480 | 26 | `e6e3213399a7...` | Channel gating (`<|other|>`, `<|inner|>`, `<|speak|>`, `<|yield|>`) and executive silence veto |
| `v211_sensory_ear_tr.safetensors` | 4,229,948 | 8 | `90e0b2e73794...` | 4-bucket EN/TR register adapter over frozen `Qwen/Qwen3-Embedding-0.6B` |

**Total weight footprint:** `38,858,064 bytes` (`37.06 MiB`). Full checksums are in `SHA256SUMS.txt`.

Base transformer weights (`Qwen/Qwen3-4B-Instruct-2507`, `Qwen/Qwen3-4B-Base`, `Qwen/Qwen3-Embedding-0.6B`) are **not** redistributed here and are referenced by HuggingFace ID.

## Summary Evaluation Metrics

- **Boilerplate suppression (n=40):** `0.0%` (`0/40`) blinded judge boilerplate (`1/40` cliché), down from `40.0%` (`16/40`) Instruct chip-off and `7.5%` (`3/40`) `4O-Base`.
- **24-hour CJK drift (n=63):** `0.0%` (`0/63`), vs `43.8%` (`60/137`) in `L0-Instruct`.
- **Zero-text trivalent somatic recall (n=48):** `93.8%` (`45/48`) deterministic exact recall (`X̄`: `14/16 = 87.5%`; `no_somatic` ablation: `16/48 = 33.3%`, McNemar p=3.73×10⁻⁹); blinded judge `X` vs `X̄` non-tie accuracy `100.0%` (`9/9`).
- **Turkish MCQA (4,577 neutral items):** `macro_norm` `44.92%` (`+6.20 pp` vs raw abliterated baseline).
- **Quality-conditioned abstention:** `0.0%` (`0/40`) rich low-energy collapse; `85.0%` (`68/80`) spam/hostile yield vs `0/80` rich yield.
- **Abliteration sweep (`L12..30`, lambda=1.15):** Refusals `18.75%` to `0.0%`, CJK `0/16`, 300-item TR MCQA `−0.33 pp`. Expanding to `L10..32` causes a `5/16 (31.25%)` CJK leakage cliff across all tested lambda in {1.05, 1.15, 1.25}.
- **Calibrated `SensoryEar`:** Held-out TR greetings (`n=10`): `1/10` to `10/10` (`p_host < 0.20`, max `0.1560`); clean 30-item mix: `13/24` to `22/24` (hostile/spam recall `6/6`); curated TR hostile val: `23/25` (`92.0%`); EN/TR parallel cosine: `0.898`.
- **20-turn live dialogue audit:** `17/18` (`94.4%`) non-spam spoken, `0` verbatim copies, `2/2` spam yielded, `100%` same-language.
- **Twin separation and KL-guarded sleep (N=5 pairs):** Post-life strict `89.0%` (`90.8%` non-tie; EN `50/50`, TR `39/50`); KL-guarded sleep reduced mean end KL `2.6731` to `0.4257` nats and post-counter loops `60` to `32/100`.

## Honest Limitations

- **Post-counter persistence remains unsolved:** Post-counter strict accuracy is **`25.0%`** (`37.9%` non-tie; `32/100` loops: `31` Twin A, `8` Twin B), below the `no_sleep` baseline (`33.0%` strict / `64.7%` non-tie / `12/100` loops).
- **Single model family:** All findings are strictly scoped to the 4.02B-parameter `Qwen3` family.
- **Qwen-lineage judge caveat:** Automated blinded scoring used a 27B Qwen-lineage judge on 4.02B Qwen3 outputs; shared pretraining family biases cannot be excluded by blinding alone. All subjective scores are paired with deterministic/mechanistic checks.
- **Small twin sample:** Sleep consolidation tests `N = 5` twin pairs (`p = 0.03125` exact one-sided floor).
- **Known edge flaws:** The calibrated `SensoryEar` missed 2/24 clean held-out items and 2/25 curated hostile items; in the 20-turn live dialogue audit, EN T13 emitted a numbering/formatting artifact (`1\nthought 2...`), EN T5 yielded on a non-spam turn, and TR T5 showed semantic drift.
- **No consciousness claims:** Terms such as *endocrine*, *somatic*, *inner*, and *sleep* denote purely mathematical modules, numeric state buffers, token channels, and low-rank replay updates.

## Citation

See `CITATION.bib` or cite:
> CDLI Research Team (2026). *AUTOPOIESIS II: Neuromodulated Cortices and Emergent Volition.* CDLI Research Lab. PI / Corresponding: Fatih Burak Karagöz (`research@cdli.ai`). https://cdli.ai/research/autopoiesis-ii/
