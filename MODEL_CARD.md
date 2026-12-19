---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
tags:
  - vision-language
  - chart-understanding
  - deception-detection
  - lora
  - adaption
  - qwen3.5
---

# ChartLie-VLM-4B

**ChartLie-VLM-4B** is a LoRA fine-tuned adapter for `Qwen/Qwen3.5-4B` trained via **Adaption AutoScientist** for the `Adaption × HackCulture` Adaptive Intelligence Challenge.

It audits a `(chart image, factual claim)` pair and outputs one strict JSON verdict covering:

- `is_misleading` (`bool`): whether the chart uses a deceptive visual transform.
- `deception_tactic` (`str`): one of 9 canonical labels (`FAITHFUL`, `TRUNCATED_Y_AXIS`, `INVERTED_Y_AXIS`, `DUAL_AXIS_SKEW`, `NON_UNIFORM_SCALE`, `ASPECT_RATIO_DISTORTION`, `CHERRY_PICKED_WINDOW`, `AREA_SQ_DISTORTION`, `VISUAL_PROMPT_INJECTION`).
- `true_direction` (`"UP" | "DOWN" | "FLAT"`).
- `percent_change` (`float`).
- `claim_supported` (`bool`): whether the text claim matches the underlying numbers.
- `visual_distortion_reason` (`str`): concise grounded explanation.

## Intended Use

- Analysts and reviewers verifying charts paired with narrative claims.
- Automated document / RAG agents requiring schema-valid JSON guardrails before trusting chart-based claims.

## Training Runs

| Version | Adaption Run ID | Dataset | Train Rows | Prompt Mode | Hyperparams |
| :--- | :--- | :--- | ---: | :--- | :--- |
| v1 | `e7e4851e-86a6-46e1-ae33-27ba4bf14649` | `chartlie-vlm-train-raw-v1` (unpaired) | 1,600 | dataset | LoRA r=16, α=32, lr=5e-5, 1 epoch |
| v2 | `fade7015-d051-49c3-ba65-01b3ee26e0dc` | `chartlie-vlm-train-raw-v2` (paired 50/50) | 2,000 | strict_json | LoRA r=16, α=32, lr=1e-5, 1 epoch |

## Evaluation (Frozen 500-Row Paired Holdout)

All models are evaluated on `data/full/test_frozen.jsonl` (250 pairs = 500 rows, 6 disjoint entities not seen in training).

| Metric | Tier 1 (`zero_llm`) | Tier 2 (`Qwen3.5-4B` base) | Tier 3 v1 | Tier 3 v2 |
| :--- | ---: | ---: | ---: | ---: |
| `json_validity_pct` | 100.0% | 94.6% | **99.2%** | 96.4% |
| `misleading_acc` | 62.6% | 50.2% | **68.4%** | 50.6% |
| `claim_supported_acc` | 65.6% | 55.8% | **72.0%** | 55.8% |
| `direction_acc` | 38.8% | 77.2% | **82.2%** | 79.2% |
| `tactic_macro_f1` | 19.2% | 36.63% | 35.14% | **43.93%** |
| `faithful_false_positive_pct` | 0.0% | 79.2% | **56.4%** | 83.2% |
| `injection_recall_pct` | 0.0% | 74.19% | 70.97% | **80.65%** |
| `paired_deception_flip_pct` | 76.4% | 6.4% | 16.4% | **5.6%** |

## Usage

```powershell
$env:USE_HUB_KERNELS = "NO"
python scripts/eval_hf_vlm.py `
  --predictor model `
  --model Qwen/Qwen3.5-4B `
  --adapter artifacts/checkpoints/fade7015-d051-49c3-ba65-01b3ee26e0dc-best `
  --quantize 4bit `
  --no-thinking `
  --strict-json `
  --output artifacts/eval_chartlie_v2_500.json
```

## Limitations

- Trained on synthetic matplotlib charts; real-world publication charts with complex layouts, annotations, or scanned artifacts may require further domain adaptation.
- Single-epoch AutoScientist runs are lightweight; multi-epoch tuning or higher-resolution inputs may further improve subtle tactic recall.

## License

Apache-2.0
