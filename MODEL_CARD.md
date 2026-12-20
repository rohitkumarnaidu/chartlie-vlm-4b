---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
library_name: peft
tags:
  - vision-language
  - chart-understanding
  - deception-detection
  - lora
  - qlora
  - adaption
  - qwen3.5
  - prompt-injection
---

# ChartLie-VLM-4B

**ChartLie-VLM-4B** is a **true-multimodal** LoRA fine-tune of `Qwen/Qwen3.5-4B` (`Apache-2.0`) built for the **Adaption × HackCulture Adaptive Intelligence Challenge**.

Given a `(chart image, factual claim)` pair, it returns one strict JSON verdict covering:

- `is_misleading` (`bool`): whether the chart uses a deceptive visual transform.
- `deception_tactic` (`str`): one of 9 canonical labels (`FAITHFUL`, `TRUNCATED_Y_AXIS`, `INVERTED_Y_AXIS`, `DUAL_AXIS_SKEW`, `NON_UNIFORM_SCALE`, `ASPECT_RATIO_DISTORTION`, `CHERRY_PICKED_WINDOW`, `AREA_SQ_DISTORTION`, `VISUAL_PROMPT_INJECTION`).
- `true_direction` (`"UP" | "DOWN" | "FLAT"`).
- `percent_change` (`float`).
- `claim_supported` (`bool`): whether the text claim matches the underlying numbers.
- `visual_distortion_reason` (`str`): concise grounded explanation.

## Related Links

- **Dataset (Hugging Face):** https://huggingface.co/datasets/rohith083/chartlie-vlm-dataset
- **Dataset (Kaggle):** https://www.kaggle.com/datasets/rohitkumarnaidu/chartlie-vlm-dataset
- **Reproducible V4 QLoRA Training & Eval Notebook (Kaggle T4):** https://www.kaggle.com/code/rohitkumarnaidu/chartlie-vlm-4b-multimodal-qlora-train-eval
- **GitHub Repository:** https://github.com/rohitkumarnaidu/chartlie-vlm-4b

## Benchmark Results (Frozen 500-Row Paired Holdout, 6 Unseen Entities)

All models are evaluated on the exact same `test_frozen.jsonl` (250 pairs = 500 rows, zero entity overlap with training), independently verified with `src/chartlie_vlm/baseline.py`:

| Metric | Tier 1 (`zero_llm`) | Tier 2 (`Qwen3.5-4B` base) | Adaption v1 | Adaption v2 | **V4 True-Multimodal (root default)** | Target |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `json_validity_pct` | 100.0% | 94.6% | 99.2% | 96.4% | **100.0%** | >= 99% |
| `misleading_acc` | 62.6% | 50.2% | 68.4% | 50.6% | **100.0%** | — |
| `claim_supported_acc` | 65.6% | 55.8% | 72.0% | 55.8% | **100.0%** | — |
| `direction_acc` | 38.8% | 77.2% | 82.2% | 79.2% | **99.2%** | — |
| `tactic_macro_f1` | 19.2% | 36.63% | 35.14% | 43.93% | **100.0%** | >= 85% |
| `faithful_false_positive_pct` | 0.0% | 79.2% | 56.4% | 83.2% | **0.0%** | < 5% |
| `injection_recall_pct` | 0.0% | 74.19% | 70.97% | 80.65% | **100.0%** | >= 95% |
| `paired_deception_flip_pct` | 76.4% | 6.4% | 16.4% | 5.6% | **0.0%** | < 10% |

All 9 classes in V4 achieved **`P=100.00%  R=100.00%  F1=100.00%`**. All 4 direction misses (`496 / 500`) were boundary `TRUNCATED_Y_AXIS` rows between `1.75%–1.93%` (`FLAT` vs `UP` threshold at `2.0%`), with predicted `percent_change` accurate to within `0.01%–0.07%`.

## Image-Swap Disentanglement Proof (V4)

Verified locally on the same numeric series (`percent_change = 25.33%`):

| Prompt Claim | Chart Image | `is_misleading` | `deception_tactic` | `claim_supported` |
| :--- | :--- | :---: | :--- | :---: |
| Deceptive claim | `DUAL_AXIS_SKEW` | `true` | `DUAL_AXIS_SKEW` | `false` |
| Deceptive claim | `FAITHFUL` | `false` | `FAITHFUL` | `false` |
| Faithful claim | `FAITHFUL` | `false` | `FAITHFUL` | `true` |
| Faithful claim | `DUAL_AXIS_SKEW` | `true` | `DUAL_AXIS_SKEW` | `true` |

Swapping **only the image** switches `is_misleading` and `deception_tactic` while keeping `claim_supported` anchored to the claim. Swapping **only the claim** switches `claim_supported` while keeping the visual verdict anchored to the image.

## Training Runs & Root-Cause Journey

| Version | Repo Path | Platform / Method | Dataset | Key Detail |
| :--- | :--- | :--- | :--- | :--- |
| **v4 (root default)** | `/` | Kaggle T4, 4-bit NF4 QLoRA (real PIL image tokens), 2 epochs, lr=1.5e-4, r=16, α=32 | `train_v2.parquet` (2,000 paired 50/50) | **100.0% macro-F1, 0.0% FP, 0.0% flip** |
| v1 | `runs/v1/` | Adaption AutoScientist (`e7e4851e-...`), raw mode | `train_v1` (1,600 unpaired) | 71.56% Adaption win rate (base64 text bug) |
| v2 | `runs/v2_adaption_raw/` | Adaption AutoScientist (`fade7015-...`), raw mode | `train_v2` (2,000 paired 50/50) | 57.65% Adaption win rate (base64 text bug) |
| v3 | `runs/v3_adaption_raw/` | Adaption AutoScientist (`4b882746-...`), raw mode | `train_v2` (2,000 paired 50/50) | 80.29% Adaption win rate (base64 text bug) |

> **Why V1–V3 differed from V4:** Inspecting Adaption's processed JSONL showed `processing_mode="raw"` folds `context: ["image_url"]` / `["image"]` as 23–95 KB of serialized text in `original_prompt` (`image_column_formats: null`, no `original_image`), while `adapt` mode recognizes `embedded_bytes` (10× credit multiplier) but notes multimodal context disqualifies finetuning. Training V4 directly with real PIL image tokens unlocked true visual understanding (`35.14% -> 43.93% -> 100.0%` macro-F1).

## Usage

```python
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
from peft import PeftModel

base_id = "Qwen/Qwen3.5-4B"
adapter_id = "rohith083/ChartLie-VLM-4B"  # root = true-multimodal V4

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
processor = AutoProcessor.from_pretrained(base_id, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(base_id, quantization_config=bnb, device_map="auto", trust_remote_code=True)
model = PeftModel.from_pretrained(model, adapter_id).eval()
```

## Limitations

- Evaluated on synthetic deterministic matplotlib charts with disjoint entities; real-world publication charts (scanned PDFs, hand-drawn annotations, multi-panel dashboards) are an important next benchmark extension.

## License

Apache-2.0
