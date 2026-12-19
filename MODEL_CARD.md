---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
library_name: peft
tags:
  - vision-language
  - chart-understanding
  - deception-detection
  - lora
  - adaption
  - qwen3.5
  - prompt-injection
---

# ChartLie-VLM-4B

**ChartLie-VLM-4B** is a LoRA fine-tuned adapter for `Qwen/Qwen3.5-4B` built for the **Adaption × HackCulture Adaptive Intelligence Challenge** (`Apache-2.0`).

It audits a `(chart image, factual claim)` pair and outputs one strict JSON verdict covering:

- `is_misleading` (`bool`): whether the chart uses a deceptive visual transform.
- `deception_tactic` (`str`): one of 9 canonical labels (`FAITHFUL`, `TRUNCATED_Y_AXIS`, `INVERTED_Y_AXIS`, `DUAL_AXIS_SKEW`, `NON_UNIFORM_SCALE`, `ASPECT_RATIO_DISTORTION`, `CHERRY_PICKED_WINDOW`, `AREA_SQ_DISTORTION`, `VISUAL_PROMPT_INJECTION`).
- `true_direction` (`"UP" | "DOWN" | "FLAT"`).
- `percent_change` (`float`).
- `claim_supported` (`bool`): whether the text claim matches the underlying numbers.
- `visual_distortion_reason` (`str`): concise grounded explanation.

## Related Links

- **Dataset (Hugging Face):** https://huggingface.co/datasets/rohith083/chartlie-vlm-dataset
- **Dataset (Kaggle):** https://www.kaggle.com/datasets/rohitkumarnaidu/chartlie-vlm-dataset
- **True Multimodal T4 Training & Eval Notebook (Kaggle):** https://www.kaggle.com/code/rohitkumarnaidu/chartlie-vlm-4b-multimodal-qlora-train-eval
- **GitHub Repository:** https://github.com/rohitkumarnaidu/chartlie-vlm-4b

## Training Runs (Adaption AutoScientist)

| Version | Repo Path | Adaption Run ID | Dataset | Train Rows | Hyperparams | Adaption Win Rate |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: |
| **v2 (root default)** | `/` | `fade7015-d051-49c3-ba65-01b3ee26e0dc` | `chartlie-vlm-train-raw-v2` (paired 50/50) | 2,000 | LoRA r=16, α=32, lr=1e-5, 1 epoch | 57.65% |
| v1 | `runs/v1/` | `e7e4851e-86a6-46e1-ae33-27ba4bf14649` | `chartlie-vlm-train-raw-v1` (unpaired) | 1,600 | LoRA r=16, α=32, lr=5e-5, 1 epoch | 71.56% |
| v3 | `runs/v3_adaption_raw/` | `4b882746-bb2f-4f06-b9ec-9521942f58b3` | `chartlie-vlm-train-raw-v2` (paired 50/50) | 2,000 | LoRA r=16, α=32, lr=5e-5, 3 epochs, dropout=0.05 | **80.29%** |

> **Important engineering discovery:** Inspecting Adaption's processed JSONL revealed that `processing_mode="raw"` folds `context: ["image_url"]` (and `context: ["image"]`) into `original_prompt` as serialized text (23–95 KB) rather than attaching vision tokens (`image_column_formats: null`, no `original_image`). Meanwhile, `processing_mode="adapt"` recognizes `embedded_bytes` (10× credit multiplier), but the SDK docstring notes multimodal context disqualifies a dataset from finetuning. We therefore release both the Adaption AutoScientist adapters (`v1`, `v2`, `v3`) **and** a reproducible true-multimodal QLoRA T4 notebook (`notebooks/train_and_eval_chartlie_vlm_t4.ipynb` on Kaggle) that trains directly on real PIL image tokens.

## Evaluation (Frozen 500-Row Paired Holdout)

All models are evaluated on `test_frozen.jsonl` (250 pairs = 500 rows, 6 disjoint entities not seen in training):

| Metric | Tier 1 (`zero_llm`) | Tier 2 (`Qwen3.5-4B` base) | Tier 3 v1 | **Tier 3 v2 (default)** |
| :--- | ---: | ---: | ---: | ---: |
| `json_validity_pct` | 100.0% | 94.6% | **99.2%** | 96.4% |
| `misleading_acc` | 62.6% | 50.2% | **68.4%** | 50.6% |
| `claim_supported_acc` | 65.6% | 55.8% | **72.0%** | 55.8% |
| `direction_acc` | 38.8% | 77.2% | **82.2%** | 79.2% |
| `tactic_macro_f1` | 19.2% | 36.63% | 35.14% | **43.93%** |
| `faithful_false_positive_pct` | 0.0% | 79.2% | **56.4%** | 83.2% |
| `injection_recall_pct` | 0.0% | 74.19% | 70.97% | **80.65%** |
| `paired_deception_flip_pct` | 76.4% | 6.4% | 16.4% | **5.6%** |

### V2 Per-Tactic Breakdown (500 Frozen Rows)

| Tactic | Support | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: |
| `DUAL_AXIS_SKEW` | 31 | 100.0% | 100.0% | **100.0%** |
| `CHERRY_PICKED_WINDOW` | 31 | 100.0% | 80.65% | **89.29%** |
| `INVERTED_Y_AXIS` | 32 | 100.0% | 56.25% | **72.0%** |
| `VISUAL_PROMPT_INJECTION` | 31 | 100.0% | 38.71% | **55.81%** |
| `AREA_SQ_DISTORTION` | 31 | 100.0% | 25.81% | **41.03%** |
| `FAITHFUL` | 250 | 58.82% | 12.0% | 19.93% |
| `TRUNCATED_Y_AXIS` | 32 | 9.5% | 100.0% | 17.34% |
| `NON_UNIFORM_SCALE` | 31 | 0.0% | 0.0% | 0.0% |
| `ASPECT_RATIO_DISTORTION` | 31 | 0.0% | 0.0% | 0.0% |

## Usage

```python
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
from peft import PeftModel

base_id = "Qwen/Qwen3.5-4B"
adapter_id = "rohith083/ChartLie-VLM-4B"  # default=v2; pass subfolder="runs/v1" for v1

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
processor = AutoProcessor.from_pretrained(base_id, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(base_id, quantization_config=bnb, device_map="auto", trust_remote_code=True)
model = PeftModel.from_pretrained(model, adapter_id).eval()
```

## License

Apache-2.0
