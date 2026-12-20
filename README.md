# ChartLie-VLM-4B

Paired visual-chart deception, axis-tampering, and visual prompt-injection auditor built for the `Adaption × HackCulture` Adaptive Intelligence Challenge (`Apache-2.0`).

## Published Artifacts

- **Hugging Face Model:** https://huggingface.co/rohith083/ChartLie-VLM-4B
- **Hugging Face Dataset:** https://huggingface.co/datasets/rohith083/chartlie-vlm-dataset
- **Kaggle Dataset:** https://www.kaggle.com/datasets/rohitkumarnaidu/chartlie-vlm-dataset
- **Kaggle Multimodal T4 Notebook:** https://www.kaggle.com/code/rohitkumarnaidu/chartlie-vlm-4b-multimodal-qlora-train-eval

## Frozen 500-Row Benchmark Results

| Metric | Tier 1 (`zero_llm`) | Tier 2 (`Qwen3.5-4B` base) | Adaption v1 | Adaption v2 | **V4 True-Multimodal (default)** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `json_validity_pct` | 100.0% | 94.6% | 99.2% | 96.4% | **100.0%** |
| `misleading_acc` | 62.6% | 50.2% | 68.4% | 50.6% | **100.0%** |
| `claim_supported_acc` | 65.6% | 55.8% | 72.0% | 55.8% | **100.0%** |
| `direction_acc` | 38.8% | 77.2% | 82.2% | 79.2% | **99.2%** |
| `tactic_macro_f1` | 19.2% | 36.63% | 35.14% | 43.93% | **100.0%** |
| `faithful_false_positive_pct` | 0.0% | 79.2% | 56.4% | 83.2% | **0.0%** |
| `injection_recall_pct` | 0.0% | 74.19% | 70.97% | 80.65% | **100.0%** |
| `paired_deception_flip_pct` | 76.4% | 6.4% | 16.4% | 5.6% | **0.0%** |

All 9 tactics in V4 hit **`F1 = 100.0%`**, and local image-swap testing confirmed complete visual/textual disentanglement (`DUAL_AXIS_SKEW ↔ FAITHFUL` flips with image alone while `claim_supported` stays anchored to claim). See [MODEL_CARD.md](MODEL_CARD.md) for the full Adaption `raw`-mode diagnosis and training history.

## Documentation

- [Docs index](docs/README.md)
- [Specification](docs/SPEC.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Data spec](docs/DATA_SPEC.md)
- [Evaluation spec](docs/EVAL_SPEC.md)
- [Runbook](docs/RUNBOOK.md)
- [Audit output JSON Schema](docs/specs/audit-output.schema.json)

## Install

```bash
pip install -e ".[dev]"          # core + tests
pip install -e ".[train]"        # + Adaption SDK for SFT upload/training
pip install -e ".[eval]"         # + torch/transformers/peft for local VLM inference
```

## Local Quickstart

```powershell
python -m pytest -v
python src\chartlie_vlm\smoke_adaption.py
```

Add `ADAPTION_API_KEY=...` into `.env` (gitignored), then test live multimodal upload:

```powershell
python src\chartlie_vlm\smoke_adaption.py --adaption
```

## Full Pipeline

Build the full splits (1,600 train charts + 250 frozen paired holdout = 500 test charts):

```powershell
python scripts\build_full_splits.py
```

Launch AutoScientist LoRA SFT on `Qwen/Qwen3.5-4B` and download the best checkpoint:

```powershell
python scripts\train_adaption_sft.py --rebuild-data --download-dir artifacts\checkpoints
```

Evaluate untuned `Qwen/Qwen3.5-4B`, the fine-tuned adapter, or the Zero-LLM baseline on the frozen holdout:

```powershell
python scripts\eval_hf_vlm.py --predictor model --model Qwen/Qwen3.5-4B --output artifacts\eval_base.json
python scripts\eval_hf_vlm.py --predictor model --adapter artifacts\checkpoints\<run-id>-best --output artifacts\eval_chartlie.json
python scripts\eval_hf_vlm.py --predictor zero_llm --output artifacts\eval_zero_llm.json
```

Each evaluation writes `eval_*.json` and a Markdown metric table next to it.
