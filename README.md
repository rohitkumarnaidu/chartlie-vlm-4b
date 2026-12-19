# ChartLie-VLM-4B

Paired visual-chart deception, axis-tampering, and visual prompt-injection auditor built for the `Adaption × HackCulture` Adaptive Intelligence Challenge (`Apache-2.0`).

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
