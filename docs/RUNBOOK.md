# ChartLie-VLM-4B — Runbook

## 1. Environment

- Python 3.10 or newer (developed on Python 3.14).
- Windows PowerShell commands are shown. Bash equivalents work with `/` paths.
- Git Bash on Windows: use POSIX paths.

## 2. Install

```powershell
pip install -e ".[dev]"      # core + pytest
pip install -e ".[train]"    # + Adaption SDK for upload and SFT
pip install -e ".[eval]"     # + torch, transformers, peft for local VLM eval
```

Or install all extras at once: `pip install -e ".[all]"`.

Eval notes:

- `Qwen/Qwen3.5-4B` needs `transformers>=5.27` and `torchvision` (both in the `eval` extra).
- On a Windows NVIDIA GPU, install the CUDA build of torch and torchvision: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`. A CPU-only torch wheel cannot run 4-bit mode.
- 4-bit mode needs `pip install bitsandbytes` (CUDA only).
- On Windows without a C compiler, set `USE_HUB_KERNELS=NO`. The model then loads with the slower PyTorch reference code. Without it, the kernel loader needs `triton` and a C compiler.

## 3. Secrets

1. Copy `.env.example` to `.env`.
2. Set `ADAPTION_API_KEY`. Optionally set `HF_TOKEN` for later hub upload.
3. Never commit `.env`. It is gitignored.

The smoke and train scripts also check the process environment first. The smoke key loader falls back to `C:\Goals\.env`.

## 4. Step-by-step commands

### 4.1 Unit tests

```powershell
python -m pytest -q
```

Expected: 3 passed.

### 4.2 Local smoke (no network)

```powershell
python src\chartlie_vlm\smoke_adaption.py
```

Builds 18 pairs in `data/smoke/` and prints the Zero-LLM `EvalReport`.

### 4.3 Live Adaption smoke (Gate A)

```powershell
python src\chartlie_vlm\smoke_adaption.py --adaption
```

What it checks:

- `ADAPTION_API_KEY` is present.
- Model list loads.
- `smoke.parquet` uploads in raw mode with `context: ["image_url"]`.
- Dataset processing finishes within 300 seconds.
- `recommend_hyperparams` accepts `Qwen/Qwen3.5-4B`.

Exit codes: `0` ok, `2` missing key, `3` upload/multimodal error.

Last result (2026-12-17, local machine): exit `0`.

- Model list loaded. `Qwen/Qwen3.5-4B` is in the list (supported: `True`).
- `smoke.parquet` (36 rows) uploaded raw. Dataset ID: `08910275-3431-4220-a61b-1dc3b22ce2ab`. Status: `succeeded`.
- `recommend_hyperparams` returned: LoRA, 1 epoch, learning rate `5e-05`, `batch_size=max`, `lora_r=16`, `lora_alpha=32`, `lora_trainable_modules=all-linear`, linear schedule, warmup ratio `0.03`.
- Local Zero-LLM smoke on the 36 rows: misleading 63.89, claim_supported 63.89, direction 36.11, tactic macro-F1 19.27, faithful FP 0.0, injection recall 0.0, paired flip 83.33.

### 4.4 Build full splits (Gate B)

```powershell
python scripts\build_full_splits.py
```

Writes to `data/full/`:

- `train.parquet` and `train.jsonl` — 1,600 rows.
- `test_frozen.jsonl` and `test_frozen.parquet` — 250 pairs = 500 rows.
- `split_summary.json` — counts, entities, and leakage check.

Rendering takes a few minutes. Use `--force` to rebuild. `--allow-small` is for quick checks only.

### 4.5 Launch SFT (Gate C)

```powershell
python scripts\train_adaption_sft.py --rebuild-data --download-dir artifacts\checkpoints
```

Steps:

1. Builds splits if needed and checks the 1,000-row floor.
2. Uploads `train.parquet` raw with columns `prompt`, `completion`, `context: ["image_url"]`.
3. Calls `recommend_hyperparams`.
4. Calls `autoscientist.create` with `training_method="instruction"`, `data_format="chat"`, `max_iterations=3`.
5. Saves `artifacts/train_run.json`.
6. Waits up to 4 hours (override with `--timeout`).
7. Downloads `<run-id>-best-checkpoint.tgz` and extracts it to `artifacts/checkpoints/<run-id>-best/`.

Useful flags:

- `--idempotency-key <key>` — safe retry while a run is active.
- `--dataset-name <name>` — dataset label on Adaption.
- `--timeout <seconds>` — max wait time.
- `--download-dir <path>` — where to put the checkpoint.

Last launch (2026-12-17):

- Dataset: `chartlie-vlm-train-raw-v1`, ID `34fecfdb-bb14-4444-b78b-3503eff82448`, 1,600 rows, status `succeeded`.
- Run ID: `e7e4851e-86a6-46e1-ae33-27ba4bf14649`, model `Qwen/Qwen3.5-4B`, status `running` at launch.
- Live details: `artifacts/train_run.json`.
- The script prints nothing while it waits because Python buffers stdout. To check progress, call `autoscientist.get(<run-id>)` or `autoscientist.list()` through the SDK.

### 4.6 Evaluate Tier 1 baseline

```powershell
python scripts\eval_hf_vlm.py --predictor zero_llm --output artifacts\eval_zero_llm.json
```

### 4.7 Evaluate untuned model (Tier 2)

```powershell
python scripts\eval_hf_vlm.py --predictor model --model Qwen/Qwen3.5-4B --limit 20 --output artifacts\eval_base_preview.json
```

Start with `--limit 20` to check the chat template and output format. Then run on all 500 rows.

On a 6 GB GPU, use 4-bit mode and skip the Triton kernels:

```powershell
$env:USE_HUB_KERNELS = "NO"
python scripts\eval_hf_vlm.py --predictor model --model Qwen/Qwen3.5-4B --quantize 4bit --limit 4 --output artifacts\eval_base_preview.json
```

The untuned base model writes reasoning text first. With `--max-new-tokens 256` it does not reach the JSON, so `json_validity_pct` is 0. On this 6 GB laptop it takes about 2 minutes per row.

### 4.8 Evaluate fine-tuned adapter (Tier 3)

```powershell
python scripts\eval_hf_vlm.py --predictor model --adapter artifacts\checkpoints\<run-id>-best --output artifacts\eval_chartlie.json
```

On a 6 GB GPU, add `--quantize 4bit` and install `bitsandbytes`.

## 5. Outputs

| Path | Contents |
| :--- | :--- |
| `data/smoke/` | Smoke images, JSONL, Parquet, CSV. |
| `data/full/` | Full splits and `split_summary.json`. |
| `artifacts/train_run.json` | Run ID, dataset ID, model, status, best win rate, checkpoint path. |
| `artifacts/checkpoints/` | Downloaded tarball and extracted adapter folder. |
| `artifacts/eval_*.json` | Config, report, per-row predictions. |
| `artifacts/eval_*.md` | Markdown metric table. |

## 6. Troubleshooting

| Symptom | Likely cause | Fix |
| :--- | :--- | :--- |
| `MISSING_KEY` | No `ADAPTION_API_KEY`. | Set it in `.env` or the environment. |
| `MISSING_DATA` in eval | `test_frozen.jsonl` not built. | Run `scripts/build_full_splits.py`. |
| Train script exits with code 2 | Fewer than 1,000 train rows. | Rebuild with `--rebuild-data`. |
| `MULTIMODAL_SMOKE_ERR` | Adaption rejected raw multimodal upload. | Stop and switch to the fallback plan. Do not launch SFT. |
| Upload times out | Large Parquet or slow network. | Retry. Use the same `--idempotency-key`. |
| Run status `failed` | Training error on the cloud. | Read `artifacts/train_run.json` `error` field. |
| `ModuleNotFoundError: torch` | Eval extra not installed. | `pip install -e ".[eval]"`. |
| Bad or empty model JSON | Prompt not followed or wrong chat template. | Check `build_messages` in `eval_hf_vlm.py` and test with `--limit 5`. |

## 7. Release checklist

1. `pytest` passes (3/3).
2. Smoke local + live pass.
3. Full splits built: train >= 1,500 rows, test 500 rows, zero entity overlap.
4. SFT run succeeded; checkpoint extracted.
5. Tier 1, 2, and 3 evals done on the same 500 rows.
6. `grep` check for secrets in all files to publish (`pt_live_`, `hf_`, `ADAPTION_API_KEY`).
7. Release files contain no `.env`, `kaggle.json`, or raw data.
8. Publish model and dataset with Apache-2.0 license and model/dataset cards.
