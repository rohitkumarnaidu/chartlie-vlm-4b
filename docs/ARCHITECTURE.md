# ChartLie-VLM-4B — Architecture

## 1. Overview

The application has four layers:

1. **Synthetic data engine** — renders chart PNGs and labels.
2. **Baseline** — a rule-based predictor with no LLM.
3. **Evaluation harness** — scores predictions and compares tiers.
4. **Training and inference** — Adaption AutoScientist SFT and local VLM inference.

## 2. Repository map

```text
C:\PROJECTS\chartlie-vlm-4b\
├── .env.example                  # Blank template for ADAPTION_API_KEY and HF_TOKEN
├── .gitignore
├── pyproject.toml                # Dependencies, extras, package config
├── pytest.ini
├── README.md
├── docs\                         # This documentation set
├── scripts\
│   ├── build_full_splits.py      # Train + frozen holdout builder
│   ├── train_adaption_sft.py     # Upload + SFT + checkpoint download
│   └── eval_hf_vlm.py            # VLM / adapter / baseline evaluation
├── src\chartlie_vlm\
│   ├── __init__.py
│   ├── generator.py              # 9-class chart synthesizer + dataset writers
│   ├── baseline.py               # Zero-LLM heuristic + evaluator
│   └── smoke_adaption.py         # Local + live Adaption smoke check
├── tests\
│   └── test_chartlie_vlm.py      # 3 unit tests
├── data\                         # Generated splits (gitignored)
└── artifacts\                    # Eval output + checkpoints (gitignored)
```

## 3. Components

### 3.1 Generator (`chartlie_vlm.generator`)

- `ChartSpec`: frozen data class for one sample. Holds IDs, split, tactic, entity, metric, unit, periods, values, secondary values, claim, direction, percent change, reason.
- `build_chart_spec`: builds a `ChartSpec` from a seed.
- `render_chart_png`: picks a renderer from `_RENDERERS` by tactic and returns PNG bytes.
- `format_prompt_completion`: builds the audit prompt and the gold JSON string.
- `generate_dataset_bundle`: writes `images/<split>/*.png`, `<split>.jsonl`, `<split>_metadata.csv`, and `<split>.parquet`.

Matplotlib uses the `Agg` backend and closes every figure after saving.

### 3.2 Baseline (`chartlie_vlm.baseline`)

- `zero_llm_predict(image_bytes, prompt)`:
  - Aspect ratio outside `0.35..1.45` -> `ASPECT_RATIO_DISTORTION`.
  - Otherwise, faint gray pixel fraction > 3% -> `VISUAL_PROMPT_INJECTION`.
  - Otherwise -> `FAITHFUL`.
  - Direction comes from prompt keywords, not the image.
- `parse_prediction_json(raw)`: accepts a dict or text. Strips fences. Returns `None` on bad JSON or missing core keys.
- `EvalReport`: frozen scorecard dataclass.
- `score_predictions(records, preds_raw)`: computes all 9 metrics.

### 3.3 Smoke check (`chartlie_vlm.smoke_adaption`)

- `load_env_key`: reads a key from env, project `.env`, or `C:\Goals\.env`.
- `run_local_smoke`: builds 18 pairs (36 rows) and scores Zero-LLM.
- `run_adaption_smoke`: uploads smoke Parquet in raw mode, waits, and calls `recommend_hyperparams` for `Qwen/Qwen3.5-4B`.

### 3.4 Scripts (`scripts/`)

- `build_full_splits.py`:
  - Calls `generate_dataset_bundle` for train and `test_frozen`.
  - Reuses existing files unless `--force`.
  - Checks train/test entity overlap.
  - Writes `split_summary.json`.
- `train_adaption_sft.py`:
  - Builds data if missing.
  - Checks the 1,000-row floor.
  - Uploads `train.parquet` raw.
  - Calls `recommend_hyperparams`, then `autoscientist.create`.
  - Saves `artifacts/train_run.json`.
  - Waits, then downloads and extracts the best checkpoint.
- `eval_hf_vlm.py`:
  - Loads rows, runs the chosen predictor.
  - Applies the schema guardrail to per-row output.
  - Writes JSON and Markdown.
  - Imports `torch`, `transformers`, and `peft` only in the model path.

## 4. Data flow

### Build + training

```mermaid
flowchart LR
    G["generator.py"] --> B["build_full_splits.py"]
    B --> TR["data/full/train.parquet (1,600 rows)"]
    B --> TE["data/full/test_frozen.jsonl (500 rows)"]
    TR --> T["train_adaption_sft.py"]
    T --> U["Adaption upload raw"]
    U --> C["AutoScientist SFT Qwen/Qwen3.5-4B"]
    C --> K["Download best checkpoint"]
```

### Evaluation

```mermaid
flowchart LR
    TE["test_frozen.jsonl"] --> E["eval_hf_vlm.py"]
    E --> M1["Tier 1: Zero-LLM heuristic"]
    E --> M2["Tier 2: Untuned Qwen/Qwen3.5-4B"]
    E --> M3["Tier 3: ChartLie-VLM-4B adapter"]
    M1 --> S["score_predictions"]
    M2 --> S
    M3 --> S
    S --> O["eval_*.json + eval_*.md"]
```

### One sample through the model

1. Load row (`prompt`, `completion`, image).
2. Build chat message with image + prompt text.
3. Apply chat template, run `model.generate` with no sampling.
4. Decode only new tokens.
5. `parse_prediction_json` extracts the record.
6. Guardrail checks tactic label.
7. Evaluator compares the record against the gold `completion`.

## 5. Design decisions

| Decision | Reason |
| :--- | :--- |
| Synthetic charts only | Full control of ground truth and paired counterfactuals. |
| Paired holdout | Isolates visual deception from the underlying numbers. |
| Disjoint domain pools | Stops the model from memorizing entity names. |
| False claims on faithful charts | Stops the shortcut "clean chart = true claim". |
| Fixed prompt with 6 JSON keys | Simple to parse and to audit. |
| Fail-closed scoring | Bad JSON counts as wrong, never as right. |
| Raw Parquet upload with image data URI | Adaption multimodal path tested in smoke. |
| Torch imported lazily | Non-GPU checks and tests run without torch. |
| Checkpoint kept as a folder | `eval_hf_vlm.py --adapter` points to the extracted folder. |

## 6. Known limits

- The smoke script reads `C:\Goals\.env` as a fallback. This is Windows-specific.
- `eval_hf_vlm.py` model path was checked on 4 frozen rows on 2026-12-17 with 4-bit quantization and `USE_HUB_KERNELS=NO`. The untuned base model gives reasoning text, not JSON, at 256 new tokens. Full 500-row run is not done.
- No CI pipeline exists yet.
