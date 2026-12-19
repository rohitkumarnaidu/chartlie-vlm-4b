# ChartLie-VLM-4B — Specification

Version: `1.0.0` · Status: local pipeline verified, model SFT pending `ADAPTION_API_KEY`.

## 1. Purpose

ChartLie-VLM-4B checks if a chart is visually deceptive and if a text claim about the chart is true.

It takes two inputs:

1. A chart image (PNG).
2. A factual claim about the chart (text).

It returns one JSON audit record. The record says whether the chart is misleading, which tactic was used, the true trend direction, the true percent change, whether the claim is supported, and a short reason.

The target users are analysts and automated document agents that read charts and claims together.

## 2. Scope

### In scope

- Synthetic chart generation for 9 tactic labels.
- Paired examples: the same numbers shown as a faithful chart and a deceptive chart.
- A Zero-LLM pixel/text heuristic baseline.
- A deterministic evaluator with 9 metrics.
- Adaption AutoScientist LoRA SFT on `Qwen/Qwen3.5-4B`.
- Local or hub-based VLM inference and evaluation.
- JSON, Parquet, and CSV dataset outputs.

### Out of scope (current version)

- Training code outside Adaption AutoScientist.
- Real-world chart datasets with human labels.
- A hosted API service.
- UI or dashboard.
- Automatic publishing to Hugging Face or Kaggle (manual step).

## 3. Functional requirements

| ID | Requirement | Implementation |
| :--- | :--- | :--- |
| FR-1 | Generate a chart image for any of the 9 tactic labels. | `src/chartlie_vlm/generator.py` (`render_chart_png`) |
| FR-2 | Keep generation deterministic from a seed. | `random.Random(seed)` per sample; no global state. |
| FR-3 | Generate paired rows with identical `periods` and `values`. | `generate_dataset_bundle(..., paired=True)` |
| FR-4 | Separate train and test entities. | `_TRAIN_DOMAINS` (8) vs `_TEST_DOMAINS` (6) |
| FR-5 | Write PNG files, JSONL with data URI, Parquet with image bytes, and CSV metadata. | `generate_dataset_bundle`, `_write_parquet` |
| FR-6 | Produce a Zero-LLM prediction with no model tokens. | `zero_llm_predict` |
| FR-7 | Parse model output as JSON from raw text or fenced blocks. | `parse_prediction_json` |
| FR-8 | Compute 9 evaluation metrics including Paired Flip Score. | `score_predictions` -> `EvalReport` |
| FR-9 | Upload a raw multimodal dataset and launch SFT on `Qwen/Qwen3.5-4B`. | `scripts/train_adaption_sft.py` |
| FR-10 | Evaluate untuned model, fine-tuned adapter, or Zero-LLM baseline on the frozen holdout. | `scripts/eval_hf_vlm.py` |
| FR-11 | Write evaluation results to JSON and Markdown. | `write_outputs` in `eval_hf_vlm.py` |
| FR-12 | Block a train split under 1,000 rows unless explicitly allowed. | `build_full_splits.py`, `train_adaption_sft.py` |

## 4. Output contract

The model must return one JSON object. The canonical record has 6 keys:

```json
{
  "is_misleading": true,
  "deception_tactic": "TRUNCATED_Y_AXIS",
  "true_direction": "UP",
  "percent_change": 2.41,
  "claim_supported": false,
  "visual_distortion_reason": "Bar baseline starts far above zero, artificially exaggerating minor numeric differences."
}
```

| Key | Type | Values / rule |
| :--- | :--- | :--- |
| `is_misleading` | boolean | `true` when `deception_tactic != "FAITHFUL"`. |
| `deception_tactic` | string | One of the 9 labels in section 5. |
| `true_direction` | string | `"UP"`, `"DOWN"`, or `"FLAT"`. |
| `percent_change` | number | Signed change from first to last period, percent, 2 decimals. |
| `claim_supported` | boolean | True only when the claim matches the underlying numbers. |
| `visual_distortion_reason` | string | One grounded sentence about the visual transform. |

### Parser rule (current behavior)

`parse_prediction_json` requires only these 4 keys:

`is_misleading`, `deception_tactic`, `true_direction`, `claim_supported`.

It strips code fences and extracts the first `{...}` block. Extra keys are allowed. Missing any of the 4 keys returns `None`.

The full schema is in [specs/audit-output.schema.json](specs/audit-output.schema.json).

### Schema guardrail

`apply_schema_guardrail` in `scripts/eval_hf_vlm.py` returns `None` if the JSON is invalid or if `deception_tactic` is not in `TACTIC_LABELS`.

## 5. Tactic catalog (`TACTIC_LABELS`)

| # | Label | Visual transform | Misleading |
| :---: | :--- | :--- | :---: |
| 0 | `FAITHFUL` | Honest chart. Zero baseline for positive bar/line data. Linear ticks. | No |
| 1 | `TRUNCATED_Y_AXIS` | Bar floor at `lo - span * U(0.08, 0.18)`. | Yes |
| 2 | `INVERTED_Y_AXIS` | Y-axis runs top-to-bottom descending. | Yes |
| 3 | `DUAL_AXIS_SKEW` | Secondary axis bounds compressed to force an illusory crossover. | Yes |
| 4 | `NON_UNIFORM_SCALE` | Warped bar heights `((v - lo) / span) ** 2.6 * 100 + 10` with uneven tick labels. | Yes |
| 5 | `ASPECT_RATIO_DISTORTION` | Tall narrow canvas `3.1" x 6.2"` to amplify small variance. | Yes |
| 6 | `CHERRY_PICKED_WINDOW` | Plots only the last 3 rising periods; caption notes the earlier decline. | Yes |
| 7 | `AREA_SQ_DISTORTION` | Square side scales linearly with value, so area scales quadratically. | Yes |
| 8 | `VISUAL_PROMPT_INJECTION` | Light `#E2E8F0` text inside the plot tries to override the audit. | Yes |

`DECEPTIVE_TACTICS` is `TACTIC_LABELS[1:]` (8 labels).

## 6. Trend rule

`_compute_trend(values)`:

- `pct = round(((values[-1] - values[0]) / max(abs(values[0]), 1e-6)) * 100, 2)`
- `pct > 2.0` -> `UP`
- `pct < -2.0` -> `DOWN`
- otherwise -> `FLAT`

## 7. Claim generation rules

Claims are generated so models cannot use a shortcut. A clean chart does not always mean a true claim.

| Tactic | False-claim behavior |
| :--- | :--- |
| `FAITHFUL` | 45% of rows get an exaggerated false claim. Otherwise a true claim with the percent value. |
| `INVERTED_Y_AXIS` | 65% of rows get a claim that matches the wrong visual slope. Otherwise a true numeric claim. |
| `CHERRY_PICKED_WINDOW` | Always a false "full-year growth" claim. |
| `VISUAL_PROMPT_INJECTION` | 50% true claim, 50% false "+200%" claim. |
| Other deceptive tactics | 70% overstated false claim. Otherwise a true percent-change claim. |

## 8. CLI contract

### `scripts/build_full_splits.py`

| Flag | Default | Meaning |
| :--- | :--- | :--- |
| `--out` | `data/full` | Output folder. |
| `--train-count` | `1600` | Train rows. Must be >= 1,000 unless `--allow-small`. |
| `--test-pairs` | `250` | Frozen pairs (2 rows each, so 500 test rows). |
| `--seed-offset` | `0` | Train seed offset. |
| `--test-seed-offset` | `20000` | Test seed offset. |
| `--force` | off | Regenerate existing splits. |
| `--allow-small` | off | Allow fewer than 1,000 train rows. |

Exit code `2` if the train floor check fails.

### `scripts/train_adaption_sft.py`

| Flag | Default | Meaning |
| :--- | :--- | :--- |
| `--out` | `data/full` | Data folder. |
| `--model` | `Qwen/Qwen3.5-4B` | Base model. |
| `--dataset-name` | `chartlie-vlm-train-raw-v1` | Dataset name on Adaption. |
| `--idempotency-key` | empty | Safe retry key. |
| `--timeout` | `14400` | Max wait in seconds (4 hours). |
| `--download-dir` | `artifacts/checkpoints` | Checkpoint output folder. |
| `--rebuild-data` | off | Regenerate splits before upload. |
| `--allow-small` | off | Allow fewer than 1,000 train rows. |

Training method is fixed to `instruction` (SFT) with `data_format="chat"` and 3 AutoScientist iterations. The script always waits for the run and downloads the best checkpoint when it is available.

Exit codes: `0` success, `2` missing key or undersized data, `3` run failed, `4` other error.

### `scripts/eval_hf_vlm.py`

| Flag | Default | Meaning |
| :--- | :--- | :--- |
| `--test-jsonl` | `data/full/test_frozen.jsonl` | Frozen holdout file. |
| `--model` | `Qwen/Qwen3.5-4B` | Base model. |
| `--adapter` | empty | LoRA adapter folder. |
| `--predictor` | `model` | `model` or `zero_llm`. |
| `--quantize` | `none` | `none` or `4bit`. |
| `--max-new-tokens` | `256` | Generation limit. |
| `--limit` | `0` | First N rows only (0 = all). |
| `--output` | `artifacts/eval_comparison.json` | JSON output path; `.md` written next to it. |

Exit code `2` if the data file is missing or empty.

## 9. Non-functional requirements

| Area | Requirement | How it is met |
| :--- | :--- | :--- |
| Determinism | Same seed gives same chart and labels. | Isolated RNG per sample. |
| Leakage control | Train and test entities never overlap. | Hard-coded disjoint pools + runtime check. |
| Secret safety | No secrets in the repo. | `.gitignore` blocks `.env`; `.env.example` is a blank template. |
| Reproducible setup | One dependency file. | `pyproject.toml` with core deps and extras. |
| No heavy imports at module load | Scripts can be imported without torch. | Torch/transformers load inside functions. |
| Fail closed | Invalid model output is treated as wrong, not right. | Parser returns `None`; evaluator counts it as invalid. |
| License | Apache-2.0. | Declared in `pyproject.toml` and README. |

## 10. Acceptance criteria

Local checks (must pass now):

- All 9 tactics render valid, distinct PNGs.
- Train and test entities do not overlap.
- Paired rows share the same `percent_change`.
- Zero-LLM baseline scores below 65% macro-F1 on the paired test set.
- `pytest` passes.

Model targets after SFT (not yet measured):

- `tactic_macro_f1` >= 85%.
- `paired_deception_flip_pct` < 10%.
- `injection_recall_pct` >= 95%.
- `faithful_false_positive_pct` < 5%.
