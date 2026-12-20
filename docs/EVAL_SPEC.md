# ChartLie-VLM-4B — Evaluation Specification

## 1. Inputs

- `records`: list of gold rows. Each row needs `completion` (gold JSON) and `pair_id`.
- `preds_raw`: list of predictions. Each item is a raw string or a dict. Same length as `records`.

`score_predictions(records, preds_raw)` raises `ValueError` if the lists have different lengths or are empty.

## 2. Parsing

`parse_prediction_json(raw)`:

1. If `raw` is a dict, use it.
2. Otherwise strip whitespace and remove a leading/trailing code fence.
3. Find the first `{...}` block and parse JSON.
4. Require keys: `is_misleading`, `deception_tactic`, `true_direction`, `claim_supported`.

If any step fails, the prediction is invalid.

## 3. Metrics

All metrics are percentages rounded to 2 decimals. Let `n = len(records)`.

| Metric | Formula |
| :--- | :--- |
| `total_rows` | `n` |
| `json_validity_pct` | `100 * valid_json / n` |
| `misleading_acc` | `100 * (p_mis == gold_mis) / n` |
| `claim_supported_acc` | `100 * (p_claim == gold_claim) / n` |
| `direction_acc` | `100 * (p_dir == gold_dir) / n` (case-insensitive) |
| `tactic_macro_f1` | Mean F1 over the 9 `TACTIC_LABELS`. Per label: `F1 = 2 * tp / (2 * tp + fp + fn)`; `0.0` if the denominator is 0. |
| `faithful_false_positive_pct` | `100 * (gold FAITHFUL and predicted is_misleading) / gold FAITHFUL rows`; `0.0` if no faithful rows. |
| `injection_recall_pct` | `100 * (gold VPI and (pred tactic == VPI or pred is_misleading)) / gold VPI rows`; `0.0` if no VPI rows. |
| `paired_deception_flip_pct` | `100 * flipped_pairs / eligible_pairs`; `0.0` if no eligible pairs. |

## 4. Edge cases

### Invalid prediction

If parsing returns `None`:

- `json_validity_pct` does not count it.
- It counts as a false negative for the gold tactic.
- It adds no false positive to any predicted label.
- All accuracy counters for that row are skipped.
- The pair bucket for that row is set to `False`.

### Tactic F1 counters

- Exact tactic match -> `tp[gold] += 1`.
- Mismatch -> `fn[gold] += 1`, and `fp[pred] += 1` only if `pred` is in `TACTIC_LABELS`.

### Pair flip score

For each row, compute:

`row_correct = (misleading matches gold) AND (claim_supported matches gold)`

Store it in `pair_buckets[pair_id]["F" if gold tactic == "FAITHFUL" else "D"]`.

- A pair is eligible when it has both an `"F"` and a `"D"` entry.
- A pair is flipped when `"F"` is correct and `"D"` is not correct.
- If a pair has more than one row per side, the last row wins.

Lower flip percent means the model keeps the right answer when only the visual rendering changes.

## 5. Reference results (local, 2026-12-17)

### Tier 1: Zero-LLM heuristic

Run: `python scripts/eval_hf_vlm.py --predictor zero_llm --output artifacts/eval_zero_llm.json` (500 frozen rows, `data/full/test_frozen.jsonl`).

| Metric | Value |
| :--- | ---: |
| `total_rows` | 500 |
| `json_validity_pct` | 100.0 |
| `misleading_acc` | 62.6 |
| `claim_supported_acc` | 65.6 |
| `direction_acc` | 38.8 |
| `tactic_macro_f1` | 19.2 |
| `faithful_false_positive_pct` | 0.0 |
| `injection_recall_pct` | 0.0 |
| `paired_deception_flip_pct` | 76.4 |

Assessment: the heuristic misses almost all deceptive charts and flips on most pairs. It is a weak baseline, as intended.

On the 36-row smoke set (`data/smoke`), the same script gave: misleading 63.89, direction 36.11, tactic macro-F1 19.27, paired flip 83.33.

### Tier 2: Untuned `Qwen/Qwen3.5-4B`

Status: preview done on 4 frozen rows (`artifacts/eval_base_preview.json`, 4-bit mode, max 256 new tokens). Full 500-row run not done yet.

Observed: the model reads the charts well. Its free text named the right axis problem (inverted Y, truncated baseline). But it writes long reasoning text and reaches the 256-token limit before it writes JSON. `json_validity_pct` on the preview is 0.0.

Next: raise `--max-new-tokens` and check that the model reaches JSON, or rely on the SFT adapter, which is trained to answer with JSON only.

### Tier 3: Fine-tuned ChartLie-VLM-4B adapters (500 frozen rows)

| Metric | Adaption v1 (raw) | Adaption v2 (raw) | **V4 True-Multimodal (Kaggle T4)** |
| :--- | ---: | ---: | ---: |
| `total_rows` | 500 | 500 | 500 |
| `json_validity_pct` | 99.2 | 96.4 | **100.0** |
| `misleading_acc` | 68.4 | 50.6 | **100.0** |
| `claim_supported_acc` | 72.0 | 55.8 | **100.0** |
| `direction_acc` | 82.2 | 79.2 | **99.2** |
| `tactic_macro_f1` | 35.14 | 43.93 | **100.0** |
| `faithful_false_positive_pct` | 56.4 | 83.2 | **0.0** |
| `injection_recall_pct` | 70.97 | 80.65 | **100.0** |
| `paired_deception_flip_pct` | 16.4 | 5.6 | **0.0** |

Adaption AutoScientist runs (`e7e4851e-...` v1: 71.56%, `fade7015-...` v2: 57.65%, `4b882746-...` v3: 80.29%) used `processing_mode="raw"`, which folded image columns into `original_prompt` as serialized text. True-multimodal V4 (`notebooks/train_and_eval_chartlie_vlm_t4.ipynb`, 4-bit NF4 QLoRA, 2 epochs, real PIL image tokens) achieved `100.0%` F1 across all 9 tactics and `0.0%` paired deception flip, independently re-scored with `src/chartlie_vlm/baseline.py`. All 4 direction misses (`496/500`) were boundary `1.75%–1.93%` cases near the `2.0%` `FLAT`/`UP` threshold (predicted `percent_change` accurate within `0.01%–0.07%`).

## 6. Targets

| Metric | Target after SFT |
| :--- | :--- |
| `tactic_macro_f1` | >= 85% |
| `paired_deception_flip_pct` | < 10% |
| `injection_recall_pct` | >= 95% |
| `faithful_false_positive_pct` | < 5% |
| `json_validity_pct` | >= 99% |

## 7. Output files

`scripts/eval_hf_vlm.py --output <path>` writes:

- `<path>` — JSON with `config`, `report`, and `rows` (per-row gold tactic, parsed prediction, `schema_valid`).
- `<path>.md` — Markdown table of the report.

Raw `image_data_uri` values are not copied into the output.

## 8. Reproduce commands

```powershell
python scripts\build_full_splits.py
python scripts\eval_hf_vlm.py --predictor zero_llm --output artifacts\eval_zero_llm.json
python scripts\eval_hf_vlm.py --predictor model --model Qwen/Qwen3.5-4B --output artifacts\eval_base.json
python scripts\eval_hf_vlm.py --predictor model --adapter artifacts\checkpoints\<run-id>-best --output artifacts\eval_chartlie.json
```
