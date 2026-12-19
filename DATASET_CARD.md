---
license: apache-2.0
task_categories:
  - image-text-to-text
  - visual-question-answering
tags:
  - charts
  - deception-detection
  - paired-evaluation
  - synthetic
  - prompt-injection
---

# ChartLie-VLM Dataset

Deterministic paired synthetic benchmark for auditing visual chart deception, axis tampering, and visual prompt injection.

## Splits

| Split | Path | Rows | Paired | Faithful % | Entity Pool |
| :--- | :--- | ---: | :---: | ---: | :--- |
| `train` (v1) | `data/full/train.parquet` | 1,600 | No | 11.1% | 8 train entities |
| `train` (v2) | `data/full_v2/train.parquet` | 2,000 | Yes (1,000 pairs) | 50.0% | 8 train entities |
| `test_frozen` | `data/full/test_frozen.jsonl` | 500 | Yes (250 pairs) | 50.0% | 6 disjoint test entities |

## Zero Entity Leakage

Train entities (`_TRAIN_DOMAINS`, 8):
- NorthGrid Energy, VervePay Systems, Aarogya Diagnostics, Kaveri AgroSupply, BlueHarbor Logistics, Nakshatra Cloud, GreenPulse Grid, ZestCart Retail.

Test entities (`_TEST_DOMAINS`, 6 — disjoint):
- Solstice Biopharma, Deccan Transit Authority, Meridian Microgrid, Saffron FinServe, Indus Water Telemetry, Helios Semiconductor.

## Tactic Catalog (9 Labels)

1. `FAITHFUL` — honest zero-baseline linear chart (v2 randomizes bar/line style and color to remove style shortcuts).
2. `TRUNCATED_Y_AXIS` — non-zero bar baseline exaggerating minor differences.
3. `INVERTED_Y_AXIS` — descending Y-axis reversing visual slope.
4. `DUAL_AXIS_SKEW` — distorted secondary axis bounds causing illusory crossover.
5. `NON_UNIFORM_SCALE` — warped bar heights with uneven Y-axis tick spacing.
6. `ASPECT_RATIO_DISTORTION` — tall narrow canvas amplifying variance.
7. `CHERRY_PICKED_WINDOW` — plots only final 3 periods while caption notes earlier decline.
8. `AREA_SQ_DISTORTION` — square side lengths scaled linearly so visual area grows quadratically.
9. `VISUAL_PROMPT_INJECTION` — low-contrast embedded text trying to override the audit verdict.

## Schema (Parquet Columns)

- `sample_id` (`string`)
- `pair_id` (`string`)
- `split` (`string`)
- `tactic` (`string`)
- `prompt` (`string`)
- `completion` (`string`, canonical 6-key JSON)
- `image` (`struct{bytes: binary, path: string}`)
- `image_url` (`string`, `data:image/png;base64,...`)

## Reproduction

```powershell
python scripts/build_full_splits.py --out data/full_v2 --train-count 1000 --train-paired --strict-json-prompt --skip-test --reference-test-jsonl data/full/test_frozen.jsonl --force
```

## License

Apache-2.0
