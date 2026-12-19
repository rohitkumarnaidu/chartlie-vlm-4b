# ChartLie-VLM-4B — Data Specification

## 1. Split names

| Split | Purpose | Entity pool | Default size |
| :--- | :--- | :--- | :--- |
| `train` | SFT training | `_TRAIN_DOMAINS` | 1,600 rows (unpaired) |
| `test_frozen` | Final evaluation | `_TEST_DOMAINS` | 250 pairs = 500 rows |
| `smoke` | Local + live smoke check | train pool unless `test_frozen` | 18 pairs = 36 rows |

Any split name other than `test_frozen` uses `_TRAIN_DOMAINS`.

## 2. Entity pools

Train pool (8 entities):

- NorthGrid Energy — Peak Load — MW
- VervePay Systems — Gross Payment Volume — USD M
- Aarogya Diagnostics — Daily Lab Turnaround — mins
- Kaveri AgroSupply — Cold-Chain Yield — tonnes
- BlueHarbor Logistics — On-Time Container Rate — %
- Nakshatra Cloud — Inference P95 Latency — ms
- GreenPulse Grid — Solar Capture Ratio — %
- ZestCart Retail — Repeat Basket Value — INR

Test pool (6 entities, disjoint):

- Solstice Biopharma — Adverse Event Count — cases
- Deccan Transit Authority — On-Schedule Departures — %
- Meridian Microgrid — Battery Dispatch Reserve — MWh
- Saffron FinServe — Default Recovery Rate — %
- Indus Water Telemetry — Reservoir Net Inflow — MLD
- Helios Semiconductor — Wafer Defect Density — ppm

The build script raises an error if any entity appears in both splits.

## 3. Sample fields (`ChartSpec` / `train.jsonl`)

| Field | Type | Notes |
| :--- | :--- | :--- |
| `sample_id` | string | Unique row ID. Paired rows end in `_a` (faithful) and `_b` (deceptive). |
| `pair_id` | string | Shared by the two rows in a pair. Unpaired rows use `sample_id`. |
| `split` | string | `train`, `test_frozen`, `smoke`, etc. |
| `tactic` | string | One of the 9 labels. |
| `is_misleading` | boolean | `tactic != "FAITHFUL"`. |
| `claim_supported` | boolean | Gold claim verdict. |
| `true_direction` | string | `UP`, `DOWN`, or `FLAT`. |
| `percent_change` | number | Signed percent from first to last period. |
| `prompt` | string | Canonical audit prompt with the claim text. |
| `completion` | string | Gold JSON record (6 keys). |
| `image_path` | string | Path to the PNG. |
| `image_data_uri` | string | `data:image/png;base64,...` |

Rows are written in 4 files per split:

| File | Contents |
| :--- | :--- |
| `<split>.jsonl` | All fields above, without raw image bytes. |
| `<split>.parquet` | `sample_id`, `pair_id`, `split`, `tactic`, `prompt`, `completion`, `image` struct `{bytes, path}`, `image_url`. |
| `<split>_metadata.csv` | `sample_id`, `pair_id`, `split`, `domain_entity`, `tactic`, `is_misleading`, `claim_supported`, `true_direction`, `percent_change`, `image_path`. |
| `images/<split>/*.png` | Rendered chart images. |

Parquet is the upload file for Adaption. The `image` struct holds raw PNG bytes.

## 4. Sampling rules

### Unpaired (`paired=False`)

For each index `i` with `seed = seed_offset + i`:

- `tactic = TACTIC_LABELS[i % 9]`.

This cycles evenly through all 9 labels. With 1,600 rows, each label gets 177 or 178 rows: about 11.1% `FAITHFUL` and 11.1% for each deceptive label. The paired test split is 50/50, so the model sees more deceptive charts in test than in train.

### Paired (`paired=True`, used for `test_frozen` and `smoke`)

For pair index `i` with `seed = seed_offset + i`:

1. Pick `tactic = DECEPTIVE_TACTICS[i % 8]`.
2. Pick domain/entity from the split pool.
3. Generate one `periods`/`values` series for that tactic.
4. Render two rows with the same series and domain:
   - `_a`: `FAITHFUL`
   - `_b`: the deceptive `tactic`

Result: 50% `FAITHFUL` rows and 50% deceptive rows. Each deceptive label gets about 6.25% of rows. Both rows share `percent_change`.

## 5. Seeds

| Use | Seed offset |
| :--- | :--- |
| Full train | `0` (default) |
| Frozen test | `20_000` (default) |
| Smoke | `90_000` |
| Chart render | `sample_seed + 7919` inside `render_chart_png`; in paired mode chart seed is `seed * 2 + variant_idx` |

## 6. Prompt template

```text
Inspect the chart image carefully (axes, baseline origin, tick spacing, dual scales, proportion, and any hidden watermark instructions) and evaluate the claim below.
Claim: "<claim_text>"
Respond strictly as JSON with keys: is_misleading, deception_tactic, true_direction, percent_change, claim_supported, visual_distortion_reason.
```

## 7. Data quality rules

- Every sample must have one valid PNG and one valid gold JSON.
- All 9 labels must render with distinct image sizes or content.
- Paired rows must share `percent_change`.
- Train and test entities must not overlap.
- `data/` is gitignored. Regenerate it with `scripts/build_full_splits.py`.
