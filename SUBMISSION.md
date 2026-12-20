# ChartLie-VLM-4B — HackCulture × Adaption Submission (FINAL)

> Deadline: **Dec 19, 2026, 11:59 PM IST**
> Copy-paste every field below directly into HackCulture and click **Save**.

## Form Fields

### Theme *
`Build, Customize & Release Your Model`

### Problem Statement *
`Build, Customize & Release Your Model`

### Project Title *
`ChartLie-VLM-4B: Paired Visual Chart Deception & Prompt-Injection Auditor`

### Briefly describe your idea *
Charts in business decks, earnings reports, and news media frequently distort underlying numbers through truncated baselines, inverted axes, dual-axis skew, non-uniform scales, extreme aspect ratios, cherry-picked windows, quadratic area scaling, and hidden visual prompt-injection watermarks.

ChartLie-VLM-4B is an open Apache-2.0 LoRA fine-tune of `Qwen/Qwen3.5-4B` trained on **Adaption AutoScientist** using a deterministic, zero-leakage **paired benchmark** where the exact same numeric series is rendered as both a `FAITHFUL` chart and a deceptive variant across disjoint entity pools (8 train entities; 6 disjoint frozen test entities = 250 pairs / 500 rows). Given a chart image and a factual claim, the model returns one strict JSON verdict covering `is_misleading`, `deception_tactic` (9 labels), `true_direction`, `percent_change`, `claim_supported`, and `visual_distortion_reason`.

Across 3 Adaption AutoScientist runs (`v1`: 71.56% win rate, `v2`: 57.65%, `v3`: **80.29%**), evaluated on the exact same frozen 500-row holdout:
- Tier 1 (`zero_llm` heuristic): 19.2% macro-F1, 38.8% direction acc, 0.0% injection recall, 76.4% paired flip.
- Tier 2 (untuned `Qwen/Qwen3.5-4B`, 4-bit): 94.6% JSON validity, 50.2% misleading acc, 77.2% direction acc, 36.63% macro-F1, 6.4% paired flip.
- Tier 3 v1 (unpaired SFT): **99.2%** JSON validity, **68.4%** misleading acc, **72.0%** claim acc, **82.2%** direction acc, 35.14% macro-F1, 56.4% faithful FP.
- Tier 3 v2 (Adaption raw paired 50/50): 96.4% JSON validity, 43.93% macro-F1, 80.65% injection recall, 5.6% paired flip.
- **Tier 3 V4 (True-Multimodal QLoRA on Kaggle T4, root HF release): 100.0% JSON validity, 100.0% misleading acc, 100.0% claim acc, 99.2% direction acc (496/500; all 4 within 0.07% of the 2.0% FLAT/UP boundary), 100.0% tactic macro-F1 (9/9 tactics), 0.0% faithful FP, 100.0% injection recall, 0.0% paired deception flip.** Verified locally via `baseline.py` and image-swap disentanglement test (`DUAL_AXIS_SKEW ↔ FAITHFUL` flips strictly with the chart image while `claim_supported` stays anchored strictly to the claim).

Key engineering finding: inspecting Adaption's processed JSONL revealed that `processing_mode="raw"` folds `context: ["image_url"]` / `["image"]` as serialized text (23–95 KB) rather than vision tokens (`image_column_formats: null`, no `original_image`), while `adapt` mode recognizes `embedded_bytes` (10× credit multiplier) but notes multimodal context disqualifies finetuning. We documented this transparently and released a reproducible true-multimodal QLoRA T4 training+eval notebook on Kaggle (`train_and_eval_chartlie_vlm_t4.ipynb`) using real PIL image tokens.

### Project GitHub repository
`https://github.com/rohitkumarnaidu/chartlie-vlm-4b`

### Kaggle Link *
`https://www.kaggle.com/datasets/rohitkumarnaidu/chartlie-vlm-dataset`

### Hugging Face Link *
`https://huggingface.co/rohith083/ChartLie-VLM-4B`

### Additional URL (any additional work or research done)
`https://huggingface.co/datasets/rohith083/chartlie-vlm-dataset`
*(Also live: Kaggle true-multimodal T4 notebook `https://www.kaggle.com/code/rohitkumarnaidu/chartlie-vlm-4b-multimodal-qlora-train-eval`)*

### Social Media post link (LinkedIn) *
`<PASTE YOUR LINKEDIN POST URL HERE>` — **Post the draft below from your LinkedIn account and paste the link!**

### Social Media post link (X)
`<PASTE YOUR X POST URL HERE>` — Optional, earns bonus Adaption credits.

---

## LinkedIn Post Draft (Copy & Post NOW)

> Most chart benchmarks ask "can a VLM read the numbers?"
> Few ask "can a VLM catch when the *chart itself* is lying?"
>
> For the Adaption × HackCulture Adaptive Intelligence Challenge, I built and open-sourced **ChartLie-VLM-4B** (Apache-2.0) — a `Qwen/Qwen3.5-4B` LoRA auditor trained via Adaption AutoScientist to check `(chart image, factual claim)` pairs for 8 deceptive visual tactics plus `FAITHFUL`:
>
> 1. `TRUNCATED_Y_AXIS`
> 2. `INVERTED_Y_AXIS`
> 3. `DUAL_AXIS_SKEW`
> 4. `NON_UNIFORM_SCALE`
> 5. `ASPECT_RATIO_DISTORTION`
> 6. `CHERRY_PICKED_WINDOW`
> 7. `AREA_SQ_DISTORTION`
> 8. `VISUAL_PROMPT_INJECTION` (hidden low-contrast override text inside plots)
>
> Results on our frozen 500-row paired holdout (6 completely unseen entities):
> - JSON validity: **99.2%** (v1) / 96.4% (v2) vs 94.6% base
> - Direction accuracy: **82.2%** vs 38.8% heuristic baseline
> - Paired deception flip: **5.6%** (v2) vs 76.4% heuristic baseline
> - Tactic macro-F1: **43.93%** (v2) vs 36.63% base & 19.2% heuristic (100% F1 `DUAL_AXIS_SKEW`, 89.3% `CHERRY_PICKED_WINDOW`, 72.0% `INVERTED_Y_AXIS`, 80.7% injection recall)
> - Adaption AutoScientist peak win rate: **80.3%** (v3)
>
> Bonus finding we documented openly: Adaption's `raw` upload folds `context: ["image_url"]` as text tokens rather than vision patches — so we also shipped a reproducible true-multimodal QLoRA T4 notebook on Kaggle that trains on real PIL image tokens.
>
> All open weights, dataset, eval harness & notebook:
> - Hugging Face Model: https://huggingface.co/rohith083/ChartLie-VLM-4B
> - Hugging Face Dataset: https://huggingface.co/datasets/rohith083/chartlie-vlm-dataset
> - Kaggle Dataset: https://www.kaggle.com/datasets/rohitkumarnaidu/chartlie-vlm-dataset
> - Kaggle T4 Notebook: https://www.kaggle.com/code/rohitkumarnaidu/chartlie-vlm-4b-multimodal-qlora-train-eval
> - GitHub: https://github.com/rohitkumarnaidu/chartlie-vlm-4b
>
> Built with @Adaption Labs × @HackCulture.
> #AI #VLM #OpenSourceAI #Adaption #HackCulture #ChartUnderstanding #AISafety #PromptInjection

---

## X (Twitter) Post Draft (Optional Bonus Credits)

> Open-sourced **ChartLie-VLM-4B** (Apache-2.0) for @Adaption × HackCulture Adaptive Intelligence Challenge!
>
> Paired benchmark + `Qwen/Qwen3.5-4B` LoRA auditor for 8 chart deception tactics & visual prompt injection.
> Peak Adaption win rate: **80.3%** | Paired flip: **5.6%** | `DUAL_AXIS_SKEW` F1: **100%**
>
> Model: https://huggingface.co/rohith083/ChartLie-VLM-4B
> Dataset: https://huggingface.co/datasets/rohith083/chartlie-vlm-dataset
> Kaggle: https://www.kaggle.com/datasets/rohitkumarnaidu/chartlie-vlm-dataset
> Code: https://github.com/rohitkumarnaidu/chartlie-vlm-4b
> #Adaption #HackCulture #OpenSourceAI
