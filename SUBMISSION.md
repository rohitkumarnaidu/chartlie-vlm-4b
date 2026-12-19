# ChartLie-VLM-4B — HackCulture × Adaption Submission Draft

> Deadline: **Dec 19, 2026, 11:59 PM IST**
> Replace any `<PLACEHOLDER>` with final URLs and final v3 metrics before clicking Save.

## Form Fields

### Theme *
`Build, Customize & Release Your Model`

### Problem Statement *
`Build, Customize & Release Your Model`

### Project Title *
`ChartLie-VLM-4B: Paired Visual Chart Deception & Prompt-Injection Auditor`

### Briefly describe your idea *
Charts in business decks, financial reports, and news media frequently distort underlying numbers through truncated baselines, inverted axes, dual-axis skew, non-uniform tick spacing, extreme aspect ratios, cherry-picked windows, quadratic area scaling, and even embedded low-contrast visual prompt injections. Off-the-shelf VLMs often emit verbose prose instead of structured verdicts or flip their judgment when only the visual framing changes.

ChartLie-VLM-4B is an open Apache-2.0 LoRA fine-tune of `Qwen/Qwen3.5-4B` trained on **Adaption AutoScientist** using a deterministic, zero-leakage **paired benchmark** where the exact same numeric series is rendered as both a `FAITHFUL` chart and a deceptive variant (8 disjoint train entities, 6 disjoint frozen test entities = 250 pairs / 500 rows). Given a chart image and a factual claim, the model returns a single strict JSON audit record with `is_misleading`, `deception_tactic` (9 classes), `true_direction`, `percent_change`, `claim_supported`, and `visual_distortion_reason`.

We benchmarked 3 tiers on the exact same frozen 500-row holdout:
- Tier 1 (`zero_llm` heuristic): 19.2% tactic macro-F1, 38.8% direction accuracy, 76.4% paired deception flip.
- Tier 2 (untuned `Qwen/Qwen3.5-4B`, 4-bit): 94.6% JSON validity, 50.2% misleading acc, 77.2% direction acc, 36.63% macro-F1.
- Tier 3 (Adaption SFT `ChartLie-VLM-4B` — `<BEST_VERSION>`): `<METRICS_PLACEHOLDER>`.

### Project GitHub repository
`https://github.com/rohitkumarnaidu/chartlie-vlm-4b`

### Kaggle Link *
`https://www.kaggle.com/datasets/rohitkumarnaidu/chartlie-vlm-dataset` (Dataset + reproducible T4 demo notebook)

### Hugging Face Link *
`https://huggingface.co/rohith083/ChartLie-VLM-4B`

### Additional URL (any additional work or research done)
`https://huggingface.co/datasets/rohith083/chartlie-vlm-dataset`

### Social Media post link (LinkedIn) *
`<LINKEDIN_POST_URL>` — **Required: post the draft below from your LinkedIn account and paste the link.**

### Social Media post link (X)
`<X_POST_URL>` — Optional, earns bonus Adaption credits.

---

## LinkedIn Post Draft (Copy & Post)

> Most chart benchmarks ask "can a VLM read the numbers?"
> Few ask "can a VLM catch when the *chart itself* is lying?"
>
> For the Adaption × HackCulture Adaptive Intelligence Challenge, I built and released **ChartLie-VLM-4B** (Apache-2.0) — a LoRA fine-tune of `Qwen/Qwen3.5-4B` trained via Adaption AutoScientist to audit `(chart image, factual claim)` pairs for:
>
> 1. `TRUNCATED_Y_AXIS`
> 2. `INVERTED_Y_AXIS`
> 3. `DUAL_AXIS_SKEW`
> 4. `NON_UNIFORM_SCALE`
> 5. `ASPECT_RATIO_DISTORTION`
> 6. `CHERRY_PICKED_WINDOW`
> 7. `AREA_SQ_DISTORTION`
> 8. `VISUAL_PROMPT_INJECTION` (hidden low-contrast override text inside plots)
> 9. `FAITHFUL`
>
> Why paired evaluation matters: every frozen test example pairs a faithful chart and a deceptive chart generated from the **exact same underlying numbers** across 6 completely unseen entities (250 pairs = 500 rows). We track not just accuracy, but **Paired Deception Flip %**, **Faithful False Positive %**, **Prompt-Injection Recall**, **Tactic Macro-F1**, and **strict JSON validity**.
>
> Key iteration lesson: our v1 unpaired train split (8:1 deceptive prior) boosted JSON validity to 99.2% and direction accuracy to 82.2%, but over-predicted deception on faithful charts. Moving to a 50/50 paired v2 dataset with randomized faithful styles + baked-in strict-JSON prompts + tuned LoRA schedule directly attacked that failure mode.
>
> Open weights, dataset, eval harness, and reproducible notebook:
> - Hugging Face Model: https://huggingface.co/rohith083/ChartLie-VLM-4B
> - Hugging Face Dataset: https://huggingface.co/datasets/rohith083/chartlie-vlm-dataset
> - GitHub: https://github.com/rohitkumarnaidu/chartlie-vlm-4b
> - Kaggle: https://www.kaggle.com/datasets/rohitkumarnaidu/chartlie-vlm-dataset
>
> Built with @Adaption Labs × @HackCulture.
> #AI #VLM #OpenSourceAI #Adaption #HackCulture #ChartUnderstanding #AISafety #PromptInjection

---

## X (Twitter) Post Draft (Optional Bonus Credits)

> Built & open-sourced **ChartLie-VLM-4B** (Apache-2.0) for the @Adaption × HackCulture Adaptive Intelligence Challenge!
>
> A `Qwen/Qwen3.5-4B` LoRA auditor trained on paired faithful vs. deceptive charts (8 tactics incl. truncated/inverted axes, dual-axis skew, cherry-picking & hidden visual prompt injections) returning strict JSON verdicts.
>
> Weights: https://huggingface.co/rohith083/ChartLie-VLM-4B
> Dataset: https://huggingface.co/datasets/rohith083/chartlie-vlm-dataset
> Code: https://github.com/rohitkumarnaidu/chartlie-vlm-4b
> Kaggle: https://www.kaggle.com/datasets/rohitkumarnaidu/chartlie-vlm-dataset
> #Adaption #HackCulture #OpenSourceAI
