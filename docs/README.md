# ChartLie-VLM-4B Documentation

Start here. Each document covers one part of the application.

| Document | What it covers |
| :--- | :--- |
| [SPEC.md](SPEC.md) | Product and software specification: requirements, output contract, tactic catalog, CLI contract, acceptance criteria. |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Components, module map, data flow, and design decisions. |
| [DATA_SPEC.md](DATA_SPEC.md) | Dataset schema, file columns, split rules, and sampling rules. |
| [EVAL_SPEC.md](EVAL_SPEC.md) | Metric formulas, edge cases, targets, and observed baseline results. |
| [RUNBOOK.md](RUNBOOK.md) | Setup, environment variables, commands, troubleshooting, and release checklist. |
| [specs/audit-output.schema.json](specs/audit-output.schema.json) | Machine-readable JSON Schema for the model output record. |

## Quick facts

- **Base model:** `Qwen/Qwen3.5-4B` (multimodal, 4B).
- **Training path:** Adaption AutoScientist LoRA SFT (`training_method="instruction"`).
- **Output:** one strict JSON audit record per chart and claim.
- **Classes:** 9 tactic labels (1 faithful + 8 deceptive).
- **License:** Apache-2.0.
