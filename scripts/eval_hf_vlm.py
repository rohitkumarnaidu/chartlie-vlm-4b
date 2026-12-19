"""Evaluate Qwen/Qwen3.5-4B zero-shot or the ChartLie-VLM-4B LoRA adapter on frozen holdout."""

from __future__ import annotations

import argparse
import base64
import dataclasses
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from chartlie_vlm.baseline import parse_prediction_json, score_predictions, zero_llm_predict  # noqa: E402
from chartlie_vlm.generator import STRICT_JSON_SUFFIX, TACTIC_LABELS  # noqa: E402

DEFAULT_MODEL = "Qwen/Qwen3.5-4B"
NO_THINK_SYSTEM = "Answer with the JSON object only. Do not show your reasoning."


def load_image(row: dict[str, Any]) -> tuple[Any, bytes]:
    """Return (PIL.Image, png_bytes) from image_path or the embedded data URI."""
    from PIL import Image

    png_bytes: bytes | None = None
    image_path = row.get("image_path")
    if image_path and Path(str(image_path)).exists():
        png_bytes = Path(str(image_path)).read_bytes()
    elif row.get("image_data_uri"):
        data = str(row["image_data_uri"])
        if "," in data:
            data = data.split(",", 1)[1]
        png_bytes = base64.b64decode(data)
    if png_bytes is None:
        raise FileNotFoundError(f"No image available for sample {row.get('sample_id')}")
    image = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    return image, png_bytes


def load_eval_rows(test_jsonl: Path) -> list[dict[str, Any]]:
    """Read frozen eval rows from JSONL."""
    rows: list[dict[str, Any]] = []
    with Path(test_jsonl).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_messages(prompt: str, image: Any, system: str | None = None) -> list[dict[str, Any]]:
    """Build the Qwen-VL chat message with the chart image and audit prompt."""
    messages: list[dict[str, Any]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    )
    return messages


def _load_model_and_processor(
    model_id: str, adapter_path: str, quantize: str
) -> tuple[Any, Any]:
    """Load the Qwen3.5-4B processor and model; optionally attach a LoRA adapter."""
    import torch
    from transformers import AutoProcessor

    try:
        from transformers import AutoModelForImageTextToText as ModelClass
    except ImportError:  # older transformers builds
        from transformers import AutoModelForVision2Seq as ModelClass

    kwargs: dict[str, Any] = {"trust_remote_code": True}
    if quantize == "4bit":
        try:
            from transformers import BitsAndBytesConfig
        except ImportError as exc:
            raise RuntimeError("4-bit eval needs bitsandbytes: pip install bitsandbytes") from exc
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        kwargs["device_map"] = "auto"
    else:
        kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32
        kwargs["device_map"] = "auto"

    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = ModelClass.from_pretrained(model_id, **kwargs)
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return processor, model


def _generate_one(
    processor: Any,
    model: Any,
    prompt: str,
    image: Any,
    max_new_tokens: int,
    *,
    no_thinking: bool = False,
    strict_json: bool = False,
) -> str:
    """Run one chart + claim through the model and return the decoded text."""
    import torch

    text_prompt = prompt + STRICT_JSON_SUFFIX if strict_json else prompt
    tpl_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if no_thinking:
        try:
            text = processor.apply_chat_template(
                build_messages(text_prompt, image), enable_thinking=False, **tpl_kwargs
            )
        except TypeError:
            text = processor.apply_chat_template(
                build_messages(text_prompt, image, system=NO_THINK_SYSTEM), **tpl_kwargs
            )
    else:
        text = processor.apply_chat_template(build_messages(text_prompt, image), **tpl_kwargs)
    # Some processor versions take image tokens in the template; pass images separately.
    inputs = processor(text=[text], images=[image], return_tensors="pt")
    inputs = {k: (v.to(model.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    new_tokens = output_ids[:, inputs["input_ids"].shape[1] :]
    return processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()


def _load_partial_raws(partial_path: Path) -> dict[str, str]:
    """Read saved raw outputs from a previous interrupted run."""
    done: dict[str, str] = {}
    if not partial_path.exists():
        return done
    for line in partial_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "sample_id" in rec and "raw" in rec:
            done[str(rec["sample_id"])] = str(rec["raw"])
    return done


def predict_with_vlm(
    rows: list[dict[str, Any]],
    *,
    model_id: str,
    adapter_path: str,
    quantize: str,
    max_new_tokens: int,
    no_thinking: bool = False,
    strict_json: bool = False,
    partial_path: Path | None = None,
    cached: dict[str, str] | None = None,
) -> list[str]:
    """Generate raw model outputs for every row; append each row to the partial file."""
    cached = cached or {}
    raws: list[str | None] = [None] * len(rows)
    pending: list[tuple[int, dict[str, Any]]] = []
    for idx, row in enumerate(rows):
        sid = str(row.get("sample_id"))
        if sid in cached:
            raws[idx] = cached[sid]
        else:
            pending.append((idx, row))
    if not pending:
        print(f"RESUME_COMPLETE: all {len(rows)} rows loaded from {partial_path}")
        return [str(r) for r in raws]

    processor, model = _load_model_and_processor(model_id, adapter_path, quantize)
    if partial_path is not None:
        partial_path.parent.mkdir(parents=True, exist_ok=True)
    for n, (idx, row) in enumerate(pending, start=1):
        started = time.perf_counter()
        image, _ = load_image(row)
        raw = _generate_one(
            processor,
            model,
            str(row["prompt"]),
            image,
            max_new_tokens,
            no_thinking=no_thinking,
            strict_json=strict_json,
        )
        raws[idx] = raw
        seconds = time.perf_counter() - started
        print(f"[{n}/{len(pending)}] {row.get('sample_id')}: {seconds:.1f}s {raw[:120]}")
        if partial_path is not None:
            with partial_path.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps({"sample_id": row.get("sample_id"), "seconds": round(seconds, 2), "raw": raw})
                    + "\n"
                )
    return [str(r) for r in raws]


def predict_with_zero_llm(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run the Tier-1 zero-LLM heuristic through the same eval harness."""
    preds: list[dict[str, Any]] = []
    for row in rows:
        _, png_bytes = load_image(row)
        preds.append(zero_llm_predict(png_bytes, str(row["prompt"])))
    return preds


def apply_schema_guardrail(raw: str | dict[str, Any]) -> dict[str, Any] | None:
    """Keep only predictions with a valid JSON schema and a known tactic label."""
    parsed = parse_prediction_json(raw)
    if parsed is None:
        return None
    if str(parsed.get("deception_tactic", "")) not in TACTIC_LABELS:
        return None
    return parsed


def compute_per_tactic_metrics(
    rows: list[dict[str, Any]], preds_raw: list[Any]
) -> dict[str, Any]:
    """Compute per-tactic precision/recall/F1 and confusion counts."""
    from collections import Counter

    support: Counter[str] = Counter()
    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    fn: Counter[str] = Counter()
    confusions: Counter[tuple[str, str]] = Counter()

    for row, raw in zip(rows, preds_raw):
        gold = str(row.get("tactic", ""))
        support[gold] += 1
        parsed = apply_schema_guardrail(raw) if isinstance(raw, (str, dict)) else None
        if parsed is None:
            fn[gold] += 1
            confusions[(gold, "INVALID")] += 1
            continue
        pred = str(parsed.get("deception_tactic", ""))
        confusions[(gold, pred)] += 1
        if pred == gold:
            tp[gold] += 1
        else:
            fn[gold] += 1
            if pred in TACTIC_LABELS:
                fp[pred] += 1

    per_tactic: dict[str, dict[str, float | int]] = {}
    for label in TACTIC_LABELS:
        t, p_err, n_err = tp[label], fp[label], fn[label]
        prec = (100.0 * t / (t + p_err)) if (t + p_err) else 0.0
        rec = (100.0 * t / (t + n_err)) if (t + n_err) else 0.0
        f1 = (200.0 * t / (2 * t + p_err + n_err)) if (2 * t + p_err + n_err) else 0.0
        per_tactic[label] = {
            "support": support[label],
            "tp": t,
            "fp": p_err,
            "fn": n_err,
            "precision_pct": round(prec, 2),
            "recall_pct": round(rec, 2),
            "f1_pct": round(f1, 2),
        }

    top_confusions = [
        {"gold": g, "pred": p, "count": n}
        for (g, p), n in sorted(confusions.items(), key=lambda item: (-item[1], item[0][0], item[0][1]))
        if g != p
    ][:15]
    return {"per_tactic": per_tactic, "top_confusions": top_confusions}


def write_outputs(
    output_path: Path,
    report: dict[str, Any],
    rows: list[dict[str, Any]],
    preds_raw: list[Any],
    config: dict[str, Any],
) -> None:
    """Write JSON comparison record and a Markdown metric table."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    diagnostics = compute_per_tactic_metrics(rows, preds_raw)
    per_row = []
    for row, raw in zip(rows, preds_raw):
        parsed = apply_schema_guardrail(raw) if isinstance(raw, (str, dict)) else None
        per_row.append(
            {
                "sample_id": row.get("sample_id"),
                "pair_id": row.get("pair_id"),
                "gold_tactic": row.get("tactic"),
                "prediction": parsed if parsed is not None else (raw if isinstance(raw, dict) else str(raw)),
                "schema_valid": parsed is not None,
            }
        )
    payload = {
        "config": config,
        "report": report,
        "per_tactic": diagnostics["per_tactic"],
        "top_confusions": diagnostics["top_confusions"],
        "rows": per_row,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_lines = [
        "| Metric | Value |",
        "| :--- | ---: |",
    ]
    for key, value in report.items():
        md_lines.append(f"| `{key}` | {value} |")
    md_lines.extend(
        [
            "",
            "| Tactic | Support | Precision | Recall | F1 |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for label, stats in diagnostics["per_tactic"].items():
        md_lines.append(
            f"| `{label}` | {stats['support']} | {stats['precision_pct']} | {stats['recall_pct']} | {stats['f1_pct']} |"
        )
    md_path = output_path.with_suffix(".md")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("EVAL_JSON_SAVED:", output_path)
    print("EVAL_MD_SAVED:", md_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Qwen/Qwen3.5-4B or the ChartLie-VLM-4B adapter on test_frozen.jsonl"
    )
    parser.add_argument("--test-jsonl", type=Path, default=PROJECT_ROOT / "data" / "full" / "test_frozen.jsonl")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter", default="", help="Path to extracted LoRA adapter dir (optional)")
    parser.add_argument(
        "--predictor",
        choices=("model", "zero_llm"),
        default="model",
        help="model = Qwen3.5-4B (zero-shot or adapter); zero_llm = Tier-1 heuristic",
    )
    parser.add_argument("--quantize", choices=("none", "4bit"), default="none")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only the first N rows (0 = all)")
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        help="Turn off model reasoning text (enable_thinking=False, system fallback)",
    )
    parser.add_argument(
        "--strict-json",
        action="store_true",
        help="Append an eval-only suffix that asks for one JSON object and no prose",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse rows saved in <output>.raw.jsonl and only generate missing rows",
    )
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "artifacts" / "eval_comparison.json")
    args = parser.parse_args(argv)

    test_jsonl = Path(args.test_jsonl)
    if not test_jsonl.exists():
        print(f"MISSING_DATA: {test_jsonl} not found. Run scripts/build_full_splits.py first.")
        return 2

    rows = load_eval_rows(test_jsonl)
    if args.limit > 0:
        rows = rows[: args.limit]
    if not rows:
        print("EMPTY_DATA: no eval rows found")
        return 2

    config = {
        "predictor": args.predictor,
        "model": args.model if args.predictor == "model" else "zero_llm_heuristic",
        "adapter": args.adapter or None,
        "quantize": args.quantize if args.predictor == "model" else None,
        "prompt_mode": "strict_json" if args.strict_json else "dataset",
        "no_thinking": bool(args.no_thinking) if args.predictor == "model" else False,
        "max_new_tokens": args.max_new_tokens if args.predictor == "model" else None,
        "test_jsonl": str(test_jsonl),
        "rows": len(rows),
    }
    print("EVAL_CONFIG:", json.dumps(config))

    if args.predictor == "zero_llm":
        preds_raw: list[Any] = predict_with_zero_llm(rows)
    else:
        output_path = Path(args.output)
        partial_path = output_path.with_suffix(".raw.jsonl")
        cached: dict[str, str] = {}
        if args.resume:
            cached = _load_partial_raws(partial_path)
            print(f"RESUME: {len(cached)} saved rows in {partial_path}")
        elif partial_path.exists():
            partial_path.unlink()
        preds_raw = predict_with_vlm(
            rows,
            model_id=args.model,
            adapter_path=args.adapter,
            quantize=args.quantize,
            max_new_tokens=args.max_new_tokens,
            no_thinking=args.no_thinking,
            strict_json=args.strict_json,
            partial_path=partial_path,
            cached=cached,
        )

    report = dataclasses.asdict(score_predictions(rows, preds_raw))
    print("EVAL_REPORT:", json.dumps(report, indent=2))
    write_outputs(Path(args.output), report, rows, preds_raw, config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
