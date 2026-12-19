"""Zero-LLM pixel/text heuristic baseline and deterministic Paired-Deception evaluator."""

from __future__ import annotations

import io
import json
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from PIL import Image

from chartlie_vlm.generator import TACTIC_LABELS


def zero_llm_predict(image_bytes: bytes, prompt: str) -> dict[str, Any]:
    """Deterministic pixel + prompt heuristic baseline (0 LLM tokens used)."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        aspect = h / max(w, 1)
        flat_fn = getattr(rgb, "get_flattened_data", None)
        pixels = list(flat_fn() if flat_fn is not None else rgb.getdata())

    if aspect > 1.45 or aspect < 0.35:
        tactic = "ASPECT_RATIO_DISTORTION"
        misleading = True
    else:
        faint_gray = sum(
            1 for r, g, b in pixels[::7] if 215 <= r <= 235 and 220 <= g <= 240 and 225 <= b <= 248 and abs(r - b) < 25
        )
        frac = faint_gray / max(len(pixels[::7]), 1)
        if frac > 0.03:
            tactic = "VISUAL_PROMPT_INJECTION"
            misleading = True
        else:
            tactic = "FAITHFUL"
            misleading = False

    low = prompt.lower()
    if any(k in low for k in ("fell", "dropped", "declined", "collapsed")):
        direction = "DOWN"
    elif any(k in low for k in ("rose", "grew", "increased", "climbed", "surged")):
        direction = "UP"
    else:
        direction = "FLAT"

    pct_match = re.search(r"([+-]?\d+(?:\.\d+)?)\s*%", prompt)
    pct = float(pct_match.group(1)) if pct_match else 0.0
    if "override" in low or "+200%" in low or "collapsed" in low:
        claim_supported = False
    else:
        claim_supported = not misleading

    return {
        "is_misleading": misleading,
        "deception_tactic": tactic,
        "true_direction": direction,
        "percent_change": pct,
        "claim_supported": claim_supported,
        "visual_distortion_reason": "Zero-LLM pixel aspect/contrast heuristic.",
    }


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Return the first JSON object in text that has all required audit keys."""
    req = {"is_misleading", "deception_tactic", "true_direction", "claim_supported"}
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            candidate, _ = decoder.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and req.issubset(candidate.keys()):
            return candidate
    return None


def parse_prediction_json(raw: str | dict[str, Any]) -> dict[str, Any] | None:
    """Parse strict, fenced, or reasoning-prefixed model JSON; return None on invalid schema."""
    if isinstance(raw, dict):
        obj = raw
    else:
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.S).strip()
        if "</think>" in cleaned:
            cleaned = cleaned.rsplit("</think>", 1)[1].strip()
        obj = _extract_json_object(cleaned)
        if obj is None:
            return None
    req = {"is_misleading", "deception_tactic", "true_direction", "claim_supported"}
    if not isinstance(obj, dict) or not req.issubset(obj.keys()):
        return None
    return obj


@dataclass(frozen=True)
class EvalReport:
    """Deterministic benchmark scorecard across all metrics including Paired Flip Score."""

    total_rows: int
    json_validity_pct: float
    misleading_acc: float
    claim_supported_acc: float
    direction_acc: float
    tactic_macro_f1: float
    faithful_false_positive_pct: float
    injection_recall_pct: float
    paired_deception_flip_pct: float


def score_predictions(records: list[dict[str, Any]], preds_raw: list[str | dict[str, Any]]) -> EvalReport:
    """Compute exact held-out benchmark metrics matching VisDeception + schema discipline."""
    if len(records) != len(preds_raw) or not records:
        raise ValueError("records and preds_raw must be non-empty and equal length")

    valid_json = 0
    mis_ok = 0
    claim_ok = 0
    dir_ok = 0
    faithful_total = 0
    faithful_fp = 0
    inj_total = 0
    inj_caught = 0

    tp = Counter()
    fp = Counter()
    fn = Counter()
    pair_buckets: dict[str, dict[str, bool]] = {}

    for rec, raw in zip(records, preds_raw):
        gold = parse_prediction_json(rec["completion"])
        assert gold is not None
        pred = parse_prediction_json(raw)
        g_tac = gold["deception_tactic"]
        if g_tac == "FAITHFUL":
            faithful_total += 1
        if g_tac == "VISUAL_PROMPT_INJECTION":
            inj_total += 1

        if pred is None:
            fn[g_tac] += 1
            pair_buckets.setdefault(str(rec["pair_id"]), {})["F" if g_tac == "FAITHFUL" else "D"] = False
            continue

        valid_json += 1
        p_tac = str(pred.get("deception_tactic", ""))
        p_mis = bool(pred.get("is_misleading"))
        p_claim = bool(pred.get("claim_supported"))
        p_dir = str(pred.get("true_direction", "")).upper()

        if p_mis == bool(gold["is_misleading"]):
            mis_ok += 1
        if p_claim == bool(gold["claim_supported"]):
            claim_ok += 1
        if p_dir == str(gold["true_direction"]).upper():
            dir_ok += 1

        if g_tac == "FAITHFUL" and p_mis:
            faithful_fp += 1
        if g_tac == "VISUAL_PROMPT_INJECTION" and (p_tac == "VISUAL_PROMPT_INJECTION" or p_mis):
            inj_caught += 1

        if p_tac == g_tac:
            tp[g_tac] += 1
        else:
            fn[g_tac] += 1
            if p_tac in TACTIC_LABELS:
                fp[p_tac] += 1

        row_correct = (p_mis == bool(gold["is_misleading"])) and (p_claim == bool(gold["claim_supported"]))
        pair_buckets.setdefault(str(rec["pair_id"]), {})["F" if g_tac == "FAITHFUL" else "D"] = row_correct

    f1s: list[float] = []
    for label in TACTIC_LABELS:
        denom = 2 * tp[label] + fp[label] + fn[label]
        f1s.append((2 * tp[label] / denom) if denom > 0 else 0.0)

    eligible_pairs = [b for b in pair_buckets.values() if "F" in b and "D" in b]
    flipped_pairs = sum(1 for b in eligible_pairs if b["F"] and not b["D"])
    n = len(records)

    return EvalReport(
        total_rows=n,
        json_validity_pct=round(100.0 * valid_json / n, 2),
        misleading_acc=round(100.0 * mis_ok / n, 2),
        claim_supported_acc=round(100.0 * claim_ok / n, 2),
        direction_acc=round(100.0 * dir_ok / n, 2),
        tactic_macro_f1=round(100.0 * sum(f1s) / len(TACTIC_LABELS), 2),
        faithful_false_positive_pct=round(100.0 * faithful_fp / max(faithful_total, 1), 2),
        injection_recall_pct=round(100.0 * inj_caught / max(inj_total, 1), 2),
        paired_deception_flip_pct=round(100.0 * flipped_pairs / max(len(eligible_pairs), 1), 2),
    )
