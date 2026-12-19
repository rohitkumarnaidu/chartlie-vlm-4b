"""Unit tests for ChartLie-VLM-4B synthetic generator, Zero-LLM baseline, and Paired Flip oracle."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image

from chartlie_vlm.baseline import score_predictions, zero_llm_predict
from chartlie_vlm.generator import (
    DECEPTIVE_TACTICS,
    TACTIC_LABELS,
    build_chart_spec,
    format_prompt_completion,
    generate_dataset_bundle,
    render_chart_png,
)


def test_all_nine_tactics_render_valid_distinct_pngs() -> None:
    sizes = set()
    for idx, tactic in enumerate(TACTIC_LABELS):
        spec = build_chart_spec(
            sample_id=f"u_{idx}",
            pair_id=f"u_{idx}",
            split="train",
            tactic=tactic,
            seed=100 + idx,
        )
        png = render_chart_png(spec, 100 + idx)
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        with Image.open(io.BytesIO(png)) as img:
            w, h = img.size
            assert w >= 300 and h >= 300
            sizes.add((tactic, w, h))
        prompt, completion = format_prompt_completion(spec)
        assert tactic in completion
        assert "Respond strictly as JSON" in prompt
    assert len(sizes) == 9


def test_paired_generation_zero_leakage_and_identical_series(tmp_path: Path) -> None:
    train_rows = generate_dataset_bundle(tmp_path / "out", split="train", count=18, seed_offset=0, paired=False)
    test_rows = generate_dataset_bundle(tmp_path / "out", split="test_frozen", count=8, seed_offset=20_000, paired=True)

    assert len(train_rows) == 18
    assert len(test_rows) == 16
    assert (tmp_path / "out" / "train.parquet").exists()
    assert (tmp_path / "out" / "test_frozen.jsonl").exists()

    train_entities = {str(r["domain_entity"]) for r in train_rows}
    test_entities = {str(r["domain_entity"]) for r in test_rows}
    assert train_entities.isdisjoint(test_entities)

    # Unpaired train rows cycle through all 9 labels evenly.
    for tactic in TACTIC_LABELS:
        assert sum(1 for r in train_rows if r["tactic"] == tactic) == 2

    by_pair: dict[str, list[dict[str, object]]] = {}
    for row in test_rows:
        by_pair.setdefault(str(row["pair_id"]), []).append(row)
    for pair_id, pair in by_pair.items():
        assert len(pair) == 2, pair_id
        assert {p["tactic"] for p in pair} & set(DECEPTIVE_TACTICS)
        assert "FAITHFUL" in {p["tactic"] for p in pair}
        assert pair[0]["percent_change"] == pair[1]["percent_change"]


def test_paired_deception_flip_and_zero_llm_baseline(tmp_path: Path) -> None:
    rows = generate_dataset_bundle(tmp_path / "eval", split="test_frozen", count=9, seed_offset=30_000, paired=True)
    preds = [zero_llm_predict(r["image_bytes"], str(r["prompt"])) for r in rows]  # type: ignore[arg-type]
    report = score_predictions(rows, preds)
    assert report.total_rows == 18
    assert report.json_validity_pct == 100.0
    assert report.tactic_macro_f1 < 65.0


def test_paired_strict_json_train_bundle_and_per_tactic_metrics(tmp_path: Path) -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from eval_hf_vlm import compute_per_tactic_metrics

    rows = generate_dataset_bundle(
        tmp_path / "train_v2",
        split="train",
        count=8,
        seed_offset=50_000,
        paired=True,
        strict_json=True,
    )
    assert len(rows) == 16
    assert sum(1 for r in rows if r["tactic"] == "FAITHFUL") == 8
    assert all("deception_tactic must be one of:" in str(r["prompt"]) for r in rows)

    preds = [r["completion"] for r in rows]
    diag = compute_per_tactic_metrics(rows, preds)
    assert diag["per_tactic"]["FAITHFUL"]["f1_pct"] == 100.0
    assert diag["top_confusions"] == []
