"""Build the full training split and frozen paired holdout into data/full/."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from chartlie_vlm.generator import generate_dataset_bundle  # noqa: E402

MIN_TRAIN_ROWS = 1_000  # Adaption multimodal SFT minimum
DEFAULT_TRAIN_ROWS = 1_600
DEFAULT_TEST_PAIRS = 250
DEFAULT_TEST_SEED_OFFSET = 20_000


def build_full_splits(
    out_dir: Path = PROJECT_ROOT / "data" / "full",
    *,
    train_count: int = DEFAULT_TRAIN_ROWS,
    test_pairs: int = DEFAULT_TEST_PAIRS,
    seed_offset: int = 0,
    test_seed_offset: int = DEFAULT_TEST_SEED_OFFSET,
    force: bool = False,
    train_paired: bool = False,
    strict_json_prompt: bool = False,
    skip_test: bool = False,
    reference_test_jsonl: Path | None = None,
) -> dict[str, object]:
    """Render train + frozen paired holdout bundles and verify zero leakage."""
    out_dir = Path(out_dir)
    train_parquet = out_dir / "train.parquet"
    test_jsonl = reference_test_jsonl if reference_test_jsonl is not None else (out_dir / "test_frozen.jsonl")

    if force or not train_parquet.exists():
        train_rows = generate_dataset_bundle(
            out_dir,
            split="train",
            count=train_count,
            seed_offset=seed_offset,
            paired=train_paired,
            strict_json=strict_json_prompt,
        )
    else:
        train_rows = _load_jsonl(out_dir / "train.jsonl")

    if skip_test:
        test_rows = _load_jsonl(test_jsonl) if test_jsonl.exists() else []
    elif force or not test_jsonl.exists():
        test_rows = generate_dataset_bundle(
            out_dir,
            split="test_frozen",
            count=test_pairs,
            seed_offset=test_seed_offset,
            paired=True,
        )
    else:
        test_rows = _load_jsonl(test_jsonl)

    train_entities = {str(r["domain_entity"]) for r in train_rows}
    test_entities = {str(r["domain_entity"]) for r in test_rows}
    overlap = train_entities & test_entities
    if overlap:
        raise RuntimeError(f"train/test domain leakage detected: {sorted(overlap)}")

    summary: dict[str, object] = {
        "out_dir": str(out_dir),
        "train_rows": len(train_rows),
        "train_paired": train_paired,
        "strict_json_prompt": strict_json_prompt,
        "test_rows": len(test_rows),
        "test_pairs": len(test_rows) // 2,
        "train_entities": sorted(train_entities),
        "test_entities": sorted(test_entities),
        "train_parquet": str(train_parquet),
        "test_jsonl": str(test_jsonl),
    }
    (out_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _load_jsonl(path: Path) -> list[dict[str, object]]:
    """Read rows back from a generated JSONL file without the raw image bytes."""
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build ChartLie-VLM-4B full train + frozen test splits")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "full")
    parser.add_argument("--train-count", type=int, default=DEFAULT_TRAIN_ROWS)
    parser.add_argument("--test-pairs", type=int, default=DEFAULT_TEST_PAIRS)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--test-seed-offset", type=int, default=DEFAULT_TEST_SEED_OFFSET)
    parser.add_argument("--force", action="store_true", help="Regenerate splits even if files exist")
    parser.add_argument("--train-paired", action="store_true", help="Generate paired faithful/deceptive train rows")
    parser.add_argument("--strict-json-prompt", action="store_true", help="Bake STRICT_JSON_SUFFIX into train prompts")
    parser.add_argument("--skip-test", action="store_true", help="Only build train split; check leakage vs frozen test")
    parser.add_argument(
        "--reference-test-jsonl",
        type=Path,
        default=PROJECT_ROOT / "data" / "full" / "test_frozen.jsonl",
        help="Frozen test JSONL used for leakage check when --skip-test is set",
    )
    parser.add_argument(
        "--allow-small",
        action="store_true",
        help=f"Allow train_count below the {MIN_TRAIN_ROWS}-row multimodal floor",
    )
    args = parser.parse_args(argv)

    effective_train_rows = args.train_count * 2 if args.train_paired else args.train_count
    if effective_train_rows < MIN_TRAIN_ROWS and not args.allow_small:
        print(
            f"ERROR: effective train rows={effective_train_rows} is below the {MIN_TRAIN_ROWS}-row "
            "multimodal SFT floor. Pass --allow-small for smoke tests only."
        )
        return 2

    summary = build_full_splits(
        args.out,
        train_count=args.train_count,
        test_pairs=args.test_pairs,
        seed_offset=args.seed_offset,
        test_seed_offset=args.test_seed_offset,
        force=args.force,
        train_paired=args.train_paired,
        strict_json_prompt=args.strict_json_prompt,
        skip_test=args.skip_test,
        reference_test_jsonl=args.reference_test_jsonl if args.skip_test else None,
    )
    print("SPLITS_READY:", json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
