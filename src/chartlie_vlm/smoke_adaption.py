"""20-minute Adaption multimodal upload & model check smoke script."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from chartlie_vlm.baseline import score_predictions, zero_llm_predict
from chartlie_vlm.generator import generate_dataset_bundle


DEFAULT_OUT = PROJECT_ROOT / "data"


def load_env_key(key_name: str = "ADAPTION_API_KEY") -> str:
    """Resolve key from env, project .env, or C:\\Goals\\.env without printing secrets."""
    val = os.environ.get(key_name, "").strip()
    if val:
        return val
    for env_path in (PROJECT_ROOT / ".env", Path(r"C:\Goals\.env")):
        if not env_path.exists():
            continue
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == key_name:
                cleaned = v.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned
    return ""


def run_local_smoke(out_dir: Path = DEFAULT_OUT / "smoke") -> None:
    """Generate 18 paired smoke images (36 rows) and score Zero-LLM baseline locally."""
    rows = generate_dataset_bundle(out_dir, split="smoke", count=18, seed_offset=90_000, paired=True)
    preds = [zero_llm_predict(r["image_bytes"], str(r["prompt"])) for r in rows]  # type: ignore[arg-type]
    report = score_predictions(rows, preds)
    print(f"SMOKE_ROWS: {len(rows)} -> {out_dir}")
    print("ZERO_LLM_SMOKE:", report)


def run_adaption_smoke(out_dir: Path = DEFAULT_OUT / "smoke") -> int:
    """Verify Adaption API connectivity, model roster, and multimodal upload readiness."""
    key = load_env_key("ADAPTION_API_KEY")
    if not key:
        print(f"MISSING_KEY: Set ADAPTION_API_KEY in {PROJECT_ROOT / '.env'} or env (never commit secrets).")
        return 2

    from adaption import Adaption

    client = Adaption(api_key=key)
    models = client.autoscientist.list_models()
    print("AUTOSCIENTIST_MODELS:", [(m.id, m.train_with_reasoning) for m in models.models])

    parquet_path = out_dir / "smoke.parquet"
    if not parquet_path.exists():
        run_local_smoke(out_dir)

    print("Uploading smoke parquet via datasets.upload_file (processing_mode=raw)...")
    try:
        ds = client.datasets.upload_file(
            parquet_path,
            name="chartlie-vlm-smoke-raw-v1",
            processing_mode="raw",
            column_mapping={
                "prompt": "prompt",
                "completion": "completion",
                "context": ["image_url"],
            },
        )
        did = ds.dataset_id
        print("UPLOAD_RAW_OK:", did)
        status = client.datasets.wait_for_completion(did, timeout=300.0)
        print("DATASET_STATUS:", status.status, "IMAGE_COLS:", getattr(status, "image_column_formats", None))
        rec = client.autoscientist.recommend_hyperparams(dataset_id=did, model="Qwen/Qwen3.5-4B")
        print("RECOMMEND_HYPERPARAMS_OK:", rec)
    except Exception as exc:
        print("MULTIMODAL_SMOKE_ERR:", type(exc).__name__, exc)
        return 3
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ChartLie-VLM-4B local + Adaption smoke verifier")
    parser.add_argument("--adaption", action="store_true", help="Test live upload against Adaption API")
    args = parser.parse_args(argv)
    run_local_smoke()
    if args.adaption:
        return run_adaption_smoke()
    return 0


if __name__ == "__main__":
    sys.exit(main())
