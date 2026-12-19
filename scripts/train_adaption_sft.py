"""Upload the full dataset and launch AutoScientist SFT on Qwen/Qwen3.5-4B."""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_full_splits import MIN_TRAIN_ROWS, build_full_splits  # noqa: E402
from chartlie_vlm.smoke_adaption import load_env_key  # noqa: E402

DEFAULT_MODEL = "Qwen/Qwen3.5-4B"
DEFAULT_COLUMN_MAPPING = {
    "prompt": "prompt",
    "completion": "completion",
    "context": ["image_url"],
}


def upload_training_dataset(client: Any, parquet_path: Path, name: str) -> str:
    """Upload a raw multimodal Parquet file and wait until it is trainable."""
    ds = client.datasets.upload_file(
        parquet_path,
        name=name,
        processing_mode="raw",
        column_mapping=DEFAULT_COLUMN_MAPPING,
    )
    dataset_id = ds.dataset_id
    print("UPLOAD_RAW_OK:", dataset_id)
    status = client.datasets.wait_for_completion(dataset_id, timeout=900.0)
    print("DATASET_STATUS:", status.status, "ROWS:", getattr(status, "row_count", None))
    if getattr(status, "status", None) != "succeeded":
        raise RuntimeError(f"Dataset {dataset_id} did not finish processing: {status}")
    return dataset_id


def launch_sft_run(
    client: Any,
    dataset_id: str,
    *,
    model: str,
    idempotency_key: str | None = None,
    max_iterations: float = 3.0,
    hyperparams: dict[str, Any] | None = None,
) -> Any:
    """Ask for recommended hyperparams, then start the AutoScientist SFT run."""
    rec = client.autoscientist.recommend_hyperparams(dataset_id=dataset_id, model=model)
    print("RECOMMEND_HYPERPARAMS_OK:", rec)
    kwargs: dict[str, Any] = {
        "dataset_id": dataset_id,
        "model": model,
        "training_method": "instruction",
        "data_format": "chat",
        "max_iterations": max_iterations,
    }
    if hyperparams:
        kwargs["hyperparams"] = hyperparams
        print("HYPERPARAM_OVERRIDES:", json.dumps(hyperparams))
    if idempotency_key:
        kwargs["idempotency_key"] = idempotency_key
    run = client.autoscientist.create(**kwargs)
    print("RUN_STARTED:", run.id, "MODEL:", run.model, "STATUS:", run.status)
    return run


def download_and_extract(client: Any, run_id: str, dest_dir: Path) -> Path:
    """Stream the best checkpoint archive (gzip or zstd) from Adaption and extract safely."""
    import io

    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    archive_path = dest_dir / f"{run_id}-best-checkpoint.tgz"
    with client.autoscientist.with_streaming_response.download(run_id) as response:
        archive_path.write_bytes(response.read())
    extract_dir = dest_dir / f"{run_id}-best"
    extract_dir.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(archive_path, "r:gz") as tf:
            try:
                tf.extractall(extract_dir, filter="data")
            except TypeError:  # Python < 3.12 has no filter argument
                tf.extractall(extract_dir)
    except tarfile.ReadError:
        raw = archive_path.read_bytes()
        try:
            from compression import zstd  # Python 3.14+

            tar_bytes = zstd.decompress(raw)
        except ImportError:
            import zstandard

            tar_bytes = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw)).read()
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as tf:
            try:
                tf.extractall(extract_dir, filter="data")
            except TypeError:
                tf.extractall(extract_dir)
    print("CHECKPOINT_EXTRACTED:", extract_dir)
    return extract_dir


def save_run_meta(run_meta: dict[str, Any], path: Path | None = None) -> Path:
    if path is None:
        path = PROJECT_ROOT / "artifacts" / "train_run.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    return path


def run_training(args: argparse.Namespace) -> int:
    key = load_env_key("ADAPTION_API_KEY")
    if not key:
        print(f"MISSING_KEY: Set ADAPTION_API_KEY in {PROJECT_ROOT / '.env'} or env (never commit secrets).")
        return 2

    out_dir = Path(args.out)
    train_parquet = out_dir / "train.parquet"
    if not args.dataset_id:
        if not train_parquet.exists() or args.rebuild_data:
            summary = build_full_splits(out_dir, force=args.rebuild_data)
            print("SPLITS_READY:", json.dumps(summary, indent=2))

        with (out_dir / "train.jsonl").open("r", encoding="utf-8") as fh:
            train_rows = sum(1 for line in fh if line.strip())
        if train_rows < MIN_TRAIN_ROWS and not args.allow_small:
            print(
                f"ERROR: train split has {train_rows} rows, below the {MIN_TRAIN_ROWS}-row "
                "multimodal SFT floor. Rebuild with --rebuild-data "
                "or pass --allow-small for smoke only."
            )
            return 2

    from adaption import Adaption

    client = Adaption(api_key=key)
    if args.dataset_id:
        dataset_id = args.dataset_id
        print("REUSING_DATASET_ID:", dataset_id)
    else:
        dataset_id = upload_training_dataset(client, train_parquet, args.dataset_name)

    hyperparams: dict[str, Any] = {}
    if args.n_epochs is not None:
        hyperparams["n_epochs"] = args.n_epochs
    if args.learning_rate is not None:
        hyperparams["learning_rate"] = args.learning_rate
    if args.lora_r is not None:
        hyperparams["lora_r"] = args.lora_r
    if args.lora_alpha is not None:
        hyperparams["lora_alpha"] = args.lora_alpha
    if args.lora_dropout is not None:
        hyperparams["lora_dropout"] = args.lora_dropout
    if args.warmup_ratio is not None:
        hyperparams["warmup_ratio"] = args.warmup_ratio

    run = launch_sft_run(
        client,
        dataset_id,
        model=args.model,
        idempotency_key=args.idempotency_key or None,
        max_iterations=args.max_iterations,
        hyperparams=hyperparams or None,
    )

    run_meta: dict[str, Any] = {
        "run_id": run.id,
        "dataset_id": dataset_id,
        "model": run.model,
        "status": run.status,
    }
    meta_out = Path(args.meta_path)
    meta_path = save_run_meta(run_meta, meta_out)
    print("RUN_META_SAVED:", meta_path)

    finished = client.autoscientist.wait_for_completion(run.id, timeout=args.timeout)
    run_meta.update(
        {
            "status": finished.status,
            "best_win_rate": finished.best_win_rate,
            "download_available": finished.download_available,
            "error": finished.error,
        }
    )
    save_run_meta(run_meta, meta_out)
    print(
        "RUN_FINISHED:",
        finished.status,
        "BEST_WIN_RATE:",
        finished.best_win_rate,
        "DOWNLOAD_AVAILABLE:",
        finished.download_available,
    )
    if finished.status != "succeeded":
        print("RUN_ERROR:", finished.error)
        return 3

    if finished.download_available:
        extract_dir = download_and_extract(client, run.id, Path(args.download_dir))
        run_meta["checkpoint_dir"] = str(extract_dir)
        save_run_meta(run_meta, meta_out)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Upload full ChartLie-VLM-4B dataset and launch Adaption AutoScientist SFT"
    )
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "full")
    parser.add_argument("--rebuild-data", action="store_true", help="Regenerate train/test splits first")
    parser.add_argument("--allow-small", action="store_true", help="Allow <1000 train rows (smoke only)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dataset-name", default="chartlie-vlm-train-raw-v1")
    parser.add_argument("--dataset-id", default="", help="Reuse an already-uploaded Adaption dataset ID")
    parser.add_argument("--max-iterations", type=float, default=3.0)
    parser.add_argument("--n-epochs", type=float, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--lora-r", type=float, default=None)
    parser.add_argument("--lora-alpha", type=float, default=None)
    parser.add_argument("--lora-dropout", type=float, default=None)
    parser.add_argument("--warmup-ratio", type=float, default=None)
    parser.add_argument("--idempotency-key", default="")
    parser.add_argument("--timeout", type=float, default=14_400.0, help="Max wait seconds (default 4h)")
    parser.add_argument("--download-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "checkpoints")
    parser.add_argument("--meta-path", type=Path, default=PROJECT_ROOT / "artifacts" / "train_run.json")
    args = parser.parse_args(argv)

    try:
        return run_training(args)
    except Exception as exc:  # noqa: BLE001
        print("TRAIN_ERR:", type(exc).__name__, exc)
        return 4


if __name__ == "__main__":
    sys.exit(main())
