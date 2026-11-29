"""Generate and cache exact 2^16 truth tables (both prob and logit) for all 8 tasks.

Usage:
    .venv/bin/python scripts/generate_truth_tables.py --tasks all --n-instances 20
    .venv/bin/python scripts/generate_truth_tables.py --tasks breast_cancer_tabpfn --n-instances 1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.tasks import TASK_ORDER, build_task
from src.truth_table import get_device, make_truth_table

OUT_ROOT = ROOT / "artifacts" / "truth_tables"


def cache_task(task_name: str, n_instances: int, device: str, seed: int, force: bool) -> None:
    out_dir = OUT_ROOT / task_name
    out_dir.mkdir(parents=True, exist_ok=True)
    inputs = make_truth_table(16)

    print(f"\n{'=' * 64}\nTask: {task_name} | n_instances={n_instances} | device={device}\n{'=' * 64}")
    t_load = time.time()
    task = build_task(task_name, n_instances=n_instances, seed=seed, device=device)
    task.load()
    print(f"[{task_name}] Loaded {len(task.instances)} instances in {time.time() - t_load:.1f}s")

    meta_records = []
    for idx, inst in enumerate(task.instances):
        # Check whether already cached
        expected_keys = ["score"] if task.primary_output == "score" else ["prob", "logit"]
        paths = {k: out_dir / f"instance_{idx:03d}_{k}.npy" for k in expected_keys}
        if not force and all(p.exists() for p in paths.values()):
            vals = {k: np.load(p) for k, p in paths.items()}
            primary = vals[task.primary_output]
            print(
                f"  [skip {idx:02d}/{len(task.instances)-1:02d}] {inst.name} "
                f"(f0={primary[0]:.3f}, f1={primary[-1]:.3f}, std={primary.std():.3f})"
            )
            meta_records.append(
                {
                    "idx": idx,
                    "name": inst.name,
                    "metadata": inst.metadata,
                    "f0": float(primary[0]),
                    "f1": float(primary[-1]),
                    "mean": float(primary.mean()),
                    "std": float(primary.std()),
                }
            )
            continue

        t0 = time.time()
        outputs = inst.evaluate_fn(inputs)
        elapsed = time.time() - t0
        for k, arr in outputs.items():
            arr = np.asarray(arr, dtype=np.float32)
            assert arr.shape == (65536,), f"Expected (65536,), got {arr.shape}"
            assert np.all(np.isfinite(arr)), f"Non-finite values in {inst.name} ({k})"
            np.save(out_dir / f"instance_{idx:03d}_{k}.npy", arr)

        primary = outputs[task.primary_output]
        rem = (len(task.instances) - idx - 1) * elapsed
        print(
            f"  [done {idx:02d}/{len(task.instances)-1:02d}] {inst.name} in {elapsed:.1f}s | "
            f"f(0)={primary[0]:.3f}, f(1)={primary[-1]:.3f}, std={primary.std():.3f} "
            f"[est. rem: {rem / 60:.1f} min]",
            flush=True,
        )
        meta_records.append(
            {
                "idx": idx,
                "name": inst.name,
                "metadata": inst.metadata,
                "elapsed_s": round(elapsed, 2),
                "outputs": list(outputs.keys()),
                "f0": float(primary[0]),
                "f1": float(primary[-1]),
                "mean": float(primary.mean()),
                "std": float(primary.std()),
            }
        )

    summary = {
        "task": task.name,
        "display_name": task.display_name,
        "modality": task.modality,
        "model_name": task.model_name,
        "elements_desc": task.elements_desc,
        "primary_output": task.primary_output,
        "bit_order": "lsb_first",
        "seed": seed,
        "n_instances": len(meta_records),
        "instances": meta_records,
    }
    (out_dir / "metadata.json").write_text(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default="all", help="Comma-separated task names or 'all'")
    parser.add_argument("--n-instances", type=int, default=20)
    parser.add_argument("--device", default=None, help="'cuda', 'mps', or 'cpu' (auto if omitted)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    device = get_device(args.device)
    requested = TASK_ORDER if args.tasks.strip().lower() == "all" else [t.strip() for t in args.tasks.split(",")]
    for t in requested:
        if t not in TASK_ORDER:
            parser.error(f"Unknown task {t!r}; valid: {TASK_ORDER}")

    for t in requested:
        cache_task(t, n_instances=args.n_instances, device=device, seed=args.seed, force=args.force)


if __name__ == "__main__":
    main()
