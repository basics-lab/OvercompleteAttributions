"""Run exact exhaustive OMP (n=16, d=5, k_max=100) across cached truth tables.

Usage:
    .venv/bin/python scripts/run_omp.py --output-mode prob
    .venv/bin/python scripts/run_omp.py --output-mode logit
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dictionaries import LogicalDictionary, STANDARD_DICTIONARIES
from src.omp import run_omp, sequential_delta_r2_shares
from src.tasks import TASK_ORDER

TT_ROOT = ROOT / "artifacts" / "truth_tables"
RES_ROOT = ROOT / "artifacts" / "results"


def _run_one_task(args_tuple):
    task_name, output_mode, n_instances, d_max, k_max = args_tuple
    t0 = time.time()
    tdir = TT_ROOT / task_name
    dic = LogicalDictionary(n=16, d_max=d_max)

    # Load cached truth tables (fallback to 'score' for similarity tasks like CLIP)
    ys = []
    for i in range(n_instances):
        p = tdir / f"instance_{i:03d}_{output_mode}.npy"
        if not p.exists():
            p = tdir / f"instance_{i:03d}_score.npy"
        if not p.exists():
            raise FileNotFoundError(f"Missing cached truth table for {task_name} instance {i:03d}")
        ys.append(np.load(p))

    r2_by_dict = {}
    aox_gates = []
    aox_masks = np.zeros((n_instances, k_max), dtype=np.uint32)
    aox_degs = np.zeros((n_instances, k_max), dtype=np.int32)
    aox_dr2 = np.zeros((n_instances, k_max), dtype=np.float64)

    for d_name, fams in STANDARD_DICTIONARIES.items():
        r2_mat = np.zeros((n_instances, k_max), dtype=np.float64)
        for i in range(n_instances):
            res = run_omp(ys[i], fams, dictionary=dic, k_max=k_max)
            r2_mat[i] = res.r2
            if d_name == "AND+OR+XOR":
                aox_gates.append(res.gates)
                aox_masks[i] = res.masks
                aox_degs[i] = res.degrees
                aox_dr2[i] = res.delta_r2
        r2_by_dict[d_name] = r2_mat

    print(f"[run_omp] Finished {task_name} ({output_mode}, {n_instances} inst) in {time.time() - t0:.1f}s", flush=True)
    return task_name, r2_by_dict, np.array(aox_gates), aox_masks, aox_degs, aox_dr2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default="all", help="Comma-separated task names or 'all'")
    parser.add_argument("--output-mode", choices=["prob", "logit"], default="prob")
    parser.add_argument("--n-instances", type=int, default=20)
    parser.add_argument("--d-max", type=int, default=5)
    parser.add_argument("--k-max", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    requested = TASK_ORDER if args.tasks.strip().lower() == "all" else [t.strip() for t in args.tasks.split(",")]
    last_i = args.n_instances - 1
    available = [
        t for t in requested
        if (TT_ROOT / t / f"instance_{last_i:03d}_{args.output_mode}.npy").exists()
        or (TT_ROOT / t / f"instance_{last_i:03d}_score.npy").exists()
    ]
    if not available:
        raise RuntimeError(f"No cached tasks with {args.n_instances} instances found under {TT_ROOT}.")

    RES_ROOT.mkdir(parents=True, exist_ok=True)
    jobs = [(t, args.output_mode, args.n_instances, args.d_max, args.k_max) for t in available]

    save_dict = {}
    summary_rows = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
        for t_name, r2_by_dict, gates, masks, degs, dr2 in ex.map(_run_one_task, jobs):
            for d_name, mat in r2_by_dict.items():
                save_dict[f"r2__{t_name}__{d_name}"] = mat
            save_dict[f"aox_gates__{t_name}"] = gates
            save_dict[f"aox_masks__{t_name}"] = masks
            save_dict[f"aox_degs__{t_name}"] = degs
            save_dict[f"aox_dr2__{t_name}"] = dr2

            shares = sequential_delta_r2_shares(gates, dr2, r2_by_dict["AND+OR+XOR"][:, 24], k=25)
            row = {
                "task": t_name,
                "r2_k16": {d: float(r2_by_dict[d][:, 15].mean()) for d in STANDARD_DICTIONARIES},
                "delta_r2_share_k25_mean": {
                    g: float(shares[:, i].mean()) for i, g in enumerate(["LIN", "AND", "OR", "XOR"])
                },
            }
            summary_rows.append(row)

    out_npz = RES_ROOT / f"omp_{args.output_mode}.npz"
    out_json = RES_ROOT / f"omp_{args.output_mode}_summary.json"
    np.savez_compressed(out_npz, **save_dict)
    out_json.write_text(json.dumps(summary_rows, indent=2))
    print(f"\nSaved results to {out_npz} and {out_json}\n")

    print(f"=== Mean R^2 at k=16 ({args.output_mode}) ===")
    print(f"{'Task':<22} {'Linear':>7} {'XOR':>7} {'AND':>7} {'OR':>7} {'AND+OR':>7} {'AND+OR+XOR':>10}")
    for row in summary_rows:
        r = row["r2_k16"]
        print(
            f"{row['task']:<22} {r['Linear']:7.4f} {r['XOR']:7.4f} {r['AND']:7.4f} "
            f"{r['OR']:7.4f} {r['AND+OR']:7.4f} {r['AND+OR+XOR']:10.4f}"
        )


if __name__ == "__main__":
    main()
