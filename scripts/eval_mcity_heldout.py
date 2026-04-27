#!/usr/bin/env python3
"""
Run closed-loop mcity evaluation for held-out generated routes and manual routes,
for both the baseline pretrained checkpoint and the finetuned checkpoint, then
print a side-by-side comparison.

This is a thin wrapper around `eval_multi_local.run_all_jobs` that parameterises
the configs it builds. Usage:

    python scripts/eval_mcity_heldout.py \
        --baseline-ckpt /scratch/.../simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt \
        --finetuned-ckpt /home/.../outputs/simlingo_mcity_driving/checkpoints/epoch=XX.ckpt/pytorch_model.pt \
        --heldout-routes data/simlingo/mcity/McityMap/routes_validation \
        --manual-routes leaderboard/data/mcity_split \
        --num-gpus 4

Results are written under `eval_results/MCity_HeldOut/<tag>/<benchmark>/<seed>/res/*.json`.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CARLA_ROOT = os.environ.get(
    "CARLA_ROOT", "/scratch/mcity_project_root/mcity_project/aryamanr/carla"
)
DEFAULT_AGENT_FILE = str(REPO_ROOT / "team_code" / "agent_simlingo.py")

sys.path.insert(0, str(REPO_ROOT))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ckpt", required=True,
                        help="Path to the pretrained baseline checkpoint (.pt).")
    parser.add_argument("--finetuned-ckpt", required=True,
                        help="Path to the fine-tuned checkpoint (.pt or pytorch_model.pt).")
    parser.add_argument("--heldout-routes",
                        default=str(REPO_ROOT / "data/simlingo/mcity/McityMap/routes_validation"),
                        help="Directory with auto-generated held-out mcity route XMLs.")
    parser.add_argument("--manual-routes",
                        default=str(REPO_ROOT / "leaderboard/data/mcity_split"),
                        help="Directory with the user's manual mcity evaluation XMLs.")
    parser.add_argument("--out-root", default=str(REPO_ROOT / "eval_results" / "MCity_HeldOut"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--tries", type=int, default=2)
    parser.add_argument("--num-gpus", type=int, default=2)
    parser.add_argument("--carla-root", default=DEFAULT_CARLA_ROOT)
    parser.add_argument("--agent-file", default=DEFAULT_AGENT_FILE)
    parser.add_argument("--no-checkpoint", action="store_true",
                        help="Rerun all routes even if results already exist.")
    parser.add_argument("--skip-eval", action="store_true",
                        help="Skip running the evaluator; just aggregate any existing result files.")
    return parser.parse_args()


def build_configs(args):
    tagged_ckpts = [("baseline", args.baseline_ckpt), ("finetuned", args.finetuned_ckpt)]
    route_sets = [
        ("heldout_generated", args.heldout_routes),
        ("manual", args.manual_routes),
    ]

    configs = []
    for ckpt_tag, ckpt_path in tagged_ckpts:
        for route_tag, route_path in route_sets:
            if not os.path.isdir(route_path):
                print(f"[skip] Route path missing: {route_path}")
                continue
            if not os.path.exists(ckpt_path):
                raise FileNotFoundError(f"Checkpoint does not exist: {ckpt_path}")

            configs.append({
                "agent": f"simlingo_{ckpt_tag}",
                "checkpoint": ckpt_path,
                "benchmark": route_tag,
                "route_path": route_path,
                "seeds": args.seeds,
                "tries": args.tries,
                "out_root": args.out_root,
                "carla_root": args.carla_root,
                "repo_root": str(REPO_ROOT),
                "agent_file": args.agent_file,
            })
    return configs


def aggregate_results(configs):
    """Walk each config's res/ dir and compute mean score_composed, score_route, penalty."""
    summary = []
    for cfg in configs:
        for seed in cfg["seeds"]:
            res_dir = Path(cfg["out_root"]) / cfg["agent"] / cfg["benchmark"] / str(seed) / "res"
            records = []
            for res_file in sorted(res_dir.glob("*_res.json")):
                try:
                    with open(res_file, "r", encoding="utf-8") as f:
                        data = json.load(f)
                except Exception:
                    continue

                rec_list = data.get("_checkpoint", {}).get("records", [])
                if not rec_list:
                    continue
                rec = rec_list[0]
                scores = rec.get("scores", {})
                records.append({
                    "route_id": res_file.stem.replace("_res", ""),
                    "status": rec.get("status", ""),
                    "score_composed": scores.get("score_composed"),
                    "score_route": scores.get("score_route"),
                    "score_penalty": scores.get("score_penalty"),
                    "num_infractions": rec.get("num_infractions"),
                })

            if not records:
                summary.append({
                    "agent": cfg["agent"], "benchmark": cfg["benchmark"], "seed": seed,
                    "routes_evaluated": 0,
                })
                continue

            def _mean(key):
                vals = [r[key] for r in records if isinstance(r.get(key), (int, float))]
                return sum(vals) / len(vals) if vals else None

            summary.append({
                "agent": cfg["agent"],
                "benchmark": cfg["benchmark"],
                "seed": seed,
                "routes_evaluated": len(records),
                "mean_score_composed": _mean("score_composed"),
                "mean_score_route": _mean("score_route"),
                "mean_score_penalty": _mean("score_penalty"),
                "mean_num_infractions": _mean("num_infractions"),
            })

    return summary


def print_table(summary):
    """Compact comparison table grouped by benchmark."""
    if not summary:
        print("No eval results to aggregate.")
        return

    headers = ["agent", "benchmark", "seed", "n", "score_comp", "score_route", "penalty", "infr"]
    print("")
    print(" | ".join(f"{h:>12}" for h in headers))
    print("-" * (len(headers) * 15))
    for row in sorted(summary, key=lambda r: (r["benchmark"], r["agent"], r["seed"])):
        cells = [
            row["agent"],
            row["benchmark"],
            str(row["seed"]),
            str(row.get("routes_evaluated", 0)),
            f"{row.get('mean_score_composed', float('nan')):.2f}" if row.get("mean_score_composed") is not None else "-",
            f"{row.get('mean_score_route', float('nan')):.2f}" if row.get("mean_score_route") is not None else "-",
            f"{row.get('mean_score_penalty', float('nan')):.3f}" if row.get("mean_score_penalty") is not None else "-",
            f"{row.get('mean_num_infractions', float('nan')):.1f}" if row.get("mean_num_infractions") is not None else "-",
        ]
        print(" | ".join(f"{c:>12}" for c in cells))


def main():
    args = parse_args()
    configs = build_configs(args)
    if not configs:
        print("No configs built; check route/checkpoint paths.")
        return

    if not args.skip_eval:
        from eval_multi_local import run_all_jobs
        run_all_jobs(configs, checkpoint=not args.no_checkpoint, num_gpus=args.num_gpus)

    summary = aggregate_results(configs)

    out_dir = Path(args.out_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_file = out_dir / "comparison_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print_table(summary)
    print(f"\nSummary JSON written to: {summary_file}")


if __name__ == "__main__":
    main()
