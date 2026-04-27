#!/usr/bin/env python3
"""
Clean up a mcity PDM-Lite collection dataset and verify its layout against
the Simlingo training-time glob.

What this does:
  1) Walk the dataset under `database/<dataset>/` and apply the same failure
     criteria as `dataset_generation/delete_infraction_routes.py`
     (missing results.json.gz, failed status, or imperfect score with
     non-minspeed infractions).
  2) Optionally delete or rename failed route folders (default: dry-run).
  3) Verify that surviving route folders are matched by the exact Simlingo
     training glob `<data_path>/data/simlingo/*/*/*/Town*` used in
     `simlingo_training/dataloader/dataset_base.py`.
  4) Print route counts split by `routes_training` and `routes_validation`.

Typical usage:

    # Dry run on the most recent pilot dataset:
    python scripts/cleanup_mcity_dataset.py \
        --dataset-dir database/simlingo_mcity_pilot_2026_04_17

    # Actually delete failed runs:
    python scripts/cleanup_mcity_dataset.py \
        --dataset-dir database/simlingo_mcity_pilot_2026_04_17 \
        --delete

By design this does NOT delete runs with only infractions (only outright
failures), matching the plan's "keep infraction routes for now" guardrail.
"""

import argparse
import glob
import gzip
import json
import math
import os
import shutil
from pathlib import Path


FAILED_STATUSES = {
    "Failed - Agent couldn't be set up",
    "Failed",
    "Failed - Simulation crashed",
    "Failed - Agent crashed",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        required=True,
        help="Dataset directory to clean, e.g. database/simlingo_mcity_pilot_2026_04_17",
    )
    parser.add_argument(
        "--delete",
        action="store_true",
        help="Actually delete failed route folders (default: dry-run).",
    )
    parser.add_argument(
        "--rename-prefix",
        default="",
        help="If set (e.g. FAILED_), rename failed folders with this prefix instead of deleting.",
    )
    parser.add_argument(
        "--drop-infractions",
        action="store_true",
        help="Also drop runs with any infractions (not recommended on mcity).",
    )
    return parser.parse_args()


def route_status(run_dir):
    """Return (is_failed, reason, results_or_None)."""
    results_file = os.path.join(run_dir, "results.json.gz")
    if not os.path.exists(results_file):
        return True, "no_results.json.gz", None

    try:
        with gzip.open(results_file, "rt") as fin:
            data = json.load(fin)
    except Exception as e:
        return True, f"results_load_error:{e}", None

    status = data.get("status", "")
    if status in FAILED_STATUSES:
        return True, f"status:{status}", data

    scores = data.get("scores", {})
    score_composed = scores.get("score_composed", 0.0)
    if score_composed < 100.0:
        cond1 = math.isclose(scores.get("score_route", 0.0), 100.0)
        infractions = data.get("infractions", {})
        min_speed_count = len(infractions.get("min_speed_infractions", []))
        total_infractions = data.get("num_infractions", 0)
        cond2 = total_infractions == min_speed_count
        if not (cond1 and cond2):
            return True, f"imperfect_score:{score_composed:.2f}", data

    return False, "ok", data


def main():
    args = parse_args()

    dataset_dir = Path(args.dataset_dir).resolve()
    if not dataset_dir.exists():
        raise FileNotFoundError(f"--dataset-dir does not exist: {dataset_dir}")

    # Glob from both perspectives:
    # - The exact glob used by dataset_base.py at training time:
    training_glob = str(dataset_dir / "data/simlingo/*/*/*/Town*")
    training_matches = sorted(glob.glob(training_glob))

    # - A permissive glob to find all run dirs produced by collection (in case
    #   some live outside the training glob and need to be cleaned anyway).
    all_runs_glob = str(dataset_dir / "data/**/*Town*")
    all_run_dirs = sorted({p for p in glob.glob(all_runs_glob, recursive=True)
                           if os.path.isdir(p)})

    print(f"Dataset dir: {dataset_dir}")
    print(f"Runs matched by training glob ({training_glob}): {len(training_matches)}")
    print(f"Runs found by permissive glob ({all_runs_glob}): {len(all_run_dirs)}")

    if not all_run_dirs:
        print("No runs to inspect. Exiting.")
        return

    fail_buckets = {}
    to_act_on = []
    kept = 0
    for run_dir in all_run_dirs:
        is_failed, reason, data = route_status(run_dir)
        if is_failed:
            fail_buckets[reason.split(":", 1)[0]] = fail_buckets.get(
                reason.split(":", 1)[0], 0
            ) + 1
            to_act_on.append((run_dir, reason))
            continue

        if args.drop_infractions and data is not None:
            num_infractions = data.get("num_infractions", 0)
            if num_infractions > 0:
                fail_buckets["has_infractions"] = fail_buckets.get("has_infractions", 0) + 1
                to_act_on.append((run_dir, f"infractions:{num_infractions}"))
                continue

        kept += 1

    print("")
    print(f"Kept: {kept}")
    print(f"To act on (failed): {len(to_act_on)}")
    for reason, count in sorted(fail_buckets.items(), key=lambda kv: -kv[1]):
        print(f"  {reason}: {count}")

    dry_run = not (args.delete or args.rename_prefix)
    if dry_run:
        print("\nDry run; pass --delete or --rename-prefix=FAILED_ to act.")
    else:
        for run_dir, reason in to_act_on:
            p = Path(run_dir)
            if args.delete:
                print(f"[delete] {p} ({reason})")
                shutil.rmtree(p, ignore_errors=True)
            elif args.rename_prefix and not p.name.startswith(args.rename_prefix):
                new_name = p.with_name(args.rename_prefix + p.name)
                print(f"[rename] {p} -> {new_name.name} ({reason})")
                p.rename(new_name)

    # Re-verify training glob after optional cleanup.
    training_matches = sorted(glob.glob(training_glob))
    print("")
    print(f"Post-cleanup runs under training glob: {len(training_matches)}")

    split_counts = {"routes_training": 0, "routes_validation": 0, "other": 0}
    for match in training_matches:
        if "routes_training" in match:
            split_counts["routes_training"] += 1
        elif "routes_validation" in match:
            split_counts["routes_validation"] += 1
        else:
            split_counts["other"] += 1

    print("Split breakdown:")
    for k, v in split_counts.items():
        print(f"  {k}: {v}")

    if split_counts["other"] > 0:
        print(
            "\nWARNING: some runs don't have `routes_training`/`routes_validation` in "
            "their path. dataset_base.py filters on these substrings; those runs will "
            "be ignored during training."
        )


if __name__ == "__main__":
    main()
