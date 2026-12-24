#!/usr/bin/env python3
"""Summarize RoboCasa365 50-task evaluation results from episodes.jsonl.

Computes Overall, Atomic-Seen (18), Composite-Seen (16), and Composite-Unseen (16)
success rates (both task-macro mean and episode totals) for one or more seed runs.

Usage:
  python3 -B scripts/summarize_results.py ./eval_outputs/seed7
  python3 -B scripts/summarize_results.py ./eval_outputs/seed7 --json ./eval_outputs/summary.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

GROUPS = ("atomic_seen", "composite_seen", "composite_unseen")
GROUP_LABELS = {
    "atomic_seen": "Atomic-Seen",
    "composite_seen": "Composite-Seen",
    "composite_unseen": "Composite-Unseen",
}


def load_registry(path: Path) -> dict[str, str]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    return {item["task"]: item["group"] for item in doc["tasks"]}


def load_episodes(target: Path) -> list[dict]:
    ep_file = target / "episodes.jsonl" if target.is_dir() else target
    if not ep_file.is_file():
        raise FileNotFoundError(f"Missing episodes.jsonl: {ep_file}")
    records = []
    for line in ep_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def summarize_one(records: list[dict], task_to_group: dict[str, str]) -> dict:
    per_task: dict[str, dict[str, int]] = defaultdict(lambda: {"successes": 0, "trials": 0, "errors": 0})
    for rec in records:
        task = rec["task"]
        per_task[task]["trials"] += 1
        if rec.get("success") is True:
            per_task[task]["successes"] += 1
        if "episode_error" in rec:
            per_task[task]["errors"] += 1

    group_rates: dict[str, list[float]] = {g: [] for g in GROUPS}
    task_summary = {}
    for task, stats in sorted(per_task.items()):
        rate = stats["successes"] / stats["trials"] if stats["trials"] else 0.0
        grp = task_to_group.get(task, "unknown")
        task_summary[task] = {
            "group": grp,
            "successes": stats["successes"],
            "trials": stats["trials"],
            "errors": stats["errors"],
            "success_rate": rate,
        }
        if grp in group_rates:
            group_rates[grp].append(rate)

    all_rates = [v["success_rate"] for v in task_summary.values()]
    total_succ = sum(v["successes"] for v in task_summary.values())
    total_trials = sum(v["trials"] for v in task_summary.values())
    total_errors = sum(v["errors"] for v in task_summary.values())

    return {
        "tasks_evaluated": len(task_summary),
        "episodes": total_trials,
        "successes": total_succ,
        "errors": total_errors,
        "overall_success_rate": (sum(all_rates) / len(all_rates)) if all_rates else 0.0,
        "groups": {
            g: {
                "tasks": len(group_rates[g]),
                "success_rate": (sum(group_rates[g]) / len(group_rates[g])) if group_rates[g] else None,
            }
            for g in GROUPS
        },
        "per_task": task_summary,
    }


def fmt_pct(val: float | None) -> str:
    return "N/A" if val is None else f"{val * 100:.2f}%"


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Summarize RoboCasa365 evaluation results.")
    parser.add_argument("inputs", nargs="+", type=Path, help="Output dir(s) or episodes.jsonl path(s)")
    parser.add_argument(
        "--registry",
        type=Path,
        default=repo_root / "eval_configs/task_registry.json",
        help="Path to 50-task registry JSON",
    )
    parser.add_argument("--json", dest="json_out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    task_to_group = load_registry(args.registry)
    runs = {}
    for inp in args.inputs:
        label = inp.parent.name if inp.is_file() else inp.name
        runs[label] = summarize_one(load_episodes(inp), task_to_group)

    header = f"{'Run':<20} {'Episodes':>10} {'Err':>5} {'Overall':>10} {'Atomic-S':>10} {'Comp-S':>10} {'Comp-U':>10}"
    print(header)
    print("-" * len(header))
    for label, res in runs.items():
        g = res["groups"]
        print(
            f"{label:<20} {res['episodes']:>10d} {res['errors']:>5d} "
            f"{fmt_pct(res['overall_success_rate']):>10} "
            f"{fmt_pct(g['atomic_seen']['success_rate']):>10} "
            f"{fmt_pct(g['composite_seen']['success_rate']):>10} "
            f"{fmt_pct(g['composite_unseen']['success_rate']):>10}"
        )

    aggregate = None
    if len(runs) > 1:
        mean_overall = sum(r["overall_success_rate"] for r in runs.values()) / len(runs)
        mean_groups = {}
        for g in GROUPS:
            vals = [r["groups"][g]["success_rate"] for r in runs.values() if r["groups"][g]["success_rate"] is not None]
            mean_groups[g] = (sum(vals) / len(vals)) if vals else None
        print("-" * len(header))
        print(
            f"{'MEAN':<20} {sum(r['episodes'] for r in runs.values()):>10d} "
            f"{sum(r['errors'] for r in runs.values()):>5d} "
            f"{fmt_pct(mean_overall):>10} "
            f"{fmt_pct(mean_groups['atomic_seen']):>10} "
            f"{fmt_pct(mean_groups['composite_seen']):>10} "
            f"{fmt_pct(mean_groups['composite_unseen']):>10}"
        )
        aggregate = {"overall_success_rate": mean_overall, "groups": mean_groups}

    if args.json_out is not None:
        payload = {"runs": runs, **({"mean": aggregate} if aggregate is not None else {})}
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON summary to {args.json_out}")


if __name__ == "__main__":
    main()
