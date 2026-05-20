#!/usr/bin/env python3
import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List


REPO_ROOT = Path(__file__).resolve().parents[1]
SEED_PAT = re.compile(r"_seed(\d+)$")


def _mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def _std(values: List[float]) -> float:
    if len(values) <= 1:
        return 0.0
    mu = _mean(values)
    return math.sqrt(sum((x - mu) ** 2 for x in values) / (len(values) - 1))


def _group_key(run_tag: str) -> str:
    return SEED_PAT.sub("", run_tag)


def _parse_seed(run_tag: str) -> str:
    match = SEED_PAT.search(run_tag)
    return match.group(1) if match else ""


def _read_rows(logs_root: Path, contains: str) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for path in sorted(logs_root.glob("**/test_best_*.json")):
        if contains and contains not in str(path):
            continue
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        run_tag = str(obj.get("run_tag", path.parent.name))
        rows.append(
            {
                "group": _group_key(run_tag),
                "run_tag": run_tag,
                "seed": _parse_seed(run_tag),
                "metric": obj.get("metric", ""),
                "hit1": float(obj.get("hit1", "nan")),
                "f1": float(obj.get("f1", "nan")),
                "precision": float(obj.get("precision", "nan")),
                "recall": float(obj.get("recall", "nan")),
                "skip": float(obj.get("skip", "nan")),
                "path": str(path),
            }
        )
    return rows


def _write_summary(rows: List[Dict[str, object]], out_csv: Path) -> None:
    grouped: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["group"])].append(row)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "group",
                "n",
                "seeds",
                "hit1_mean",
                "hit1_std",
                "f1_mean",
                "f1_std",
                "precision_mean",
                "precision_std",
                "recall_mean",
                "recall_std",
            ],
        )
        writer.writeheader()
        for group, group_rows in sorted(grouped.items()):
            seeds = ",".join(str(row["seed"]) for row in group_rows if str(row["seed"]))
            metrics = {
                key: [float(row[key]) for row in group_rows]
                for key in ["hit1", "f1", "precision", "recall"]
            }
            writer.writerow(
                {
                    "group": group,
                    "n": len(group_rows),
                    "seeds": seeds,
                    "hit1_mean": f"{_mean(metrics['hit1']):.6f}",
                    "hit1_std": f"{_std(metrics['hit1']):.6f}",
                    "f1_mean": f"{_mean(metrics['f1']):.6f}",
                    "f1_std": f"{_std(metrics['f1']):.6f}",
                    "precision_mean": f"{_mean(metrics['precision']):.6f}",
                    "precision_std": f"{_std(metrics['precision']):.6f}",
                    "recall_mean": f"{_mean(metrics['recall']):.6f}",
                    "recall_std": f"{_std(metrics['recall']):.6f}",
                }
            )


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize multi-seed suite test-best JSON outputs.")
    ap.add_argument("--logs-root", default=str(REPO_ROOT / "logs" / "r6i5"))
    ap.add_argument("--contains", default="", help="Optional substring filter, e.g. p50x50.")
    ap.add_argument("--out-csv", default=str(REPO_ROOT / "paper" / "results" / "multiseed_summary.csv"))
    args = ap.parse_args()

    rows = _read_rows(Path(args.logs_root), str(args.contains))
    if not rows:
        raise SystemExit(f"No test_best JSON files found under {args.logs_root!r}.")
    out_csv = Path(args.out_csv)
    _write_summary(rows, out_csv)
    print(f"[summary] rows={len(rows)} groups={len(set(row['group'] for row in rows))} out={out_csv}")


if __name__ == "__main__":
    main()
