"""Evaluate reports against hand-reviewed stencil labels and optionally fit thresholds."""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np
import yaml

from partcheck.decide import decision

STATUSES = ("PRESENT", "ABSENT", "NOT_VERIFIABLE")


def _match(reports: Path, truth_file: Path) -> list[tuple[dict, dict, str]]:
    sections = {}
    for result in json.loads((reports / "batch.json").read_text())["completed"]:
        case = result["case"]
        report = json.loads((reports / case / f"report_{case}.json").read_text())
        sections[case] = report, {r["stencil_value"]: r for r in report["parts"]}
    rows = []
    seen = set()
    with truth_file.open(encoding="utf-8-sig", newline="") as file:
        for item in csv.DictReader(file):
            case = item["case"]
            stencil = int(item["stencil_value"])
            status = item["expected"].strip().upper()
            if status not in STATUSES or (case, stencil) in seen:
                raise ValueError(f"invalid or duplicate truth row for {case}/{stencil}")
            seen.add((case, stencil))
            report, parts = sections[case]
            rows.append((report, parts[stencil], status))
    if not rows:
        raise ValueError("ground truth has no rows")
    return rows


def _predict(report: dict, part: dict, config: dict | None) -> str:
    if config is None or part["score"] is None:
        return part["status"]
    low = "LOW_ALIGNMENT_CONFIDENCE" in report["flags"]
    return decision(part["cues"], low, config)[0]


def _metrics(rows: list[tuple[dict, dict, str]], config: dict | None) -> dict:
    matrix = defaultdict(Counter)
    per_case = defaultdict(Counter)
    for report, part, expected in rows:
        actual = _predict(report, part, config)
        matrix[expected][actual] += 1
        stat = per_case[report["case"]]
        stat["labeled"] += 1
        stat["correct"] += actual == expected
        stat["unresolved"] += actual == "NOT_VERIFIABLE" and expected != "NOT_VERIFIABLE"
    return {"labeled": len(rows),
            "correct": sum(c.get(k, 0) for k, c in matrix.items()),
            "confusion": {t: {p: matrix[t][p] for p in STATUSES} for t in STATUSES},
            "cases": {k: dict(v, accuracy=v["correct"]/v["labeled"]) for k, v in per_case.items()}}


def _fit(rows: list[tuple[dict, dict, str]], config: dict) -> dict:
    scored = [(a, b, c) for a, b, c in rows if b["score"] is not None and c in STATUSES[:2]]
    counts = Counter(status for _, _, status in scored)
    if not all(counts[status] for status in STATUSES[:2]):
        raise ValueError("calibration needs scored examples of present and absent parts")
    best = None
    for low, high in product(np.arange(0.10, 0.71, 0.025), np.arange(0.20, 0.91, 0.025)):
        if high - low < 0.08:
            continue
        candidate = dict(config, low=round(float(low), 3), high=round(float(high), 3))
        recalls = Counter()
        contradictions = 0
        for report, part, expected in scored:
            predicted = _predict(report, part, candidate)
            recalls[expected] += expected == predicted
            contradictions += predicted in STATUSES[:2] and expected != predicted
        balanced = sum(recalls[s]/counts[s] for s in STATUSES[:2]) / 2
        proximity = abs(low-config["low"]) + abs(high-config["high"])
        merit = (balanced, -contradictions, -proximity)
        if best is None or merit > best[0]:
            best = merit, candidate
    return best[1]


def main() -> None:
    """Fit from an explicit calibration split or evaluate existing reports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--fit", type=Path, help="save config fitted to these labeled calibration examples")
    args = parser.parse_args()
    try:
        rows = _match(args.reports, args.truth)
        if args.fit:
            if args.fit.resolve() in {args.config.resolve(), args.truth.resolve()}:
                raise ValueError("--fit must be a new path")
            config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
            config["decision"] = _fit(rows, config["decision"])
            with args.fit.open("x", encoding="utf-8") as file:
                yaml.safe_dump(config, file, sort_keys=False)
            result = _metrics(rows, config["decision"])
            result["split"] = "calibration_in_sample"
            result["thresholds"] = {k: config["decision"][k] for k in ("low", "high")}
        else:
            result = _metrics(rows, None)
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
