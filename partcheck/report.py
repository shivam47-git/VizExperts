"""Write structured reports with one JSON/CSV row per stencil."""

import csv
import json
from pathlib import Path


def write_report(directory: Path, case: str, payload: dict) -> None:
    """Write native JSON values and a flat CSV with individual evidence columns."""
    (directory / f"report_{case}.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    rows = []
    for part in payload["parts"]:
        row = dict(part)
        cues = row.pop("cues")
        row.update({f"cue_{key}": value for key, value in cues.items()})
        rows.append({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                     for key, value in row.items()})
    with (directory / f"report_{case}.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
