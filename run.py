"""Run CPU-only CAD versus photo presence inspection."""

import argparse
import json
import logging
from pathlib import Path
import re

import cv2
import numpy as np
import yaml

from partcheck.io_utils import discover
from partcheck.pipeline import auto_reference, inspect_photo, load_bundle

LOG = logging.getLogger("partcheck")


def slug(value: str) -> str:
    """Use safe, readable names for per-image output folders."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._") or "case"


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and process a batch, isolating case and photo failures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="input root, scanned recursively")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--reference", type=Path, help="known-good photo of the same view")
    parser.add_argument("--no-auto-reference", action="store_true", help="disable same-case test variant references")
    parser.add_argument("--debug", action="store_true", help="log detailed registration diagnostics")
    parser.add_argument("--use-dino", action="store_true", help="reserved optional cue, falls back to the CPU baseline")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO, format="%(levelname)s %(message)s")
    data, out = args.data.resolve(), args.out.resolve()
    if data.is_relative_to(out):
        parser.error("--out must differ from and cannot contain --data")
    if args.reference and not args.reference.is_file():
        parser.error("--reference must be an existing image")
    if args.reference and args.reference.resolve().is_relative_to(out):
        parser.error("--reference must be outside --out")
    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        cases = discover(data, exclude=out)
        if not cases:
            raise ValueError(f"no candidate cases found under {data}")
        thresholds = config["decision"]
        if not 0 <= thresholds["low"] < thresholds["high"] <= 1:
            raise ValueError("config needs 0 <= decision.low < decision.high <= 1")
        cv2.setRNGSeed(config["seed"])
        cv2.setNumThreads(1)
        np.random.seed(config["seed"])
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        LOG.error("%s", exc)
        return 2
    if args.use_dino:
        LOG.warning("DINO embeddings are unavailable in this build. Using the CPU evidence cues.")
    out.mkdir(parents=True, exist_ok=True)
    successes = []
    failures = []
    used: set[str] = set()
    for case in cases:
        name = str(case.directory / case.key) if case.key else str(case.directory)
        try:
            bundle = load_bundle(case, config)
        except Exception as exc:
            LOG.error("Case %s: %s", name, exc, exc_info=args.debug)
            failures.append({"case": name, "error": str(exc)})
            continue
        for path in bundle.photos:
            stem = slug("__".join((name, path.stem)))
            target = stem
            index = 2
            while target in used:
                target = f"{stem}__{index}"
                index += 1
            used.add(target)
            try:
                reference = args.reference
                if reference is None and not args.no_auto_reference:
                    reference = auto_reference(path, bundle.photos)
                result = inspect_photo(bundle, path, out / target, target, config, reference)
                successes.append({k: result[k] for k in ("case", "photo", "counts", "flags", "elapsed_seconds")})
            except Exception as exc:
                LOG.error("Case %s photo %s: %s", name, path.name, exc, exc_info=args.debug)
                failures.append({"case": name, "photo": str(path), "error": str(exc)})
    (out / "batch.json").write_text(json.dumps({"completed": successes, "failed": failures},
                                              indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    LOG.info("Completed %d photo(s), %d failure(s)", len(successes), len(failures))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
