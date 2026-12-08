"""Process all photo variants for one CAD stencil bundle."""

from collections import Counter
from dataclasses import dataclass
import logging
from pathlib import Path
import re
import time

import cv2
import numpy as np

from .align import outline, register, warp_labels
from .decide import decision
from .evidence import describe, measure, reference_difference
from .io_utils import Case, clean_mask, geometry, image, read_parts
from .report import write_report
from .viz import STATUS, mask_debug, overlay, summary

LOG = logging.getLogger(__name__)
EDIT = re.compile(r"[_ .-]*testimage[_ .-]*\d*$", re.I)


@dataclass
class Bundle:
    cad: np.ndarray
    labels: np.ndarray
    rows: list[dict]
    audit: dict
    photos: list[Path]


def load_bundle(case: Case, config: dict) -> Bundle:
    """Decode inputs and audit label geometry before any photo registration."""
    cad_path, mask_path, parts_path, photos = case.inputs()
    cad = image(cad_path)
    parts, key = read_parts(parts_path, mask_path)
    raw = image(mask_path, cv2.IMREAD_UNCHANGED)
    labels, audit = clean_mask(raw, [p.stencil for p in parts],
                               mask_path.suffix.lower() in {".jpg", ".jpeg"}, config["mask"])
    if labels.shape != cad.shape[:2]:
        LOG.info("Resizing mask %s to CAD %s with nearest neighbors", labels.shape, cad.shape[:2])
        labels = cv2.resize(labels, cad.shape[:2][::-1], interpolation=cv2.INTER_NEAREST)
    audit.update({"mask_file": str(mask_path), "cad_file": str(cad_path), "parts_file": str(parts_path),
                  "json_mask_key": key, "source_shape": list(raw.shape),
                  "cad_shape": list(cad.shape), "resized_values": np.unique(labels).tolist()})
    rows = []
    for part in parts:
        area, box, center = geometry(labels == part.stencil)
        visibility = "visible" if area >= config["mask"]["min_area"] else "tiny" if area else "none"
        rows.append({"name": part.name, "node_id": part.node, "stencil_value": part.stencil,
                     "area_px": area, "cad_bbox": box, "cad_centroid": center, "visibility": visibility})
    audit["no_visible_pixels"] = [row["stencil_value"] for row in rows if not row["area_px"]]
    LOG.info("CAD %s, mask %s, %d parts and %d photos", cad_path.name, mask_path.name, len(rows), len(photos))
    LOG.info("Mask audit: %s", audit)
    return Bundle(cad, labels, rows, audit, photos)


def auto_reference(photo: Path, photos: list[Path]) -> Path | None:
    """Select the unchanged sibling only for a named test variant."""
    match = EDIT.search(photo.stem)
    if not match:
        return None
    base = photo.stem[:match.start()].rstrip("_ .-").casefold()
    candidates = [p for p in photos if not EDIT.search(p.stem)]
    direct = [p for p in candidates if p.stem.casefold() == base]
    if len(direct) == 1:
        return direct[0]
    return candidates[0] if len(candidates) == 1 else None


def _projected_area(row: dict, matrix: np.ndarray) -> float:
    x, y = row["cad_centroid"]
    local = np.float32([[[x, y], [x+1, y], [x+1, y+1], [x, y+1]]])
    warped = cv2.perspectiveTransform(local, matrix)[0]
    return row["area_px"] * cv2.contourArea(warped)


def _shift_metric(labels: np.ndarray, stencil: int, sl: tuple[slice, slice],
                  shift: tuple[int, int]) -> dict:
    source = (labels[sl] == stencil).astype(np.uint8)
    dx, dy = shift
    moved = cv2.warpAffine(source, np.float32([[1, 0, dx], [0, 1, dy]]),
                           source.shape[::-1], flags=cv2.INTER_NEAREST)
    intersection = int(np.count_nonzero(source & moved))
    union = int(np.count_nonzero(source | moved))
    return {"refinement_offset_px": float(np.hypot(dx, dy)),
            "shifted_template_iou": intersection / max(1, union)}


def _save_debug(directory: Path, bundle: Bundle, real: np.ndarray, rows: list[dict],
                debug: dict, max_side: int) -> None:
    directory.mkdir(exist_ok=True)
    mask_debug(bundle.labels, rows, max_side).save(directory / "mask.png")
    blend = real.copy()
    blend[outline(debug["silhouette"])] = (255, 255, 0)
    cv2.imwrite(str(directory / "alignment.png"), blend)
    cv2.imwrite(str(directory / "roi_and_ring.png"), debug["regions"])
    for key, scores in debug["cues"].items():
        heatmap = cv2.applyColorMap((scores * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
        heatmap[scores < 0] = 0
        cv2.imwrite(str(directory / f"cue_{key}.png"), heatmap)
    if debug["difference"] is not None:
        diff = np.minimum(debug["difference"] * 4, 255).astype(np.uint8)
        cv2.imwrite(str(directory / "reference_difference.png"), cv2.applyColorMap(diff, cv2.COLORMAP_MAGMA))


def inspect_photo(bundle: Bundle, photo_path: Path, output: Path, case_name: str,
                  config: dict, reference_path: Path | None) -> dict:
    """Register, measure, and render one photo. The original files stay untouched."""
    started = time.monotonic()
    real = image(photo_path)
    LOG.info("Real photo %s (BGR %s)", photo_path.name, real.shape)
    alignment = register(bundle.cad, real, bundle.labels, config["alignment"])
    LOG.info("Alignment %.3f (%s, identity %.3f)", alignment.score, alignment.method, alignment.identity_score)
    warped = warp_labels(bundle.labels, alignment.transform, real.shape[:2])
    photo = describe(real, config["alignment"])
    label_areas = np.bincount(warped.ravel())
    ref, ref_audit = None, {"usable": False, "reason": "no_reference"}
    if reference_path is not None and reference_path.resolve() != photo_path.resolve():
        ref, ref_audit = reference_difference(real, image(reference_path), alignment.silhouette, config["evidence"],
                                              config["alignment"])
        ref_audit["file"] = str(reference_path)
    cue_keys = ("texture", "color", "shape", "reference", "reference_structure")
    debug = {"regions": real.copy(), "cues": {k: np.full(real.shape[:2], -1.0, np.float32) for k in cue_keys},
             "difference": ref.difference if ref is not None else None, "silhouette": alignment.silhouette}
    rows = []
    min_area = config["mask"]["min_area"]
    for source_row in bundle.rows:
        row = dict(source_row)
        stencil = row["stencil_value"]
        area, bbox, centroid = geometry(warped == stencil)
        row.update({"real_area_px": area, "real_bbox": bbox, "real_centroid": centroid,
                    "status": "NOT_VERIFIABLE", "score": None, "confidence": 0.0,
                    "shift_px": None, "cues": dict.fromkeys(cue_keys), "reason": None,
                    "uncertain": False, "reference_changed_fraction": None, "placement_proxy": None,
                    "context": None})
        if row["visibility"] == "none":
            row["reason"] = "no_visible_pixels"
        elif row["visibility"] == "tiny":
            row["reason"] = "too_small"
        elif area / max(1, _projected_area(row, alignment.transform)) < config["alignment"]["min_retained"]:
            row["reason"] = "part_out_of_frame"
        elif area < min_area:
            row["reason"] = "too_small_after_projection"
        else:
            measurement, sl = measure(stencil, warped, photo, bbox, ref, config["evidence"],
                                      config["decision"]["weights"], label_areas)
            status, score, confidence, reason, uncertain = decision(
                measurement.cues, alignment.low_confidence, config["decision"])
            row.update({"status": status, "score": score, "confidence": confidence, "reason": reason,
                        "uncertain": uncertain, "shift_px": list(measurement.shift),
                        "cues": measurement.cues, "reference_changed_fraction": measurement.changed_fraction,
                        "context": measurement.context})
            if status == "PRESENT":
                row["placement_proxy"] = _shift_metric(warped, stencil, sl, measurement.shift)
            preview = debug["regions"][sl]
            preview[measurement.ring] = 0.55 * preview[measurement.ring] + 0.45 * np.array([230, 170, 30])
            preview[measurement.core] = 0.50 * preview[measurement.core] + 0.50 * np.array([60, 220, 130])
            for key, value in measurement.cues.items():
                if value is not None:
                    debug["cues"][key][sl][measurement.core] = value
        rows.append(row)
        LOG.info("  %s [%d] %s score=%s reason=%s", row["name"], stencil, row["status"],
                 f"{row['score']:.3f}" if row["score"] is not None else "n/a", row["reason"])
    counts = dict.fromkeys(STATUS, 0)
    counts.update(Counter(row["status"] for row in rows))
    assert sum(counts[status] for status in STATUS) == len(bundle.rows)
    flags = []
    if alignment.low_confidence:
        flags.append("LOW_ALIGNMENT_CONFIDENCE")
    verifiable = counts["PRESENT"] + counts["ABSENT"]
    if verifiable and counts["ABSENT"] == verifiable:
        flags.append("ALL_VERIFIABLE_PARTS_ABSENT")
    max_change = max((row["reference_changed_fraction"] or 0 for row in rows), default=0)
    if verifiable and counts["PRESENT"] == verifiable and max_change >= config["evidence"]["edited_fraction"]:
        flags.append("EDIT_DETECTED_WITHOUT_ABSENCE")
    max_side = config["visual"]["max_side"]
    output.mkdir(parents=True, exist_ok=True)
    cad_overlay = overlay(bundle.cad, bundle.labels, rows, False, max_side)
    real_overlay = overlay(real, warped, rows, True, max_side)
    cad_overlay.save(output / "overlay_cad.png")
    real_overlay.save(output / "overlay_real.png")
    overlay(real, warped, rows, True, max_side, absent_only=True).save(output / "absent_only.png")
    summary(case_name, cad_overlay, real_overlay, rows, counts, alignment.score, flags,
            output / f"summary_{case_name}.png")
    _save_debug(output / "debug", bundle, real, rows, debug, max_side)
    payload = {
        "case": case_name, "photo": str(photo_path), "image_shape": list(real.shape),
        "mask_audit": bundle.audit, "reference": ref_audit,
        "alignment": {"score": alignment.score, "identity_score": alignment.identity_score,
                      "method": alignment.method, "cad_to_photo": alignment.transform.tolist()},
        "counts": counts, "flags": flags, "parts": rows, "elapsed_seconds": time.monotonic()-started,
    }
    write_report(output, case_name, payload)
    return payload
