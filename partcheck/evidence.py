"""Extract local contrast, shape, and same-view change evidence."""

from dataclasses import dataclass
import logging
import math

import cv2
import numpy as np

from .align import edges, outline

LOG = logging.getLogger(__name__)


@dataclass
class Photo:
    lightness: np.ndarray
    lab: np.ndarray
    gradient: np.ndarray
    laplacian: np.ndarray
    edge_map: np.ndarray
    edge_distance: np.ndarray


@dataclass
class Reference:
    difference: np.ndarray
    edge_map: np.ndarray


@dataclass
class Measurement:
    cues: dict[str, float | None]
    shift: tuple[int, int]
    ring: np.ndarray
    core: np.ndarray
    changed_fraction: float | None
    search_score: float
    context: str | None


def describe(real: np.ndarray, alignment: dict) -> Photo:
    """Compute image-wide maps once for every ROI."""
    lab = cv2.cvtColor(real, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(real, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    edge_map = edges(gray, alignment)
    distance = cv2.distanceTransform((edge_map == 0).astype(np.uint8), cv2.DIST_L2, 3)
    return Photo(lab[:, :, 0], lab, cv2.magnitude(gx, gy),
                 cv2.Laplacian(smooth, cv2.CV_32F), edge_map, distance)


def reference_difference(real: np.ndarray, reference: np.ndarray, silhouette: np.ndarray,
                         config: dict, alignment: dict) -> tuple[Reference | None, dict]:
    """Validate close same-view framing, then compute per-pixel Lab difference."""
    if reference.shape != real.shape:
        LOG.warning("Reference omitted because its image dimensions differ")
        return None, {"usable": False, "reason": "different_dimensions"}
    gray = cv2.cvtColor(real, cv2.COLOR_BGR2GRAY)
    ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    matrix = np.eye(2, 3, dtype=np.float32)
    before = float(np.mean(np.abs(gray.astype(np.float32) - ref_gray)[silhouette > 0])) if silhouette.any() else 255.0
    # An exact or nearly exact pair includes digitally edited copies of the base photo.
    if before > config["reference_noise"] / 3:
        try:
            score, matrix = cv2.findTransformECC(gray, ref_gray, matrix, cv2.MOTION_TRANSLATION,
                                                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 35, 0.0001))
        except cv2.error:
            return None, {"usable": False, "reason": "translation_registration_failed"}
        if score < config["reference_min_alignment"] or np.linalg.norm(matrix[:, 2]) > config["reference_max_shift"]:
            return None, {"usable": False, "reason": "framing_mismatch", "ecc": float(score)}
    aligned = cv2.warpAffine(reference, matrix, (width, height),
                            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    lab = cv2.cvtColor(real, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(aligned, cv2.COLOR_BGR2LAB).astype(np.float32)
    difference = lab - ref_lab
    if silhouette.any():
        difference -= np.median(difference[silhouette > 0], axis=0)
    absolute = np.sqrt(difference[:, :, 0] ** 2 + 0.5 * (difference[:, :, 1:] ** 2).sum(axis=2))
    aligned_gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    return Reference(absolute, edges(aligned_gray, alignment)), {
        "usable": True, "translation_px": matrix[:, 2].tolist()}


def _kernel(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)


def _norm(value: float) -> float:
    return float(np.clip(value, 0, 1))


def _weighted(cues: dict[str, float | None], weights: dict, omit_reference: bool = False) -> float:
    used = [(value, weights[key]) for key, value in cues.items()
            if value is not None and weights.get(key, 0) > 0
            and (key != "reference" or not omit_reference)]
    return sum(value * weight for value, weight in used) / sum(weight for _, weight in used) if used else 0.0


def fuse(cues: dict[str, float | None], weights: dict) -> float:
    """Fuse available cues, normalizing the sum of their weights."""
    return _weighted(cues, weights)


def _shape(mask: np.ndarray, distance: np.ndarray, tolerance: int,
           config: dict) -> float | None:
    boundary = outline(mask)
    if not boundary.any():
        return None
    result = float(np.exp(-distance[boundary] / tolerance).mean())
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(largest, True)
    circularity = 4 * math.pi * cv2.contourArea(largest) / max(1, perimeter ** 2)
    area = cv2.contourArea(largest)
    (cx, cy), radius = cv2.minEnclosingCircle(largest)
    if circularity >= config["circle_circularity"] and 4 <= radius <= 120 and area >= 0.75 * math.pi * radius * radius:
        edge_image = (distance <= 0.1).astype(np.uint8) * 255
        # The projected CAD contour constrains which centers and radii are plausible.
        circles = cv2.HoughCircles(cv2.GaussianBlur(edge_image, (3, 3), 0), cv2.HOUGH_GRADIENT,
                                  1, max(4, radius), param1=75, param2=8,
                                  minRadius=max(2, round(0.8 * radius)), maxRadius=round(1.2 * radius))
        if circles is not None:
            fits = [math.hypot(x-cx, y-cy) + abs(r-radius) for x, y, r in circles[0]]
            return 0.82 * result + 0.18 * math.exp(-min(fits) / tolerance)
    elif perimeter >= 12:
        polygon = cv2.approxPolyDP(largest, 0.035 * perimeter, True)
        if 5 <= len(polygon) <= 7:
            xy = polygon.reshape(-1, 2)
            result = 0.85 * result + 0.15 * float(np.exp(-distance[xy[:, 1], xy[:, 0]] / tolerance).mean())
    return result


def measure(stencil: int, labels: np.ndarray, photo: Photo, bbox: list[int],
            reference_data: Reference | None, config: dict, weights: dict, label_areas: np.ndarray) -> tuple[Measurement, tuple[slice, slice]]:
    """Evaluate bounded translations in a cropped neighborhood of this part."""
    x, y, width, height = bbox
    margin = config["ring_outer"] + config["search_px"] + 2
    sl = (slice(max(0, y-margin), min(labels.shape[0], y+height+margin)),
          slice(max(0, x-margin), min(labels.shape[1], x+width+margin)))
    local = labels[sl]
    base = (local == stencil).astype(np.uint8)
    occupied = (local != 0) & (local != stencil)
    support = label_areas[local] >= config["supporting_area_ratio"] * int(base.sum())
    support &= occupied
    grad, lap = photo.gradient[sl], photo.laplacian[sl]
    lab, light, distance = photo.lab[sl], photo.lightness[sl], photo.edge_distance[sl]
    erode, inner, outer = (_kernel(config[k]) for k in ("erosion", "ring_inner", "ring_outer"))
    tolerance = config["outline_tolerance"]

    def evaluate(dx: int, dy: int, full: bool = False) -> Measurement:
        transform = np.float32([[1, 0, dx], [0, 1, dy]])
        mask = cv2.warpAffine(base, transform, base.shape[::-1], flags=cv2.INTER_NEAREST)
        core = cv2.erode(mask, erode).astype(bool)
        if not core.any():
            core = mask.astype(bool)
        annulus = cv2.dilate(mask, outer).astype(bool) & ~cv2.dilate(mask, inner).astype(bool)
        ring = annulus & ~occupied
        context = "unlabeled_ring"
        if np.count_nonzero(ring) < config["min_ring_pixels"] and np.any(annulus & support):
            labels_in_ring, counts = np.unique(local[annulus & support], return_counts=True)
            ring = annulus & (local == labels_in_ring[np.argmax(counts)])
            context = "supporting_surface"
        if np.count_nonzero(ring) < config["min_ring_pixels"]:
            context = None
        texture = color = None
        if core.any() and np.count_nonzero(ring) >= config["min_ring_pixels"]:
            gr = math.log((float(grad[core].mean()) + 3) / (float(grad[ring].mean()) + 3))
            la = math.log((float(lap[core].var()) + 4) / (float(lap[ring].var()) + 4))
            texture = _norm((0.65 * gr + 0.35 * la) / config["texture_scale"])
            separation = lab[core].mean(axis=0) - lab[ring].mean(axis=0)
            # Lighting can invert metal contrast, so brightness receives a symmetric comparison.
            color_distance = math.sqrt(separation[0] ** 2 + 0.35 * np.sum(separation[1:] ** 2))
            highlight = max(0.0, float((light[core] >= config["highlight_l"]).mean()
                                       - (light[ring] >= config["highlight_l"]).mean()))
            color = _norm(color_distance / config["color_scale"] + highlight)
        boundary = outline(mask)
        shape = _shape(mask, distance, tolerance, config) if full else (
            float(np.exp(-distance[boundary] / tolerance).mean()) if boundary.any() else None)
        reference = changed = structure = None
        if reference_data is not None and full:
            # Evaluate edits at the expected footprint. A search must not move
            # the footprint away from an actual edit.
            reference_core = cv2.erode(base, erode).astype(bool)
            if not reference_core.any():
                reference_core = base.astype(bool)
            changed = float((reference_data.difference[sl][reference_core] >= config["reference_noise"]).mean())
            expected_edges = (reference_data.edge_map[sl] > 0) & cv2.dilate(base, inner).astype(bool)
            if np.count_nonzero(expected_edges) >= config["reference_min_edge_pixels"]:
                structure = float((distance[expected_edges] <= tolerance).mean())
            reference = 1 - _norm(changed / config["reference_full_change"])
        cues = {"texture": texture, "color": color, "shape": shape, "reference": reference,
                "reference_structure": structure}
        penalty = config["shift_penalty"] * math.hypot(dx, dy) / max(1, config["search_px"])
        return Measurement(cues, (dx, dy), ring, core, changed,
                           _weighted(cues, weights, True) - penalty, context)

    radius, step = config["search_px"], config["search_step"]
    if base.sum() > config["search_max_area"]:
        radius = 0
    options = sorted({0, radius, -radius, *range(-radius, radius+1, step)})
    best = evaluate(0, 0)
    base_area = int(base.sum())
    for dy in options:
        for dx in options:
            if dx == 0 and dy == 0:
                continue
            candidate = evaluate(dx, dy)
            if candidate.core.sum() < 0.40 * base_area:
                continue
            if candidate.search_score > best.search_score:
                best = candidate
    return evaluate(*best.shift, full=True), sl
