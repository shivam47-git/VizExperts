"""Register CAD geometry to the photo using outlines and structural features."""

from dataclasses import dataclass
import logging

import cv2
import numpy as np

LOG = logging.getLogger(__name__)


@dataclass
class Alignment:
    transform: np.ndarray
    silhouette: np.ndarray
    score: float
    method: str
    identity_score: float
    low_confidence: bool


def edges(gray: np.ndarray, config: dict) -> np.ndarray:
    """Compute a Canny edge map on a mildly blurred image."""
    return cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0),
                     config["canny_low"], config["canny_high"])


def outline(region: np.ndarray) -> np.ndarray:
    """Return the one-pixel internal outline, including interior holes."""
    return region.astype(bool) & ~cv2.erode(region.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def _silhouette(cad: np.ndarray, labels: np.ndarray, threshold: int) -> np.ndarray:
    foreground = (cad.max(axis=2) > threshold).astype(np.uint8)
    count, components, stats, _ = cv2.connectedComponentsWithStats(foreground)
    if count < 2:
        return (labels > 0).astype(np.uint8)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    base = (components == largest).astype(np.uint8)
    # Uniform render backgrounds can fill the frame. Segment their border color.
    if np.count_nonzero(base) > 0.96 * base.size:
        border = np.concatenate([cad[0], cad[-1], cad[:, 0], cad[:, -1]])
        background = np.median(border, axis=0)
        distinct = (np.max(abs(cad.astype(np.float32) - background), axis=2) > threshold).astype(np.uint8)
        if np.count_nonzero(distinct) > 0.02 * base.size:
            base = distinct
    contours, _ = cv2.findContours(base, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(base, contours, -1, 1, cv2.FILLED)
    return base


def _real_silhouette(real: np.ndarray, seed: np.ndarray, config: dict) -> np.ndarray | None:
    radius = config["silhouette_seed_margin"]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    outer = cv2.dilate(seed, kernel).astype(bool)
    inner = cv2.erode(seed, kernel).astype(bool)
    if not inner.any() or outer.all():
        return None
    markers = np.full(seed.shape, cv2.GC_BGD, np.uint8)
    markers[outer] = cv2.GC_PR_BGD
    markers[seed.astype(bool)] = cv2.GC_PR_FGD
    markers[inner] = cv2.GC_FGD
    try:
        cv2.grabCut(real, markers, None, np.zeros((1, 65), np.float64),
                    np.zeros((1, 65), np.float64), config["grabcut_iterations"], cv2.GC_INIT_WITH_MASK)
    except cv2.error as exc:
        LOG.debug("GrabCut failed: %s", exc)
        return None
    return np.isin(markers, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)


def _distance(edge_map: np.ndarray) -> np.ndarray:
    return cv2.distanceTransform((~edge_map.astype(bool)).astype(np.uint8), cv2.DIST_L2, 3)


def _score(warped: np.ndarray, photo_distance: np.ndarray, config: dict) -> float:
    boundary = outline(warped)
    if not boundary.any():
        return 0.0
    distance = photo_distance[boundary]
    return float(np.exp(-distance / config["edge_tolerance"]).mean())


def _ecc(source: np.ndarray, target: np.ndarray, config: dict) -> np.ndarray:
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS,
                config["ecc_iterations"], config["ecc_epsilon"])
    _, inverse = cv2.findTransformECC(target, source, np.eye(3, dtype=np.float32),
                                     cv2.MOTION_HOMOGRAPHY, criteria, None, 5)
    return np.linalg.inv(inverse).astype(np.float64)


def _features(cad: np.ndarray, real: np.ndarray, seed: np.ndarray, config: dict) -> np.ndarray | None:
    detector = cv2.ORB_create(nfeatures=config["orb_features"])
    source, sd = detector.detectAndCompute(cad, seed * 255)
    region = cv2.dilate(seed, np.ones((25, 25), np.uint8)) * 255
    target, td = detector.detectAndCompute(real, region)
    if sd is None or td is None or len(td) < 2:
        return None
    matches = [pair[0] for pair in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(sd, td, k=2)
               if len(pair) == 2 and pair[0].distance < config["feature_ratio"] * pair[1].distance]
    if len(matches) < config["min_inliers"]:
        return None
    src = np.float32([source[m.queryIdx].pt for m in matches])
    dst = np.float32([target[m.trainIdx].pt for m in matches])
    matrix, inliers = cv2.findHomography(src, dst, cv2.RANSAC, config["ransac_px"])
    return matrix if inliers is not None and inliers.sum() >= config["min_inliers"] else None


def _valid(matrix: np.ndarray, seed: np.ndarray, config: dict) -> bool:
    if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-9:
        return False
    x, y, w, h = cv2.boundingRect(seed)
    corners = np.float32([[[x, y], [x+w, y], [x+w, y+h], [x, y+h]]])
    mapped = cv2.perspectiveTransform(corners, matrix)[0]
    if not np.isfinite(mapped).all() or not cv2.isContourConvex(mapped):
        return False
    ratio = cv2.contourArea(mapped, oriented=True) / max(1, w*h)
    return config["min_area_ratio"] <= ratio <= config["max_area_ratio"]


def warp_labels(labels: np.ndarray, matrix: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Project integer labels into the requested frame with nearest neighbors."""
    return cv2.warpPerspective(labels, matrix, (shape[1], shape[0]), flags=cv2.INTER_NEAREST)


def register(cad: np.ndarray, real: np.ndarray, labels: np.ndarray, config: dict) -> Alignment:
    """Try identity, then silhouette/gradient ECC and masked ORB when needed."""
    if labels.shape != cad.shape[:2]:
        raise ValueError("mask and CAD must share coordinates before registration")
    rh, rw = real.shape[:2]
    ch, cw = cad.shape[:2]
    shrink = min(1.0, config["max_side"] / max(rh, rw))
    width, height = max(1, round(rw * shrink)), max(1, round(rh * shrink))
    size = width, height
    small_cad = cv2.resize(cad, size, interpolation=cv2.INTER_AREA)
    small_real = cv2.resize(real, size, interpolation=cv2.INTER_AREA)
    small_labels = cv2.resize(labels, size, interpolation=cv2.INTER_NEAREST)
    silhouette = _silhouette(small_cad, small_labels, config["box_nonblack"])
    cad_gray = cv2.cvtColor(small_cad, cv2.COLOR_BGR2GRAY)
    real_gray = cv2.cvtColor(small_real, cv2.COLOR_BGR2GRAY)
    photo_edges = edges(real_gray, config)
    photo_distance = _distance(photo_edges)
    score = identity_score = _score(silhouette, photo_distance, config)
    matrix = np.eye(3)
    method = "identity" if (rh, rw) == (ch, cw) else "normalized_identity"
    if score < config["identity_min"] and silhouette.any():
        target = _real_silhouette(small_real, silhouette, config)
        candidates: list[tuple[str, np.ndarray | None]] = []
        maps = [("gradient_ecc", edges(cad_gray, config), photo_edges)]
        if target is not None:
            maps.insert(0, ("silhouette_ecc", silhouette * 255, target * 255))
        for label, source, destination in maps:
            try:
                candidates.append((label, _ecc(source, destination, config)))
            except (cv2.error, np.linalg.LinAlgError) as exc:
                LOG.debug("%s failed: %s", label, exc)
        try:
            candidates.append(("orb_ransac", _features(cad_gray, real_gray, silhouette, config)))
        except cv2.error as exc:
            LOG.debug("ORB failed: %s", exc)
        for label, candidate in candidates:
            if candidate is None or not _valid(candidate, silhouette, config):
                continue
            warped = warp_labels(silhouette, candidate, (height, width))
            value = _score(warped, photo_distance, config)
            if value > score:
                score, method, matrix = value, label, candidate
    source_scale = np.diag([width / cw, height / ch, 1])
    target_scale = np.diag([rw / width, rh / height, 1])
    overlay_mask = cv2.resize(warp_labels(silhouette, matrix, (height, width)), (rw, rh),
                              interpolation=cv2.INTER_NEAREST)
    return Alignment(target_scale @ matrix @ source_scale, overlay_mask, score,
                     method, identity_score, score < config["accept_min"])
