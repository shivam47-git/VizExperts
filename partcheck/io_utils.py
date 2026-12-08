"""Discover input bundles and decode stencil metadata and images."""

from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import re

import cv2
import numpy as np

LOG = logging.getLogger(__name__)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
ROLE = re.compile(r"(?:^|[_ .-])(partnamestopixelmap|real|bg|cad|fg|mask)(?=$|[_ .-]|[0-9])", re.I)
UPLOAD = re.compile(r"^(\d{10,})[_ -](.+)$")
ROLES = {"real": "real", "bg": "real", "cad": "cad", "fg": "cad",
         "mask": "mask", "partnamestopixelmap": "parts"}


@dataclass
class Case:
    directory: Path
    key: str
    files: dict[str, list[Path]] = field(default_factory=dict)

    def inputs(self) -> tuple[Path, Path, Path, list[Path]]:
        """Validate singleton roles and return all photo variants."""
        missing = [k for k in ("real", "cad", "mask", "parts") if not self.files.get(k)]
        duplicate = [k for k in ("cad", "mask", "parts") if len(self.files.get(k, [])) > 1]
        if missing or duplicate:
            raise ValueError(f"missing roles: {', '.join(missing) or 'none'}; "
                             f"ambiguous roles: {', '.join(duplicate) or 'none'}")
        cad, mask, parts = (self.files[k][0] for k in ("cad", "mask", "parts"))
        return cad, mask, parts, sorted(self.files["real"])


@dataclass(frozen=True)
class Part:
    stencil: int
    name: str
    node: str | int | None


def _identify(path: Path) -> tuple[str, str] | None:
    stem = path.stem
    upload = UPLOAD.match(stem)
    prefix, base = upload.groups() if upload else ("", stem)
    match = ROLE.search(base)
    if path.suffix.lower() == ".json":
        if match and ROLES[match[1].lower()] != "parts":
            return None
        key = base[:match.start()].strip(" _.-") if match else ""
        return prefix or key.casefold(), "parts"
    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        return None
    if match:
        role = ROLES[match[1].lower()]
        key = base[:match.start()].strip(" _.-")
        return prefix or key.casefold(), role
    test = re.fullmatch(r"(?:(.+?)[_ -])?testimage[_ -]?\d*", base.strip("_ .-"), re.I)
    if test:
        return prefix or (test[1] or "").casefold(), "real"
    return None


def discover(root: Path, exclude: Path | None = None) -> list[Case]:
    """Find bundles in each directory, using upload prefixes or case stems."""
    if not root.is_dir():
        raise ValueError(f"data directory does not exist: {root}")
    cases: dict[tuple[Path, str], Case] = {}
    for path in sorted(root.rglob("*")):
        if exclude is not None and path.is_relative_to(exclude):
            continue
        if path.is_symlink() or not path.is_file():
            continue
        identity = _identify(path)
        if identity is None:
            continue
        key, role = identity
        directory = path.parent.relative_to(root)
        case = cases.setdefault((directory, key), Case(directory, key))
        case.files.setdefault(role, []).append(path)
    # Loose test aliases and arbitrarily named JSON files can complement a
    # single named bundle. Multiple possible owners remain an explicit error.
    for (directory, key), case in list(cases.items()):
        if key or not set(case.files) <= {"parts", "real"}:
            continue
        owners = [other for (folder, name), other in cases.items()
                  if folder == directory and name
                  and {"cad", "mask"} <= other.files.keys()]
        if len(owners) == 1:
            owner = owners[0]
            for role, paths in case.files.items():
                owner.files.setdefault(role, []).extend(paths)
            del cases[directory, key]
    return list(cases.values())


def image(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    """Decode a source file without altering it."""
    value = cv2.imdecode(np.fromfile(path, np.uint8), flags)
    if value is None:
        raise ValueError(f"could not decode {path}")
    return value


def read_parts(path: Path, mask_path: Path) -> tuple[list[Part], str]:
    """Read one stencil table, accepting stale mask keys in a single-table file."""
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object in {path}")
    name = mask_path.name.casefold()
    base = UPLOAD.sub(r"\2", name)
    matches = [k for k in payload if Path(k.replace("\\", "/")).name.casefold() in {name, base}]
    if len(matches) == 1:
        key = matches[0]
    elif len(payload) == 1:
        key = next(iter(payload))
        LOG.info("Mask %s uses the sole JSON table %s", mask_path.name, key)
    else:
        raise ValueError(f"no unique JSON table for {mask_path.name}")
    if not isinstance(payload[key], list) or not payload[key]:
        raise ValueError("part table must be a nonempty list")
    parts: list[Part] = []
    for row in payload[key]:
        stencil = row["StencilValue"]
        if isinstance(stencil, bool) or not isinstance(stencil, (int, str)) or not str(stencil).isdigit():
            raise ValueError(f"invalid stencil {stencil!r}")
        parts.append(Part(int(stencil), str(row["Name"]), row.get("NodeId")))
    ids = {part.stencil for part in parts}
    if len(ids) != len(parts) or min(ids) < 1 or max(ids) > 65535:
        raise ValueError("stencils must be unique integers in 1..65535")
    return parts, key


def _label_plane(raw: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, str]:
    if raw.ndim == 2:
        return raw, "single"
    planes = [raw[:, :, i] for i in range(min(raw.shape[2], 3))]
    if all(np.array_equal(planes[0], plane) for plane in planes[1:]):
        return planes[0], "equal_BGR"
    quality = [np.count_nonzero(np.isin(p, valid[1:])) / max(1, np.count_nonzero(p))
               for p in planes]
    order = sorted(range(len(planes)), key=lambda i: quality[i], reverse=True)
    first, second = order[:2]
    if abs(quality[first] - quality[second]) < 0.01 and not np.array_equal(planes[first], planes[second]):
        raise ValueError("mask channels disagree and neither clearly matches the stencil table")
    return planes[first], "BGR"[first]


def clean_mask(raw: np.ndarray, stencils: list[int], jpeg: bool,
               config: dict) -> tuple[np.ndarray, dict]:
    """Snap noisy labels and remove isolated JPEG speckle with a categorical filter."""
    values = np.array([0, *sorted(stencils)], dtype=np.int32)
    plane, channel = _label_plane(raw, values)
    if plane.dtype.kind not in "ui" or plane.max() > 65535:
        raise ValueError("mask needs integer samples in 0..65535")
    index = np.arange(int(plane.max()) + 1, dtype=np.int32)
    upper = np.searchsorted(values, index).clip(0, len(values) - 1)
    lower = (upper - 1).clip(0)
    nearest = np.where(abs(values[upper] - index) < abs(values[lower] - index), upper, lower)
    distance = abs(values[nearest] - index)
    tolerance = config["jpeg_tolerance"] if jpeg else 0
    lut = np.where(distance <= tolerance, values[nearest], 0).astype(np.uint16)
    cleaned = lut[plane]
    snapped = int(np.count_nonzero(cleaned != plane))
    mode_changes = 0
    window = config["mode_window"]
    if jpeg and window > 1:
        if window % 2 == 0:
            raise ValueError("mode_window must be odd")
        best = np.zeros(cleaned.shape, dtype=np.uint16)
        selected = cleaned.copy()
        for value in np.unique(cleaned):
            counts = cv2.boxFilter((cleaned == value).astype(np.uint8), cv2.CV_16U,
                                   (window, window), normalize=False, borderType=cv2.BORDER_REPLICATE)
            use = (counts > best) | ((counts == best) & (cleaned == value))
            selected[use] = value
            best[use] = counts[use]
        mode_changes = int(np.count_nonzero(selected != cleaned))
        cleaned = selected
    stats = {"channel": channel, "jpeg": jpeg, "values_before": np.unique(plane).tolist(),
             "values_after": np.unique(cleaned).tolist(), "snap_changed_px": snapped,
             "mode_changed_px": mode_changes, "changed_px": int(np.count_nonzero(cleaned != plane))}
    return cleaned, stats


def geometry(region: np.ndarray) -> tuple[int, list[int] | None, list[float] | None]:
    """Return area, x/y/width/height, and centroid for one boolean region."""
    moment = cv2.moments(region.astype(np.uint8), binaryImage=True)
    area = int(moment["m00"])
    if not area:
        return 0, None, None
    return area, list(cv2.boundingRect(region.astype(np.uint8))), [
        moment["m10"] / area, moment["m01"] / area]
