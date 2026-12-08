"""Render accessible review overlays and screenshot-ready summaries."""

from pathlib import Path
import textwrap

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

STATUS = {
    "PRESENT": ((64, 224, 160), "+", "Present"),
    "ABSENT": ((255, 108, 119), "X", "Absent"),
    "NOT_VERIFIABLE": ((255, 218, 94), "?", "Not verifiable"),
}
INK = (235, 241, 248)
BACKGROUND = (16, 23, 33)
PANEL = (27, 38, 52)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def _image(bgr: np.ndarray, max_side: int) -> tuple[Image.Image, tuple[int, int]]:
    scale = min(1.0, max_side / max(bgr.shape[:2]))
    size = (max(1, round(bgr.shape[1]*scale)), max(1, round(bgr.shape[0]*scale)))
    rgb = cv2.cvtColor(cv2.resize(bgr, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb), size


def _line(draw: ImageDraw.ImageDraw, points: list[tuple[int, int]],
          color: tuple[int, int, int], dashed: bool) -> None:
    if len(points) < 2:
        return
    draw.line(points, fill=BACKGROUND, width=4)
    if not dashed:
        draw.line(points, fill=color, width=2)
        return
    arc = [0.0]
    for a, b in zip(points, points[1:]):
        arc.append(arc[-1] + float(np.hypot(b[0]-a[0], b[1]-a[1])))
    vertices = np.asarray(points)
    for start in np.arange(0, arc[-1], 7):
        samples = np.linspace(start, min(arc[-1], start+4), 3)
        xy = list(zip(np.interp(samples, arc, vertices[:, 0]),
                      np.interp(samples, arc, vertices[:, 1])))
        draw.line(xy, fill=color, width=2)


def _place(draw: ImageDraw.ImageDraw, text: str, anchor: tuple[int, int],
           size: tuple[int, int], color: tuple[int, int, int],
           occupied: list[tuple[int, int, int, int]], font: ImageFont.FreeTypeFont) -> None:
    ax, ay = anchor
    width = min(size[0], round(draw.textlength(text, font=font)) + 10)
    height = font.size + 7
    positions: list[tuple[int, int, int, int]] = []
    for radius in (12, 28, 48, 72, 102, 148):
        for x, y in ((ax+radius, ay-radius), (ax-width-radius, ay-radius),
                     (ax-width//2, ay+radius), (ax-width//2, ay-radius-height),
                     (ax+radius, ay+radius), (ax-width-radius, ay+radius)):
            x = max(0, min(size[0]-width, x))
            y = max(0, min(size[1]-height, y))
            positions.append((x, y, x+width, y+height))
    def overlap(box: tuple[int, int, int, int]) -> int:
        x, y, u, v = box
        return sum(max(0, min(u, r)-max(x, l)) * max(0, min(v, b)-max(y, t))
                   for l, t, r, b in occupied)
    box = min(positions, key=overlap)
    occupied.append(box)
    x, y, u, v = box
    draw.line((ax, ay, min(max(ax, x), u), min(max(ay, y), v)), fill=color, width=1)
    draw.rounded_rectangle(box, radius=4, fill=BACKGROUND, outline=color)
    draw.text((x+5, y+2), text, font=font, fill=INK)


def overlay(bgr: np.ndarray, labels: np.ndarray, rows: list[dict], real: bool,
            max_side: int, absent_only: bool = False) -> Image.Image:
    """Draw contours and collision-aware part labels over one panel."""
    panel, size = _image(bgr, max_side)
    draw = ImageDraw.Draw(panel)
    sx, sy = size[0]/labels.shape[1], size[1]/labels.shape[0]
    marks = []
    for row in rows:
        status = row["status"]
        if absent_only and status != "ABSENT":
            continue
        bbox = row["real_bbox"] if real else row["cad_bbox"]
        centroid = row["real_centroid"] if real else row["cad_centroid"]
        if bbox is None or centroid is None:
            continue
        x, y, width, height = bbox
        mask = (labels[y:y+height, x:x+width] == row["stencil_value"]).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        dx, dy = (row["shift_px"] or [0, 0]) if real else (0, 0)
        color, symbol, _ = STATUS[status]
        for contour in contours:
            points = [(round((p+x+dx)*sx), round((q+y+dy)*sy)) for p, q in contour[:, 0, :]]
            _line(draw, points + points[:1], color, status == "NOT_VERIFIABLE")
        point = (round((centroid[0]+dx)*sx), round((centroid[1]+dy)*sy))
        name = textwrap.shorten(row["name"], width=24, placeholder="…")
        if name == "…" or len(name) == 0:
            name = row["name"][:22] + "…"
        score = f" {row['score']:.2f}" if row["score"] is not None else ""
        marks.append((row, f"{symbol} {row['stencil_value']} {name}{score}", point, color))
    used = [(x-15, y-15, x+15, y+15) for _, _, (x, y), _ in marks]
    font = _font(13)
    for _, name, point, color in sorted(marks, key=lambda m: (m[0]["status"] != "ABSENT", m[0]["area_px"])):
        _place(draw, name, point, size, color, used, font)
    return panel


def mask_debug(labels: np.ndarray, rows: list[dict], max_side: int) -> Image.Image:
    """Colorize each label and mark its centroid with its stencil ID."""
    rng = np.random.default_rng(0)
    lut = rng.integers(45, 236, size=(int(labels.max())+1, 3), dtype=np.uint8)
    lut[0] = 0
    canvas, size = _image(lut[labels], max_side)
    draw = ImageDraw.Draw(canvas)
    for row in rows:
        if row["cad_centroid"] is not None:
            x, y = row["cad_centroid"]
            xy = (x*size[0]/labels.shape[1], y*size[1]/labels.shape[0])
            draw.text(xy, str(row["stencil_value"]), font=_font(13, True),
                      fill=INK, stroke_fill=BACKGROUND, stroke_width=2, anchor="mm")
    return canvas


def summary(case: str, cad: Image.Image, real: Image.Image, rows: list[dict],
            counts: dict, alignment: float, flags: list[str], destination: Path) -> None:
    """Save the two review panels with legend, counts, and absent part names."""
    width = max(820, cad.width+real.width+58)
    margin = 20
    image_top = 115
    image_height = max(cad.height, real.height)
    absent = [row["name"] for row in rows if row["status"] == "ABSENT"]
    absent_text = ", ".join(absent) if absent else "None"
    absent_lines = textwrap.wrap(absent_text, width=max(55, (width-40)//9)) or ["None"]
    height = image_top+image_height+105+len(absent_lines)*22+24*bool(flags)
    canvas = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 17), "CAD / PHOTO   •   PART PRESENCE", font=_font(16, True), fill=(154, 177, 200))
    draw.text((margin, 43), case, font=_font(27, True), fill=INK)
    left = (width-cad.width-real.width-18)//2
    for x, item, title in ((left, cad, "CAD render"), (left+cad.width+18, real, "Real photo")):
        draw.text((x, 89), title, font=_font(16, True), fill=INK)
        canvas.paste(item, (x, image_top))
    y = image_top+image_height+17
    card_width = (width-2*margin-20)//3
    for i, (status, (color, symbol, title)) in enumerate(STATUS.items()):
        x = margin+i*(card_width+10)
        draw.rounded_rectangle((x, y, x+card_width, y+39), radius=6, fill=PANEL)
        draw.text((x+11, y+9), f"{symbol}  {title}   {counts[status]}", font=_font(16, True), fill=color)
    y += 52
    draw.text((margin, y), f"Absent parts    •    Alignment {alignment:.3f}", font=_font(16, True), fill=INK)
    for line in absent_lines:
        y += 22
        draw.text((margin, y), line, font=_font(15), fill=INK)
    if flags:
        draw.text((margin, y+24), "; ".join(flags), font=_font(13), fill=STATUS["NOT_VERIFIABLE"][0])
    canvas.save(destination)
