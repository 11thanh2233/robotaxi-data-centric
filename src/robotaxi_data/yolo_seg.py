"""YOLO-seg label I/O and polygon/mask helpers.

Label line format: `<class_id> x1 y1 x2 y2 ...`, coordinates normalised to [0, 1], one instance per line,
one polygon per instance (no holes, no multi-part). Pixel polygons in this module are float arrays of shape (N, 2).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_utils

from .classes import IMGSZ


@dataclass
class Instance:
    cls: int
    poly: np.ndarray  # (N, 2) pixel coordinates at the original image size


def read_labels(path: str | Path, width: int, height: int) -> list[Instance]:
    out = []
    text = Path(path).read_text(encoding="utf-8") if Path(path).exists() else ""
    for line in text.splitlines():
        v = line.split()
        if not v:
            continue
        xy = np.asarray(v[1:], dtype=np.float64).reshape(-1, 2) * (width, height)
        out.append(Instance(int(v[0]), xy))
    return out


def format_line(cls: int, poly: np.ndarray, width: int, height: int) -> str:
    xy = np.clip(np.asarray(poly, dtype=np.float64) / (width, height), 0.0, 1.0)
    return f"{cls} " + " ".join(f"{c:.6f}" for c in xy.reshape(-1))


def write_labels(path: str | Path, instances: list[Instance], width: int, height: int) -> None:
    lines = [format_line(i.cls, i.poly, width, height) for i in instances if len(i.poly) >= 3]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def polygon_area(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def area_at_640(area_px: float, width: int, height: int) -> float:
    """Area as the scorer sees it: pixels * (imgsz / max(H, W))**2."""
    return area_px * (IMGSZ / max(width, height)) ** 2


def rasterize(polys: list[np.ndarray], width: int, height: int) -> np.ndarray:
    """Union of the polygons as a uint8 mask, with pycocotools ``frPyObjects``: the scorer's own convention.

    Do not swap in cv2.fillPoly: it fills the boundary pixels too and grows every mask by ~1 px.
    """
    segs = [np.asarray(p, dtype=np.float64).reshape(-1).tolist() for p in polys if len(p) >= 3]
    if not segs:
        return np.zeros((height, width), dtype=np.uint8)
    return mask_utils.decode(mask_utils.merge(mask_utils.frPyObjects(segs, height, width)))


def join_polygons(polys: list[np.ndarray]) -> np.ndarray:
    """Join several parts into ONE polygon with zero-width bridges (same idea as Ultralytics merge_multi_segment).

    Each part is spliced into the path at the nearest pair of points, so filling the result covers every part.
    """
    parts = [np.asarray(p, dtype=np.float64) for p in polys if len(p) >= 3]
    if not parts:
        return np.zeros((0, 2))
    parts.sort(key=polygon_area, reverse=True)
    path = parts[0]
    for part in parts[1:]:
        d = np.linalg.norm(path[:, None, :] - part[None, :, :], axis=2)
        k, j = np.unravel_index(int(np.argmin(d)), d.shape)
        loop = np.concatenate([part[j:], part[: j + 1]])  # start and end at part[j]
        path = np.concatenate([path[: k + 1], loop, path[k:]])
    return path


def mask_to_polygon(mask: np.ndarray, min_part_px: float = 4.0, epsilon_px: float = 0.25) -> np.ndarray:
    """Outer contours of a binary mask as ONE polygon (parts joined). Holes are dropped (YOLO-seg has none).

    Contours are traced on the mask upsampled 2x and divided by 2, so the polygon follows pixel EDGES:
    ``rasterize(mask_to_polygon(m))`` gives back ``m`` (IoU 1.0 at epsilon 0). Tracing at 1x follows pixel
    centres and shrinks the mask by half a pixel all around, which costs AP at the 0.9 / 0.95 thresholds.
    """
    m = mask.astype(np.uint8)
    up = cv2.resize(m, (2 * m.shape[1], 2 * m.shape[0]), interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(up, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    parts = []
    for c in contours:
        if cv2.contourArea(c) < 4 * min_part_px:
            continue
        if epsilon_px > 0:
            c = cv2.approxPolyDP(c, 2 * epsilon_px, True)
        c = c.reshape(-1, 2).astype(np.float64) / 2.0
        if len(c) >= 3:
            parts.append(c)
    return join_polygons(parts)
