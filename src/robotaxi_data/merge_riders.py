"""Turn separate person + two-wheeler annotations into the competition convention.

Public datasets label a rider and the motorcycle/bicycle as two instances. The competition wants:
  * Motorcyclist (5) / Cyclist (7): ONE mask = every rider on it + the vehicle;
  * Motorcycle (4) / Bicycle (6): a vehicle with no rider;
  * Pedestrian (8): every person not assigned to a vehicle.

Each person goes to at most one vehicle (the best overlap); a vehicle may take several people
(two or three people on one motorbike is common in Vietnam).
"""
from __future__ import annotations

import cv2
import numpy as np

from .classes import CLASS_ID, RIDDEN
from .yolo_seg import Instance, mask_to_polygon, rasterize

PEDESTRIAN = CLASS_ID["Pedestrian"]


def _bbox(poly: np.ndarray) -> tuple[float, float, float, float]:
    return float(poly[:, 0].min()), float(poly[:, 1].min()), float(poly[:, 0].max()), float(poly[:, 1].max())


def rider_score(person: np.ndarray, vehicle: np.ndarray, width: int, height: int, dilate_px: int = 3) -> float:
    """Fraction of the person mask touching the (slightly dilated) vehicle mask, 0 when the geometry says 'not riding'."""
    px0, py0, px1, py1 = _bbox(person)
    vx0, vy0, vx1, vy1 = _bbox(vehicle)
    cx = 0.5 * (px0 + px1)
    # rider: horizontal centre over the vehicle, body above the vehicle bottom, feet not far below the vehicle top
    if not (vx0 <= cx <= vx1) or py0 >= vy0 or py1 < vy0 or py1 > vy1:
        return 0.0
    pm = rasterize([person], width, height)
    vm = rasterize([vehicle], width, height)
    if dilate_px:
        vm = cv2.dilate(vm, np.ones((2 * dilate_px + 1,) * 2, np.uint8))
    p_area = int(pm.sum())
    return float((pm & vm).sum()) / p_area if p_area else 0.0


def associate_riders(persons, vehicles, width, height, min_score=0.05):
    """Return candidate assignments and ambiguous person indices; never human approval."""
    assignments = {i: [] for i in range(len(vehicles))}
    uncertain = []
    for person_index, person in enumerate(persons):
        scores = [rider_score(person, v.poly, width, height) for v in vehicles]
        ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        if not ranked or scores[ranked[0]] < min_score:
            continue
        best = ranked[0]
        if len(ranked) > 1 and scores[ranked[1]] >= max(min_score, scores[best] * .8):
            uncertain.append(person_index)
            continue
        assignments[best].append(person_index)
    return assignments, uncertain


def merge_riders(persons: list[np.ndarray], vehicles: list[Instance], width: int, height: int,
                 min_score: float = 0.05, review_flags: list | None = None) -> list[Instance]:
    """``persons``: pixel polygons. ``vehicles``: instances of class Motorcycle (4) or Bicycle (6).

    Returns the final instances: ridden vehicles, unridden vehicles and pedestrians.
    """
    assignments, uncertain = associate_riders(persons, vehicles, width, height, min_score)
    if review_flags is not None:
        review_flags.extend({"person_index": i, "status": "MANUAL_REVIEW", "reason": "ambiguous_rider_association"} for i in uncertain)
    riders = {i: [persons[j] for j in ids] for i, ids in assignments.items()}
    used_people = {j for ids in assignments.values() for j in ids}
    pedestrians = [p for i, p in enumerate(persons) if i not in used_people]
    out = []
    for i, v in enumerate(vehicles):
        if riders[i]:
            mask = rasterize([v.poly, *riders[i]], width, height)
            out.append(Instance(RIDDEN[v.cls], mask_to_polygon(mask)))
        else:
            out.append(v)
    out.extend(Instance(PEDESTRIAN, p) for p in pedestrians)
    return out
