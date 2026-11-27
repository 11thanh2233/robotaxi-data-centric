"""Shared strict polygon validation, including explicitly retraced export bridges."""
from __future__ import annotations

import math
import numpy as np


def clean_points(points):
    pts = [tuple(map(float, p)) for p in points]
    while len(pts) > 1 and pts[-1] == pts[0]:
        pts.pop()
    return [p for i, p in enumerate(pts) if not i or p != pts[i - 1]]


def polygon_issues(points):
    try:
        pts = clean_points(points)
        if any(len(p) != 2 for p in pts):
            return ["invalid_coordinate_structure"]
    except (TypeError, ValueError):
        return ["invalid_coordinate_structure"]
    if len(pts) < 3:
        return ["fewer_than_3_points"]
    if any(not math.isfinite(v) for p in pts for v in p):
        return ["non_finite_coordinate", "coordinate_out_of_range"]
    issues = []
    if any(v < 0 or v > 1 for p in pts for v in p):
        issues.append("coordinate_out_of_range")
    if len(set(pts)) < 3:
        issues.append("fewer_than_3_unique_points")
    xy = np.array(pts)
    end = np.roll(xy, -1, axis=0)
    area2 = np.sum(xy[:, 0] * end[:, 1] - end[:, 0] * xy[:, 1])
    if abs(area2) <= 1e-14:
        issues.append("zero_area")
    # Export bridges are exactly retraced; crossings away from shared endpoints
    # remain invalid. This is not permission to accept arbitrary self-intersections.
    n = len(pts)
    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    for i in range(n):
        ids = np.arange(i + 2, n - (i == 0))
        if not len(ids):
            continue
        a, b = xy[i], end[i]
        c, d = xy[ids], end[ids]
        o1, o2 = cross(b-a, c-a), cross(b-a, d-a)
        o3, o4 = cross(d-c, a-c), cross(d-c, b-c)
        eps = 1e-12
        proper = (o1 * o2 < -eps**2) & (o3 * o4 < -eps**2)
        def on(p, q, r, orient):
            return (np.abs(orient) <= eps) & np.all((q >= np.minimum(p,r)-eps) & (q <= np.maximum(p,r)+eps), axis=-1)
        touching = on(a,c,b,o1) | on(a,d,b,o2) | on(c,a,d,o3) | on(c,b,d,o4)
        shared = np.all(c == a,axis=1) | np.all(d == a,axis=1) | np.all(c == b,axis=1) | np.all(d == b,axis=1)
        if np.any(proper | (touching & ~shared)):
            issues.append("self_intersection")
            break
    return issues


def parse_polygon(line: str, nc: int = 11):
    fields = line.split()
    if not fields:
        return None, [], "empty_line"
    try:
        cls, values = int(fields[0]), list(map(float, fields[1:]))
    except ValueError:
        return None, [], "non_numeric_label"
    if not 0 <= cls < nc:
        return cls, [], "class_id_out_of_range"
    if len(values) == 4:
        return cls, [], "detection_box_not_polygon (box labels are not allowed)"
    if len(values) < 6 or len(values) % 2:
        return cls, [], "invalid_polygon_coordinate_count"
    points = list(zip(values[::2], values[1::2]))
    return cls, points, ";".join(polygon_issues(points))
