"""Validate image rings and bound their calibrated inverse curves."""
from dataclasses import dataclass
from math import cos, hypot, inf, nextafter, pi

import numpy as np
from shapely.geometry import LinearRing, Polygon
from shapely.strtree import STRtree

from core.contracts.surface_path import PathBoundaryError
from core.contracts.surface_projection import scene_distortion_coefficients
from .surface_projection import _undistort_normalized, _validate_camera

ARC_STEPS = 16
_OUTWARD = 1 / cos(pi / (4 * ARC_STEPS))


def outward_distance(radius):
    return nextafter(radius * _OUTWARD, inf)


@dataclass(frozen=True)
class _Interval:
    lo: float
    hi: float

    @staticmethod
    def bound(lo, hi):
        return _Interval(nextafter(float(lo), -inf), nextafter(float(hi), inf))

    def __add__(self, other):
        other = _interval(other)
        return self.bound(self.lo + other.lo, self.hi + other.hi)

    __radd__ = __add__

    def __neg__(self):
        return _Interval(-self.hi, -self.lo)

    def __sub__(self, other):
        return self + -_interval(other)

    def __mul__(self, other):
        other = _interval(other)
        values = (self.lo * other.lo, self.lo * other.hi, self.hi * other.lo, self.hi * other.hi)
        return self.bound(min(values), max(values))

    __rmul__ = __mul__

    def __truediv__(self, other):
        if other.lo <= 0:
            raise ValueError("畸变分母无法证明为正。")
        return self * self.bound(1 / other.hi, 1 / other.lo)

    @property
    def magnitude(self):
        return max(abs(self.lo), abs(self.hi))

    def square(self):
        lower = 0. if self.lo <= 0 <= self.hi else min(self.lo**2, self.hi**2)
        return self.bound(lower, self.magnitude**2)


def _interval(value):
    return value if isinstance(value, _Interval) else _Interval(float(value), float(value))


def _distortion(x, y, coeff):
    k1, k2, p1, p2, k3, k4, k5, k6 = coeff
    xx, yy = x.square(), y.square()
    r = xx + yy
    r2 = r.square()
    numerator = 1 + r * (k1 + r * (k2 + r * k3))
    denominator = 1 + r * (k4 + r * (k5 + r * k6))
    radial = numerator / denominator
    slope = ((k1 + 2*k2*r + 3*k3*r2) * denominator
             - numerator * (k4 + 2*k5*r + 3*k6*r2)) / denominator.square()
    cross = 2*x*y*slope + 2*p1*x + 2*p2*y
    return ((x*radial + 2*p1*x*y + p2*(r + 2*xx), y*radial + p1*(r + 2*yy) + 2*p2*x*y),
            (radial + 2*xx*slope + 2*p1*y + 6*p2*x, cross,
             radial + 2*yy*slope + 6*p1*y + 2*p2*x))


def _inverse_box(raw, solved, coeff):
    target_lo, target_hi = raw.min(axis=0), raw.max(axis=0)
    lo, hi = solved.min(axis=0), solved.max(axis=0)
    size = np.maximum(hi - lo, 1e-4)
    for fraction in (.02, .05, .12, .3):
        limits = np.stack((lo - fraction*size, hi + fraction*size))
        try:
            _, (a, b, d) = _distortion(*[_Interval(*pair) for pair in limits.T], coeff)
            lower = nextafter(min(a.lo, d.lo) - b.magnitude, -inf)
            if not 0 < lower < inf:
                continue
            separated = True
            for axis in (0, 1):
                for edge in (0, 1):
                    bounds = np.linspace(*limits[:, 1-axis], 33)
                    for first, last in zip(bounds, bounds[1:]):
                        args = [_interval(limits[edge, axis]), _Interval(first, last)]
                        if axis == 1:
                            args.reverse()
                        value = _distortion(*args, coeff)[0][axis]
                        separated &= (value.hi < target_lo[axis] if edge == 0 else value.lo > target_hi[axis])
            if separated:
                return limits, lower
        except (OverflowError, ValueError):
            continue
    raise ValueError("无法证明该轮廓范围内的畸变反解单值，请缩小轮廓或核对标定。")


def _ray_ring(raw, vertices, coeff, limits, lower, budget, check):
    output = []
    max_error = 0.

    def append_edge(p0, p1, q0, q1, depth):
        nonlocal max_error
        check()
        budget[0] += 1
        if budget[0] > 40000:
            raise ValueError("畸变边界细分达到预算。")
        if not np.all((limits[0] <= q0) & (q0 <= limits[1]) & (limits[0] <= q1) & (q1 <= limits[1])):
            raise ValueError("畸变反解弦离开认证范围。")
        box = [_Interval(min(a, b), max(a, b)) for a, b in zip(q0, q1)]
        _, (a, b, d) = _distortion(*box, coeff)
        dx, dy = (_interval(v) - u for u, v in zip(q0, q1))
        px, py = (_interval(v) - u for u, v in zip(p0, p1))
        derivative = hypot((a*dx + b*dy - px).magnitude, (b*dx + d*dy - py).magnitude)
        endpoint_error = 0.
        for p, q in ((p0, q0), (p1, q1)):
            values, _ = _distortion(*map(_interval, q), coeff)
            endpoint_error = max(endpoint_error, hypot(*[(v - t).magnitude for v, t in zip(values, p)]))
        error = nextafter((endpoint_error + derivative/2) / lower, inf)
        if error <= 1e-6:
            max_error = max(max_error, error)
            output.append(q0)
            return
        if depth == 12:
            raise ValueError("畸变边界误差带无法收敛。")
        mid = (p0 + p1) / 2
        point = _undistort_normalized(mid, coeff)
        if point is None:
            raise ValueError("畸变边界中间点无法反解。")
        append_edge(p0, mid, q0, point, depth + 1)
        append_edge(mid, p1, point, q1, depth + 1)

    for index in range(len(raw)):
        other = (index + 1) % len(raw)
        try:
            append_edge(raw[index], raw[other], vertices[index], vertices[other], 0)
        except ValueError as error:
            raise ValueError(f"原图边 {index + 1}：{error}") from error
    return output, max_error


def _polygons(rings):
    outer, inner = [], []
    for ring_id, role, coordinates in rings:
        line = LinearRing(coordinates)
        polygon = Polygon(line)
        if not line.is_simple or not polygon.is_valid or polygon.area <= 0:
            raise PathBoundaryError(f"环 {ring_id} 自交、相切或面积为零。", ring_id)
        (outer if role == "outer" else inner).append((ring_id, polygon))
    if not outer:
        raise ValueError("轮廓没有外环。")
    holes = [[] for _ in outer]
    for group in (outer, inner):
        indexer = STRtree([polygon for _, polygon in group])
        for index, (name, polygon) in enumerate(group):
            overlaps = indexer.query(polygon, predicate="intersects")
            if any(other < index for other in overlaps):
                raise PathBoundaryError(f"环 {name} 与同角色环重叠、相切或嵌套。", name)
    outer_tree = STRtree([polygon for _, polygon in outer])
    for name, hole in inner:
        parents = [i for i in outer_tree.query(hole) if outer[i][1].contains_properly(hole)]
        if len(parents) != 1:
            raise PathBoundaryError(f"孔 {name} 未严格落入一个外环。", name)
        holes[parents[0]].append(hole.exterior.coords)
    return [Polygon(polygon.exterior.coords, holes[i]) for i, (_, polygon) in enumerate(outer)]


def calibrated_boundary(snapshot, check):
    camera = snapshot["camera"]
    k, transform = _validate_camera(camera["K"], camera["T_camera_from_workpiece"])
    coeff = scene_distortion_coefficients(camera)
    coeff = np.pad(coeff, (0, 8-len(coeff))) if coeff is not None and any(coeff) else None
    raw, ranges, anchors = [], [], []
    seen_ids = set()
    count = 0
    width, height = snapshot["image_size"]
    for ring in snapshot["rings"]:
        name, role = ring["id"], ring["role"]
        pixels = np.asarray(ring["pixels"], dtype=float)
        if (name in seen_ids or role not in ("outer", "inner") or ring["status"] != "valid_closed"
                or pixels.ndim != 2 or pixels.shape[1] != 2 or len(pixels) < 3
                or len(set(map(tuple, pixels))) != len(pixels)
                or not np.isfinite(pixels).all() or np.any(pixels < 0)
                or np.any(pixels >= [width, height])):
            raise PathBoundaryError(f"环 {name} 无法作为闭合缺陷边界，请修正后重新贴面。", name)
        seen_ids.add(name)
        raw.append((name, role, pixels))
        values = ring["anchors"]
        count += len(values) + len(ring["intervals"])
        if count > 40000:
            raise ValueError("轮廓有效段或锚点超过预算。")
        progress = {}
        for index, lo, hi in ring["intervals"]:
            if type(index) is not int or not 0 <= index < len(pixels):
                raise PathBoundaryError(f"环 {name} 的边序号无效。", name)
            if lo != progress.get(index, 0.) or not lo < hi <= 1.:
                raise PathBoundaryError(f"环 {name} 第 {index + 1} 条边的贴面段不连续。", name, index)
            progress[index] = hi
        missing = next((i for i in range(len(pixels)) if progress.get(i) != 1), None)
        if missing is not None:
            raise PathBoundaryError(f"环 {name} 存在未完成的边，请重新贴面。", name, missing)
        points = {}
        for index, t, face, x, y, z in values:
            check()
            if type(index) is not int or index not in progress or not 0 <= t <= 1 or (index, t) in points:
                raise PathBoundaryError(f"环 {name} 的命中锚点顺序或参数无效。", name)
            points[index, t] = xyz = np.array((x, y, z))
            pixel = (1-t)*pixels[index] + t*pixels[(index+1) % len(pixels)]
            anchors.append((name, index, t, face, xyz, (pixel - k[:2, 2]) / k.diagonal()[:2]))
        for index in progress:
            end, start = points.get((index, 1)), points.get(((index+1) % len(pixels), 0))
            if end is None or start is None or np.linalg.norm(end - start) > 1e-7:
                raise PathBoundaryError(f"环 {name} 第 {index + 1} 条边的接头缺失或不一致。", name, index)
        ranges.append((name, role, (pixels - k[:2, 2]) / k.diagonal()[:2]))
    _polygons(raw)
    if coeff is None:
        return transform, coeff, _polygons(ranges), anchors, 0.
    solved = []
    for name, role, pixels in ranges:
        rays = [_undistort_normalized(point, coeff) for point in pixels]
        if any(point is None for point in rays):
            raise ValueError(f"环 {name} 顶点无法反解畸变。")
        solved.append(np.asarray(rays))
    limits, lower = _inverse_box(np.vstack([item[2] for item in ranges]), np.vstack(solved), coeff)
    rings = []
    errors = []
    budget = [0]
    for (name, role, pixels), q in zip(ranges, solved):
        try:
            ray, error = _ray_ring(pixels, q, coeff, limits, lower, budget, check)
        except ValueError as error:
            raise ValueError(f"环 {name}：{error}") from error
        rings.append((name, role, ray))
        errors.append(error)
    return transform, coeff, _polygons(rings), anchors, max(errors)
