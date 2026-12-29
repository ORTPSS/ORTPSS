"""Plan and independently validate blockwise scan lines on STL faces."""
from dataclasses import dataclass, field
from fractions import Fraction
from math import ceil, lcm

import numpy as np
from shapely import difference, line_merge
from shapely.geometry import LineString, Point, box

from core.contracts.surface_path import PathBlock, PathSegment, SurfacePath
from .surface_path_boundary import ARC_STEPS, outward_distance
from .surface_path_domain import build_charts, polygons
from .surface_path_events import _project_vertex
from .surface_path_predicates import legal_shared_edge, legal_shared_vertex

MAX_ROWS = 4096
MAX_BLOCKS = 8192
MAX_POINTS = 100000


def lines(geometry):
    if geometry.is_empty:
        return []
    if geometry.geom_type == "LineString":
        return [geometry]
    return [line for part in getattr(geometry, "geoms", ()) for line in lines(part)]


def _row(region, y):
    lo, _, hi, _ = region.bounds
    return lines(line_merge(region.intersection(LineString([(lo-1, y), (hi+1, y)]))))


def _row_intervals(region, y):
    """Return ordered left/right endpoints independent of GEOS line direction."""
    result = []
    for line in _row(region, y):
        coordinates = list(line.coords)
        left, right = min(coordinates, key=lambda p: p[0]), max(coordinates, key=lambda p: p[0])
        result.append((tuple(left), tuple(right)))
    return sorted(result, key=lambda item: item[0][0])


def _reclip_row(component, correction, y, grid, tolerance):
    nominal = _row_intervals(component, y)
    delta = 8 * grid
    scale = max(tolerance, 16 * grid)
    for actual_y in (y, y-delta, y+delta, y-2*delta, y+2*delta):
        original = _row_intervals(component, actual_y)
        candidate = _row_intervals(correction, actual_y)
        if len(nominal) != len(original) or len(original) != len(candidate):
            continue
        close = lambda a, b: all(np.linalg.norm(np.subtract(x, z)) <= scale
                                 for x, z in zip(a, b))
        if all(close(a, b) and close(b, c)
               for a, b, c in zip(nominal, original, candidate)):
            return candidate
    detail = ", ".join(f"[{left[0]:.12g}, {right[0]:.12g}]" for left, right in nominal)
    raise ValueError(f"零余量行 y={y:.12g} mm 区间 {detail} 无法完整校正，已拒绝部分轨迹。")


@dataclass
class _Strip:
    geometry: object
    after: list = field(default_factory=list)
    before: list = field(default_factory=list)


def _supplement(component, centers, step, tol, check):
    """Find terminal and split branches in the sweep between vertex heights."""
    levels = sorted({y for ring in (component.exterior, *component.interiors) for _, y in ring.coords})
    if len(levels) > 8192:
        raise ValueError("排线拓扑事件数超限。")
    x0, _, x1, _ = component.bounds
    nodes, previous = [], []
    for low, high in zip(levels, levels[1:]):
        check()
        if high - low <= tol / 16:
            continue
        strip = [_Strip(part) for part in polygons(component.intersection(box(x0-1, low, x1+1, high)))]
        for item in strip:
            for old in previous:
                if old.geometry.intersection(item.geometry).length > tol:
                    old.after.append(item)
                    item.before.append(old)
        nodes.extend(strip)
        if len(nodes) > 32768:
            raise ValueError("排线分支数超限。")
        previous = strip
    extra = {}
    for start in nodes:
        check()
        if len(start.before) == 1 and len(start.before[0].after) == 1:
            continue
        chain = [start]
        while len(chain[-1].after) == 1 and len(chain[-1].after[0].before) == 1:
            chain.append(chain[-1].after[0])
        lo, hi = start.geometry.bounds[1], chain[-1].geometry.bounds[3]
        available = [float(y) for y in centers if lo < y < hi]
        gaps = []
        if not available:
            gaps.append((lo, hi))
        else:
            if not start.before and available[0]-lo > step/2 + tol:
                gaps.append((lo, available[0]))
            if not chain[-1].after and hi-available[-1] > step/2 + tol:
                gaps.append((available[-1], hi))
            gaps.extend((a, b) for a, b in zip(available, available[1:]) if b-a > step+tol)
        for a, b in gaps:
            divisions = max(1, ceil((b-a)/step))
            for j in range(divisions):
                y = a+(j+.5)*(b-a)/divisions
                part = next((entry for entry in chain if entry.geometry.bounds[1] <= y <= entry.geometry.bounds[3]), None)
                if part is None or not (row := _row(part.geometry, y)):
                    raise ValueError("窄支路无法可靠布行。")
                extra.setdefault(y, []).extend(row)
    return extra


def _segments_on_faces(chart, start, end, kind, step, check, maximum, evidence=None):
    A = tuple(Fraction.from_float(float(v)) for v in start)
    B = tuple(Fraction.from_float(float(v)) for v in end)
    d = (B[0]-A[0], B[1]-A[1])
    if d == (0, 0):
        return [], maximum
    line = LineString((start, end))
    x0, y0, x1, y1 = line.bounds
    search = box(x0-2*chart.grid, y0-2*chart.grid, x1+2*chart.grid, y1+2*chart.grid)
    candidates = [chart.patches[int(i)] for i in chart.tree.query(search, predicate="intersects")]

    def cross(a, b):
        return a[0]*b[1]-a[1]*b[0]

    def weights_at(patch, u):
        tri = [_project_vertex(chart, vertex) for vertex in patch.world]
        v0, v1, v2 = tri
        det = cross((v1[0]-v0[0], v1[1]-v0[1]), (v2[0]-v0[0], v2[1]-v0[1]))
        if det == 0:
            raise ValueError(f"原面 {patch.face_id} 的局部图退化。")
        x = (A[0]+u*d[0]-v0[0], A[1]+u*d[1]-v0[1])
        w1 = cross(x, (v2[0]-v0[0], v2[1]-v0[1]))/det
        w2 = cross((v1[0]-v0[0], v1[1]-v0[1]), x)/det
        return (1-w1-w2, w1, w2)

    intervals, cuts = [], {Fraction(0), Fraction(1)}
    for patch in candidates:
        check()
        wa, wb = weights_at(patch, Fraction(0)), weights_at(patch, Fraction(1))
        lo, hi = Fraction(0), Fraction(1)
        for a, b in zip(wa, wb):
            slope = b-a
            if slope == 0:
                if a < 0: hi = lo
            elif slope > 0: lo = max(lo, -a/slope)
            else: hi = min(hi, -a/slope)
        lo, hi = max(lo, Fraction(0)), min(hi, Fraction(1))
        if lo < hi:
            intervals.append((lo, hi, patch))
            cuts.update((lo, hi))
    ordered, output = sorted(cuts), []
    if evidence is not None:
        evidence({"type": "lead", "kind": kind, "line_start": tuple(map(float, start)),
                  "line_end": tuple(map(float, end)),
                  "origin": tuple(map(float, chart.origin)),
                  "axes": tuple(tuple(map(float, row)) for row in chart.axes),
                  "transform": tuple(tuple(map(float, row)) for row in chart.transform),
                  "candidate_faces": tuple(sorted({patch.face_id for _, _, patch in intervals}))})

    def node(patch, u):
        exact_weights = weights_at(patch, u)
        encoded = tuple(float(value) for value in exact_weights)
        exact_xyz = tuple(sum((exact_weights[i]*Fraction.from_float(float(patch.world[i, k]))
                               for i in range(3)), Fraction(0)) for k in range(3))
        xyz = tuple(float(value) for value in exact_xyz)
        zeros = [i for i, value in enumerate(exact_weights) if value == 0]
        event = None
        if len(zeros) == 1:
            ids = tuple(i for i in range(3) if i != zeros[0])
            edge = tuple(sorted((tuple(map(float, patch.world[ids[0]])),
                                 tuple(map(float, patch.world[ids[1]])))))
            latter = next(i for i, vertex in enumerate(map(tuple, patch.world)) if vertex == edge[1])
            event = {"type": "edge_event", "kind": kind, "u": str(u),
                     "edge_vertices": edge, "edge_parameter": str(exact_weights[latter]),
                     "face_id": patch.face_id}
        return xyz, encoded, event, exact_weights, exact_xyz

    for lo, hi in zip(ordered, ordered[1:]):
        check()
        mid = (lo+hi)/2
        support = [patch for left, right, patch in intervals if left <= mid <= right]
        if not support:
            raise ValueError(f"路径经过原三角网格缺口（精确导线参数 {lo}..{hi}）。")
        if len(support) > 1:
            edge_keys = []
            for candidate in support:
                wa, wb = weights_at(candidate, lo), weights_at(candidate, hi)
                za = [i for i, value in enumerate(wa) if value == 0]
                zb = [i for i, value in enumerate(wb) if value == 0]
                common = set(za).intersection(zb)
                if len(common) != 1:
                    edge_keys = []
                    break
                zero = next(iter(common))
                edge_keys.append(tuple(sorted(tuple(map(float, candidate.world[i]))
                                              for i in range(3) if i != zero)))
            if not edge_keys or len(set(edge_keys)) != 1:
                ids = sorted({item.face_id for item in support})
                raise ValueError(f"导线区间由多个原面重叠支撑：{ids}。")
            # A line coincident with a legal shared edge has one stable owner.
            patch = min(support, key=lambda item: tuple(map(tuple, item.world)))
        else:
            patch = support[0]
        xyz0, _, e0, _, _ = node(patch, lo)
        xyz1, _, e1, _, _ = node(patch, hi)
        if evidence is not None:
            if e0: evidence(e0)
            if e1: evidence(e1)
        distance = float(np.linalg.norm(np.asarray(xyz1)-np.asarray(xyz0)))
        ratio = distance/step
        if not np.isfinite(ratio) or ratio > maximum+1e-12:
            raise ValueError("轨迹点数超过 100,000，请增大点距或拆分轮廓。")
        count = max(1, ceil(ratio-1e-12))
        maximum -= count
        for j in range(count):
            if j % 1024 == 0: check()
            u0 = lo+(hi-lo)*Fraction(j, count)
            u1 = lo+(hi-lo)*Fraction(j+1, count)
            p0, w0, _, ew0, ex0 = node(patch, u0)
            p1, w1, _, ew1, ex1 = node(patch, u1)
            segment = PathSegment(p1, patch.face_id, w0, w1, kind)
            proofs = getattr(chart, "_segment_proofs", None)
            if proofs is None:
                proofs = {}
                chart._segment_proofs = proofs
            proofs[id(segment)] = (tuple(ex0), tuple(ew0), tuple(ex1), tuple(ew1),
                                   tuple(map(float, p0)), tuple(map(float, p1)), w0, w1)
            output.append((p0, segment))
            if evidence is not None:
                evidence({"type": "segment", "kind": kind, "face_id": patch.face_id,
                          "line_u": (str(u0), str(u1)), "start": p0, "end": p1,
                          "start_weights": w0, "end_weights": w1,
                          "exact_start": tuple(map(str, ex0)), "exact_end": tuple(map(str, ex1)),
                          "exact_start_weights": tuple(map(str, ew0)),
                          "exact_end_weights": tuple(map(str, ew1))})
    return output, maximum


def _exact_project(chart, world):
    def F(value):
        return value if isinstance(value, Fraction) else Fraction.from_float(float(value))
    camera = tuple(tuple(sum((F(chart.transform[i, j]) * F(world[k][j])
                              for j in range(3)), F(chart.transform[i, 3]))
                         for i in range(3)) for k in range(2))
    local = tuple(tuple(sum(((camera[k][i] - F(chart.origin[i])) * F(chart.axes[i][j])
                             for i in range(2)), Fraction(0)) for j in range(2)) for k in range(2))
    ray = tuple((camera[k][0] / camera[k][2], camera[k][1] / camera[k][2])
                for k in range(2))
    return local, ray


def _integerize(values):
    """Represent binary-input rationals as integers with one positive scale."""
    scale = 1
    for value in values:
        scale = lcm(scale, value.denominator)
    return tuple(value.numerator * (scale // value.denominator) for value in values), scale


def _projected_support_intervals(chart, p0, p1, check, *, exact=False):
    """Exact binary-input ray intervals where P is supported by source triangles."""
    def F(v): return Fraction.from_float(float(v))
    def camera(world):
        t = chart.transform
        return tuple(sum((F(t[i, j])*F(world[j]) for j in range(3)), F(t[i, 3])) for i in range(3))
    if exact:
        def camera_exact(world):
            return tuple(sum((F(chart.transform[i, j]) * world[j] for j in range(3)),
                             F(chart.transform[i, 3])) for i in range(3))
        c0, c1 = camera_exact(p0), camera_exact(p1)
    else:
        c0, c1 = camera(p0), camera(p1)
    chord, _ = _integerize((*c0, *c1))
    ic0, ic1 = chord[:3], chord[3:]
    if c0[2] <= 0 or c1[2] <= 0:
        return []
    ray = [(v[0]/v[2], v[1]/v[2]) for v in (c0, c1)]
    x0, y0 = np.min(ray, axis=0)
    x1, y1 = np.max(ray, axis=0)
    pad = max(1e-14, 16*np.finfo(float).eps*max(1., abs(x0), abs(y0), abs(x1), abs(y1)))
    query = box(x0-pad, y0-pad, x1+pad, y1+pad)
    patches = chart.original_patches
    tree = chart.original_tree
    active = []
    query_planes = {}
    face_cache = getattr(chart, "_original_face_cache", None)
    if face_cache is None:
        face_cache = {}
        chart._original_face_cache = face_cache
    for raw_index in tree.query(query, predicate="intersects"):
        check()
        patch = patches[int(raw_index)]
        key = (patch.face_id, tuple(tuple(map(float, v)) for v in patch.world))
        plane_data = face_cache.get(key)
        if plane_data is None:
            tri = tuple(camera(v) for v in patch.world)
            a, b, c = tri
            normal = ((b[1]-a[1])*(c[2]-a[2])-(b[2]-a[2])*(c[1]-a[1]),
                      (b[2]-a[2])*(c[0]-a[0])-(b[0]-a[0])*(c[2]-a[2]),
                      (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]))
            d = sum((normal[k]*a[k] for k in range(3)), Fraction(0))
            if d < 0: normal, d = tuple(-v for v in normal), -d
            edge_normals = []
            for edge_index, (left, right) in enumerate(zip(tri, (*tri[1:], tri[0]))):
                edge = (left[1]*right[2]-left[2]*right[1],
                        left[2]*right[0]-left[0]*right[2],
                        left[0]*right[1]-left[1]*right[0])
                sign = sum((edge[k]*tri[(edge_index+2)%3][k] for k in range(3)), Fraction(0))
                if sign < 0: edge = tuple(-v for v in edge)
                edge_normals.append(_integerize(edge)[0])
            plane = _integerize((*normal, d))[0]
            plane_data = (tuple(edge_normals), plane[:3], plane[3])
            if len(face_cache) >= 8192: face_cache.pop(next(iter(face_cache)))
            face_cache[key] = plane_data
        edge_normals, face_normal, plane_d = plane_data
        query_planes[patch.face_id] = (face_normal, plane_d)
        if plane_d == 0: continue
        lo, hi = Fraction(0), Fraction(1)
        h0 = [sum(n[k]*ic0[k] for k in range(3)) for n in edge_normals]
        h1 = [sum(n[k]*ic1[k] for k in range(3)) for n in edge_normals]
        for left, right in zip(h0, h1):
            slope = right-left
            if slope == 0:
                if left < 0:
                    lo, hi = Fraction(1), Fraction(0)
                    break
            elif slope > 0: lo = max(lo, Fraction(-left, slope))
            else: hi = min(hi, Fraction(-left, slope))
        lo, hi = max(Fraction(0), lo), min(Fraction(1), hi)
        if lo <= hi: active.append((lo, hi, patch))

    selected = []
    seen_selected = set()
    for lo, hi, patch in active:
        identity = (patch.face_id, lo, hi)
        if patch.face_id in chart.by_face and lo < hi and identity not in seen_selected:
            seen_selected.add(identity)
            selected.append((lo, hi, patch))
    topology = chart.topology
    def plane(patch):
        return query_planes[patch.face_id]
    def score_ends(rival, owner):
        rival_n, rival_d = plane(rival)
        owner_n, owner_d = plane(owner)
        left = sum(rival_n[k]*ic0[k] for k in range(3))*owner_d
        left -= sum(owner_n[k]*ic0[k] for k in range(3))*rival_d
        right = sum(rival_n[k]*ic1[k] for k in range(3))*owner_d
        right -= sum(owner_n[k]*ic1[k] for k in range(3))*rival_d
        return left, right
    def score_at(ends, u):
        left, right = ends
        return left*(u.denominator-u.numerator)+right*u.numerator
    def equal_contact_is_legal(rival, owner, u):
        shared = sorted(set(map(tuple, rival.world)).intersection(map(tuple, owner.world)))
        if len(shared) == 2:
            return (legal_shared_edge(owner.face_id, rival.face_id, shared, topology)
                    and _shared_edge_at(chart, p0, p1, u, owner, rival))
        if len(shared) == 1 and legal_shared_vertex(owner.face_id, rival.face_id, shared[0], topology):
            vertex_camera = camera(shared[0])
            point = tuple(c0[k]+u*(c1[k]-c0[k]) for k in range(3))
            return (point[2] > 0 and vertex_camera[2] > 0
                    and point[0]/point[2] == vertex_camera[0]/vertex_camera[2]
                    and point[1]/point[2] == vertex_camera[1]/vertex_camera[2])
        return False
    # Keep the original selected-face intervals intact. Compare each competing
    # original interval only where it overlaps a selected support interval.
    comparisons = 0
    for left, right, owner in selected:
        if comparisons % 256 == 0: check()
        for rival_left, rival_right, rival in active:
            comparisons += 1
            if comparisons % 256 == 0: check()
            if rival.face_id == owner.face_id:
                continue
            lo, hi = max(left, rival_left), min(right, rival_right)
            if lo > hi: continue
            ends = score_ends(rival, owner)
            scores = (score_at(ends, lo), score_at(ends, hi))
            if max(scores) > 0:
                raise ValueError(f"原面 {rival.face_id} 在参数 {lo}..{hi} 比选定原面 {owner.face_id} 更近。")
            for u, score in ((lo, scores[0]), (hi, scores[1])):
                if score == 0 and not equal_contact_is_legal(rival, owner, u):
                    raise ValueError(f"原面 {rival.face_id} 在参数 {u} 与选定原面 {owner.face_id} 独立等深接触。")
    return selected


def _shared_edge_at(chart, p0, p1, u, left, right):
    shared = sorted(set(map(tuple, left.world)).intersection(map(tuple, right.world)))
    if len(shared) != 2:
        return False
    def F(v): return v if isinstance(v, Fraction) else Fraction.from_float(float(v))
    def camera(world):
        return tuple(sum((F(chart.transform[i, j])*F(world[j]) for j in range(3)),
                         F(chart.transform[i, 3])) for i in range(3))
    # The rounded P may lie a few ulps off the physical edge. Its ray must
    # still cross the projection of that exact original edge at this parameter.
    c0, c1 = camera(p0), camera(p1)
    e0, e1 = (camera(vertex) for vertex in shared)
    a, b = (e0[0]/e0[2], e0[1]/e0[2]), (e1[0]/e1[2], e1[1]/e1[2])
    edge = (b[0]-a[0], b[1]-a[1])
    def h(c): return edge[0]*(c[1]-a[1]*c[2])-edge[1]*(c[0]-a[0]*c[2])
    h0, h1 = h(c0), h(c1)
    if h0 == h1:
        if h0 != 0: return False
    else:
        crossing = -h0/(h1-h0)
        if crossing != u: return False
    c = tuple(c0[k]+u*(c1[k]-c0[k]) for k in range(3))
    q = (c[0]/c[2], c[1]/c[2])
    denom = edge[0]*edge[0]+edge[1]*edge[1]
    t = ((q[0]-a[0])*edge[0]+(q[1]-a[1])*edge[1])/denom
    return 0 <= t <= 1


class _BoundaryViolation(ValueError):
    pass


def _verify(chart, blocks, params, check, evidence=None, *, block_offset=0):
    total, max_step = 0., 0.
    zero_margin = params.margin_mm == 0
    for index, block in enumerate(blocks):
        block_number = index + block_offset
        previous = np.asarray(block.start)
        if not block.segments:
            raise ValueError("轨迹块缺少正长度扫描段。")
        for number, segment in enumerate(block.segments):
            if number % 1024 == 0:
                check()
            current = np.asarray(segment.end)
            geometry = chart.by_face[segment.face_id]
            if isinstance(geometry, (list, tuple)):
                geometry = geometry[0]
            weights0, weights1 = map(np.asarray, (segment.start_weights, segment.end_weights))
            xyz = np.stack((previous, current))
            weights = np.stack((weights0, weights1))
            proof = getattr(chart, "_segment_proofs", {}).pop(id(segment), None)
            if proof is None:
                raise ValueError(f"路径块 {block_number+1} 第 {number+1} 段缺少原面精确编码证据。")
            exact0, exact_w0, exact1, exact_w1, encoded0, encoded1, rn_w0, rn_w1 = proof
            if (any(value < 0 for value in exact_w0+exact_w1)
                    or sum(exact_w0, Fraction(0)) != 1 or sum(exact_w1, Fraction(0)) != 1):
                raise ValueError(f"路径块 {block_number+1} 第 {number+1} 段的原面精确重心不在闭三角形内。")
            if (tuple(map(float, previous)) != encoded0 or tuple(map(float, current)) != encoded1
                    or tuple(map(float, weights0)) != rn_w0 or tuple(map(float, weights1)) != rn_w1
                    or any(float(value) != rounded for value, rounded in zip(exact0, encoded0))
                    or any(float(value) != rounded for value, rounded in zip(exact1, encoded1))
                    or any(float(value) != rounded for value, rounded in zip(exact_w0, rn_w0))
                    or any(float(value) != rounded for value, rounded in zip(exact_w1, rn_w1))):
                raise ValueError(f"路径块 {block_number+1} 第 {number+1} 段的实际点序不是原面节点的规定舍入值。")
            residual = weights @ geometry.world - xyz
            for exact_xyz, exact_weights, encoded_xyz, encoded_weights in (
                    (exact0, exact_w0, encoded0, rn_w0), (exact1, exact_w1, encoded1, rn_w1)):
                for k in range(3):
                    actual = sum((Fraction.from_float(encoded_weights[j]) *
                                  Fraction.from_float(float(geometry.world[j, k])) for j in range(3)),
                                 Fraction(0)) - Fraction.from_float(encoded_xyz[k])
                    bound = abs(Fraction.from_float(encoded_xyz[k])-exact_xyz[k]) + sum(
                        (abs(Fraction.from_float(encoded_weights[j])-exact_weights[j]) *
                         abs(Fraction.from_float(float(geometry.world[j, k]))) for j in range(3)), Fraction(0))
                    if abs(actual) > bound:
                        raise ValueError(f"路径块 {block_number+1} 第 {number+1} 段的舍入重建误差超界。")
            size = float(np.linalg.norm(current-previous))
            planar = chart.project_chart(xyz)
            chord = LineString(planar)
            ray_chord = LineString(chart.project_ray(xyz))
            # The exact rational cut proves both endpoints are in this source
            # triangle. Barycentric coordinates vary affinely along S, so the
            # complete segment is supported; `xyz` is the published binary64 P.
            on_face = bool(np.min(weights) >= 0)
            location = f"路径块 {block_number+1} 第 {number+1} 段（面 {segment.face_id}）"
            if (not np.isfinite(xyz).all() or np.min(weights) < -1e-8
                    or not np.allclose(weights.sum(axis=1), 1., atol=1e-10, rtol=0)
                    or np.max(np.abs(residual)) > chart.tol or not 0 < size <= params.step_mm+chart.tol
                    or not on_face):
                raise ValueError(f"{location}未通过贴面复核：residual={np.max(np.abs(residual)):.3g}, "
                                 f"weights={weights.tolist()}, endpoints={xyz.tolist()}, on_face={on_face}。")
            exact_support = _projected_support_intervals(
                chart, exact0, exact1, check, exact=True)
            exact_declared = next((patch for _, _, patch in exact_support
                                   if patch.face_id == segment.face_id), None)
            if exact_declared is None:
                raise ValueError(f"{location}的原面精确段未由声明面支撑。")
            exact_cuts = sorted({Fraction(0), Fraction(1),
                                 *(u for lo, hi, _ in exact_support for u in (lo, hi))})
            for lo, hi in zip(exact_cuts, exact_cuts[1:]):
                mid = (lo + hi) / 2
                faces_here = {patch.face_id: patch for a, b, patch in exact_support
                              if a <= mid <= b}
                if segment.face_id not in faces_here:
                    raise ValueError(f"{location}的原面精确段未由声明面完整支撑。")
                if len(faces_here) > 1:
                    owner = faces_here[segment.face_id]
                    if not all(_shared_edge_at(chart, exact0, exact1, edge_u,
                                               owner, other)
                               for edge_u in (lo, hi)
                               for other in faces_here.values() if other.face_id != segment.face_id):
                        raise ValueError(f"{location}的原面精确段进入独立表面。")
            support = _projected_support_intervals(
                chart, previous, current, check)
            declared_patch = next((patch for _, _, patch in support
                                   if patch.face_id == segment.face_id), None)
            if declared_patch is None:
                raise ValueError(f"{location}的实际点序 P 未由声明原面支撑。")
            cuts = sorted({Fraction(0), Fraction(1), *(u for lo, hi, _ in support for u in (lo, hi))})
            supported_declared = False
            prior = None
            covered_to = Fraction(0)
            for lo, hi in zip(cuts, cuts[1:]):
                mid = (lo+hi)/2
                active_by_face = {}
                for a, b, patch in support:
                    if a <= mid <= b:
                        active_by_face.setdefault(patch.face_id, patch)
                active = list(active_by_face.values())
                if not active or lo > covered_to:
                    raise ValueError(f"{location}的实际点序 P 在参数 {lo}..{hi} 无最近三角面支撑。")
                if segment.face_id in active_by_face:
                    supported_declared = True
                if segment.face_id not in active_by_face:
                    # A rounded chord may leave its declared face only at one
                    # endpoint, through that face's actual shared edge.
                    boundary = hi if lo == 0 and hi < 1 else lo if hi == 1 and lo > 0 else None
                    owner = declared_patch
                    neighbor = active[0]
                    shared = set(map(tuple, owner.world)).intersection(map(tuple, neighbor.world))
                    if boundary is None or len(shared) != 2 or not _shared_edge_at(
                            chart, previous, current, boundary, owner, neighbor):
                        raise ValueError(f"{location}的实际点序 P 中途离开声明面。")
                    endpoint_weights = exact_w0 if lo == 0 else exact_w1
                    opposite = next(i for i, vertex in enumerate(map(tuple, owner.world))
                                    if vertex not in shared)
                    if endpoint_weights[opposite] != 0:
                        raise ValueError(f"{location}的外溢端点精确重心不在实际共边上。")
                if len(active) > 1:
                    owner = active_by_face.get(segment.face_id)
                    if owner is None or not all(
                            _shared_edge_at(chart, previous, current, lo, owner, item)
                            and _shared_edge_at(chart, previous, current, hi, owner, item)
                            for item in active if item.face_id != segment.face_id):
                        raise ValueError(f"{location}的实际点序 P 同时进入独立表面。")
                current_patch = active_by_face.get(segment.face_id, active[0])
                if prior is not None and prior.face_id != current_patch.face_id:
                    boundary = lo
                    if not _shared_edge_at(chart, previous, current, boundary, prior, current_patch):
                        raise ValueError(f"{location}的实际点序 P 跨面时未经过共同原边。")
                prior = current_patch
                covered_to = max(covered_to, hi)
            if covered_to != 1 or not supported_declared:
                raise ValueError(f"{location}的实际点序 P 未由声明原面和真实邻面连续支撑。")
            if evidence is not None:
                evidence({"type": "support_intervals", "block": block_number, "segment": number,
                          "intervals": tuple((str(lo), str(hi), patch.face_id)
                                             for lo, hi, patch in support)})
            exact_local, exact_ray = _exact_project(chart, (exact0, exact1))
            exact_chord = LineString([[float(value) for value in point] for point in exact_local])
            exact_ray_chord = LineString([[float(value) for value in point] for point in exact_ray])
            if (not chart.ray_domain.covers(ray_chord)
                    or not chart.ray_domain.covers(exact_ray_chord)):
                raise _BoundaryViolation(f"{location}超出原轮廓的允许域。")
            if not chart.domain.covers(exact_chord):
                raise ValueError(f"{location}原面精确段超出原可磨域。")
            if not chart.domain.covers(chord):
                if zero_margin:
                    raise _BoundaryViolation(f"{location}的实际点序 P 越过零余量边界。")
                raise ValueError(f"{location}未达到边界余量。")
            if (not zero_margin and
                    (chart.domain.boundary.distance(chord) < params.margin_mm
                     or chart.domain.boundary.distance(exact_chord) < params.margin_mm)):
                raise ValueError(f"{location}未达到边界余量。")
            previous = current
            if evidence is not None:
                evidence({"type": "published_segment", "block": block_number, "segment": number,
                          "face_id": segment.face_id, "start": tuple(map(float, xyz[0])),
                          "end": tuple(map(float, xyz[1])),
                          "start_weights": tuple(map(float, weights0)),
                          "end_weights": tuple(map(float, weights1)), "kind": segment.kind})
            total += size
            max_step = max(max_step, size)
    return total, max_step


def _scan_chart(chart, components, params, check, remaining, row_limit, block_limit, *, correction=None, evidence=None,
                block_offset=0):
    row_count = 0
    chart_blocks = []
    total, longest = 0., 0.

    def finish_block(start, segments):
        nonlocal total, longest
        if not segments:
            return
        block = PathBlock(start, tuple(segments))
        length, largest = _verify(chart, (block,), params, check, evidence,
                                 block_offset=block_offset+len(chart_blocks))
        chart_blocks.append(block)
        total += length
        longest = max(longest, largest)

    for component in components:
        _, lo, _, hi = component.bounds
        step = params.row_mm*chart.min_cosine
        ratio = (hi-lo)/step
        if not np.isfinite(ratio) or ratio > row_limit-row_count:
            raise ValueError("预计行数超限，请增大行距或拆分轮廓。")
        n = max(1, ceil(ratio - 1e-12))
        centers = lo + (np.arange(n)+.5)*(hi-lo)/n
        extra = _supplement(component, centers, step, chart.tol, check)
        rows = {float(y): _row(component, float(y)) for y in centers}
        for y, items in extra.items():
            if y not in rows:
                rows[y] = items
        row_count += len(rows)
        if row_count > row_limit:
            raise ValueError("补行后超出行数预算。")
        start, segments = None, []
        last_xy = None
        for row_no, row in enumerate(sorted(rows)):
            check()
            if correction is not None:
                intervals = _reclip_row(component, correction, row, chart.grid, chart.tol)
            else:
                intervals = sorted(
                    ((tuple(min(item.coords, key=lambda p: p[0])),
                      tuple(max(item.coords, key=lambda p: p[0]))) for item in rows[row]),
                    key=lambda item: item[0][0])
            if row_no % 2:
                intervals.reverse()
            for j, (a, b) in enumerate(intervals):
                if row_no % 2:
                    a, b = b, a
                # chart.tol is a geometric comparison tolerance, not a license
                # to omit a positive length interval from the approved domain.
                if tuple(a) == tuple(b):
                    continue
                if evidence is None:
                    scan, remaining = _segments_on_faces(chart, a, b, "scan", params.step_mm, check, remaining)
                else:
                    scan, remaining = _segments_on_faces(chart, a, b, "scan", params.step_mm, check, remaining, evidence)
                if not scan:
                    # Every positive-length row interval from the approved domain
                    # must have surface support and produce a scan segment.  Quietly
                    # skipping it can publish a path with an unreported hole.
                    raise ValueError("原轮廓扫描区间无法生成有效曲面段，已拒绝部分轨迹。")
                turn = []
                if segments and j == 0:
                    last = last_xy
                    beginning = scan[0][0]
                    close = (tuple(last) == tuple(a)
                             and tuple(segments[-1].end) == tuple(beginning))
                    if not close and (np.linalg.norm(np.subtract(last, a)) <= 2*params.row_mm
                                      and component.covers(LineString([last, a]))):
                        if evidence is None:
                            trial, allowance = _segments_on_faces(chart, last, a, "turn", params.step_mm, check, remaining)
                        else:
                            trial, allowance = _segments_on_faces(chart, last, a, "turn", params.step_mm, check, remaining, evidence)
                        distance = sum(np.linalg.norm(np.subtract(piece.end, first)) for first, piece in trial)
                        if distance <= 2*params.row_mm and trial:
                            turn, remaining = trial, allowance
                        else:
                            proofs = getattr(chart, "_segment_proofs", {})
                            for _, piece in trial:
                                proofs.pop(id(piece), None)
                    if not turn and not close:
                        finish_block(start, segments)
                        start, segments = None, []
                elif segments:
                    finish_block(start, segments)
                    start, segments = None, []
                if start is None:
                    if remaining < 1 or len(chart_blocks) >= block_limit:
                        raise ValueError("轨迹块或点数超限。")
                    start = scan[0][0]
                    remaining -= 1
                segments.extend(piece for _, piece in (*turn, *scan))
                last_xy = b
        if segments:
            finish_block(start, segments)
    return chart_blocks, row_count, remaining, total, longest


def plan_surface_path(vertices, faces, snapshot, params, check_cancelled=None, *, report_progress=None,
                      event_sink=None):
    """Generate unconnected blocks, each entirely on the approved surface."""
    check = check_cancelled or (lambda: None)
    charts = build_charts(vertices, faces, snapshot, params, check)
    report = report_progress or (lambda _value: None)
    # Evidence is an audit of a completed result. A zero-margin correction can
    # discard a fully checked first attempt, and cancellation can abort any
    # attempt, so keep records private until the whole plan returns successfully.
    staged_events = [] if event_sink is not None else None
    evidence = staged_events.append if staged_events is not None else None
    report(.45)
    blocks, total, longest, row_count, clipped = [], 0., 0., 0, 0
    remaining = MAX_POINTS
    attempt_count = 0
    reclip_count = 0
    for chart_index, chart in enumerate(charts):
        check()
        margin = outward_distance(params.margin_mm + 4*chart.grid) if params.margin_mm else 0.
        allowed = chart.domain.buffer(-margin, quad_segs=ARC_STEPS) if margin else chart.domain
        components = sorted(polygons(allowed), key=lambda item: item.bounds)
        clipped += abs(1-len(components))
        if not components:
            continue
        report(.45 + .4*(chart_index + .5)/len(charts))
        limits = (remaining, MAX_ROWS-row_count, MAX_BLOCKS-len(blocks))
        evidence_mark = len(staged_events) if staged_events is not None else 0
        attempt_count += 1
        try:
            chart_blocks, rows, allowance, length, largest = _scan_chart(
                chart, components, params, check, *limits, evidence=evidence,
                block_offset=len(blocks))
        except _BoundaryViolation:
            if params.margin_mm != 0:
                raise
            if staged_events is not None:
                del staged_events[evidence_mark:]
            reclip_count += 1
            attempt_count += 1
            proofs = getattr(chart, "_segment_proofs", {})
            # The first scan is fully inside this try: a completed block can
            # discover a boundary violation during its immediate verification.
            # Discard all unconsumed proof records before rebuilding the path.
            proofs.clear()
            inset = chart.domain.buffer(-outward_distance(4*chart.grid), join_style="mitre")
            chart_blocks, rows, allowance, length, largest = _scan_chart(
                chart, components, params, check, *limits, correction=inset,
                    evidence=evidence, block_offset=len(blocks))
        remaining = allowance
        row_count += rows
        total += length
        longest = max(longest, largest)
        blocks.extend(chart_blocks)
    if not blocks:
        if clipped and params.margin_mm > 0:
            raise ValueError("内缩后没有可用区域，请减小边界余量或修正标注。")
        raise ValueError("无可用轨迹，请检查轮廓、内缩量与行距。")
    result = SurfacePath(tuple(blocks), row_count, MAX_POINTS-remaining, total, longest,
                         max(chart.allowance for chart in charts), clipped)
    if event_sink is not None:
        event_sink({"type": "attempt", "attempt_id": attempt_count,
                    "reclip_count": reclip_count, "status": "validated",
                    "blocks": len(result.blocks),
                    "segments": result.point_count-len(result.blocks)})
        check()
        for item in staged_events:
            event_sink(item)
    return result
