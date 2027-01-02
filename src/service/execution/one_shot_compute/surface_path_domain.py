"""Build a single-valued planar chart of the visible STL surface."""
from dataclasses import dataclass
from fractions import Fraction
import logging

import numpy as np
from shapely import union_all, set_precision
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import transform as map_geometry
from shapely.strtree import STRtree

from core.contracts.surface_path import PathBoundaryError
from .surface_path_boundary import ARC_STEPS, calibrated_boundary, outward_distance
from .surface_path_predicates import (edge_incidence, inverse_depth_sign,
                                      legal_shared_edge, legal_shared_vertex, shared_vertices,
                                      projected_triangles_meet_on_edge,
                                      exact_triangle_intersection)
from .surface_projection import _distort_normalized

_COS_NORMAL = np.cos(np.deg2rad(20.))
BATCH_SIZE = 8192
MAX_FACES = 100_000
MAX_PAIRS = 1_000_000
MAX_FRAGMENTS = 250_000
MAX_DOMAIN_BYTES = 384 * 1024**2
MAX_BATCH_BYTES = 64 * 1024**2


def polygons(geometry):
    if geometry.is_empty:
        return []
    if geometry.geom_type == "Polygon":
        return [geometry]
    return [polygon for part in getattr(geometry, "geoms", ()) for polygon in polygons(part)]


def _coordinate_count(geometry):
    if geometry.is_empty:
        return 0
    if geometry.geom_type == "Polygon":
        return len(geometry.exterior.coords) + sum(len(r.coords) for r in geometry.interiors)
    if geometry.geom_type in ("LineString", "LinearRing"):
        return len(geometry.coords)
    if geometry.geom_type == "Point":
        return 1
    return sum(_coordinate_count(part) for part in getattr(geometry, "geoms", ()))


def _lower_dimensional_parts(geometry):
    if geometry.is_empty:
        return
    if geometry.geom_type in ("LineString", "Point"):
        yield geometry
        return
    for child in getattr(geometry, "geoms", ()):
        yield from _lower_dimensional_parts(child)


@dataclass
class FacePatch:
    face_id: int
    world: np.ndarray
    camera: np.ndarray
    ray: object
    inverse_depth: np.ndarray
    normal: np.ndarray
    chart: object = None
    inverse: np.ndarray = None

    def weights(self, xy):
        return self.inverse @ np.array([*xy, 1.])

    def lift(self, x, y):
        return np.stack((x, y), axis=-1) / (
            x*self.inverse_depth[0] + y*self.inverse_depth[1] + self.inverse_depth[2]
        )[..., None]


@dataclass
class SurfaceChart:
    domain: object
    ray_domain: object
    patches: list[FacePatch]
    tree: STRtree
    by_face: dict
    transform: np.ndarray
    origin: np.ndarray
    axes: np.ndarray
    min_cosine: float
    tol: float
    grid: float
    allowance: float
    # Complete closed-domain candidate set, including isolated edge/vertex
    # contacts.  The tree indices are aligned with original_patches.
    original_patches: list = None
    original_tree: object = None
    topology: object = None

    def project_chart(self, world):
        camera = np.asarray(world) @ self.transform[:3, :3].T + self.transform[:3, 3]
        return (camera[..., :2] - self.origin) @ self.axes

    def project_ray(self, world):
        camera = np.asarray(world) @ self.transform[:3, :3].T + self.transform[:3, 3]
        return camera[..., :2] / camera[..., 2, None]


@dataclass
class _DomainBudget:
    faces: int = 0
    pairs: int = 0
    fragments: int = 0
    retained_bytes: int = 0
    peak_temporary_bytes: int = 0
    exact_fallbacks: int = 0
    contacts: list = None

    def __post_init__(self):
        if self.contacts is None:
            self.contacts = []

    def check_temporary(self, amount, *, stage="配对", faces=(), coordinates=0):
        amount = int(amount)
        if amount < 0 or amount > MAX_BATCH_BYTES:
            ids = ",".join(map(str, faces)) or "未知"
            raise ValueError(
                f"临时内存预算超限：阶段={stage} 面={ids} 请求={amount}B 上限={MAX_BATCH_BYTES}B "
                f"坐标={coordinates} pairs={self.pairs} fallback={self.exact_fallbacks}。")
        self.peak_temporary_bytes = max(self.peak_temporary_bytes, amount)

    def add_face(self):
        self.faces += 1
        if self.faces > MAX_FACES:
            raise ValueError("射线域候选面超过 100,000，请缩小标注。")

    def _retain(self, amount):
        self.retained_bytes += int(amount)
        if self.retained_bytes > MAX_DOMAIN_BYTES:
            raise ValueError("可见面片及接触证据超过 384 MiB 预算。")

    def add_patch(self, polygon):
        self.fragments += 1
        if self.fragments > MAX_FRAGMENTS:
            raise ValueError("可见面裁剪片数超过预算。")
        self._retain(512 + 16 * len(polygon.exterior.coords)
                     + 16 * sum(len(ring.coords) for ring in polygon.interiors))

    def add_contact(self, face_id, world, camera, geometry):
        self._retain(320 + 16 * len(getattr(geometry, "coords", ())))
        self.contacts.append((face_id, world, camera, geometry))

    def count_pair(self):
        self.pairs += 1
        if self.pairs > MAX_PAIRS:
            raise ValueError("候选面重叠对超过 1,000,000，请缩小标注。")

    def count_fragments(self, geometry):
        for polygon in polygons(geometry):
            self.add_patch(polygon)


def _faces_in_cone(vertices, faces, transform, exterior, budget, check):
    lo_x, lo_y, hi_x, hi_y = exterior.bounds
    cone = np.array([[1, 0, -np.nextafter(lo_x, -np.inf)],
                     [-1, 0, np.nextafter(hi_x, np.inf)],
                     [0, 1, -np.nextafter(lo_y, -np.inf)],
                     [0, -1, np.nextafter(hi_y, np.inf)], [0, 0, 1.]])
    found = []
    for start in range(0, len(faces), BATCH_SIZE):
        check()
        indices = np.asarray(faces[start:start+BATCH_SIZE])
        if indices.ndim != 2 or indices.shape[1] != 3 or not np.issubdtype(indices.dtype, np.integer):
            raise ValueError("工件三角面索引无效。")
        if (indices < 0).any() or (indices >= len(vertices)).any():
            raise ValueError("工件三角面引用了无效顶点。")
        # Convert only this batch. Avoid a full-mesh float64 copy when the STL
        # vertex array is float32 or backed by a mapped buffer.
        world = np.asarray(vertices[indices], dtype=np.float64)
        budget.check_temporary(world.nbytes * 3 + indices.nbytes + len(indices) * 5)
        camera = world @ transform[:3, :3].T + transform[:3, 3]
        if not np.isfinite(camera).all():
            raise ValueError("工件顶点含有无效坐标。")
        signed = camera @ cone.T
        # Include a computed roundoff envelope so exact closed-boundary
        # contacts cannot be lost in a negative last bit of the dot product.
        error = (4 * np.finfo(float).eps) * (np.abs(camera) @ np.abs(cone).T)
        contains = np.all(np.max(signed + error, axis=1) >= 0, axis=1)
        for offset in np.flatnonzero(contains):
            if (offset & 255) == 0:
                check()
            xyz = camera[offset]
            depths = xyz[:, 2]
            if not np.isfinite(xyz).all() or np.any(depths <= 1e-8):
                raise ValueError(f"候选面 {start+offset} 跨越相机平面或深度异常。")
            q = xyz[:, :2] / depths[:, None]
            ray = Polygon(q)
            # Query the closed domain: edge and vertex contacts are evidence,
            # even though they do not provide positive-area support.
            if not ray.intersects(exterior):
                continue
            if not np.isfinite(ray.area) or ray.area <= 1e-20:
                raise ValueError(f"面 {start+offset} 投影退化或与轮廓射线相切。")
            n = np.cross(xyz[1] - xyz[0], xyz[2] - xyz[0])
            length = np.linalg.norm(n)
            if length <= 1e-14:
                raise ValueError(f"面 {start+offset} 退化或与轮廓射线相切。")
            budget.add_face()
            clipped = ray.intersection(exterior)
            # Own only this source triangle, not the complete batch; every
            # connected clipped component for the face shares these arrays.
            world_ref = world[offset].copy()
            camera_ref = xyz.copy()
            pieces = polygons(clipped)
            inv_z = np.linalg.solve(np.column_stack((q, np.ones(3))), 1 / depths)
            for piece in pieces:
                budget.add_patch(piece)
                found.append(FacePatch(start + int(offset), world_ref, camera_ref,
                                       piece, inv_z, n/length))
            # GEOS may return a GeometryCollection with polygonal support plus
            # independent line and point contacts. Retain every component and
            # its face provenance for the depth adjudicator and later review.
            for part in _lower_dimensional_parts(clipped):
                if part.geom_type == "LineString" and part.length == 0:
                    continue
                budget.add_contact(start + int(offset), world_ref, camera_ref, part)
                found.append(FacePatch(start + int(offset), world_ref, camera_ref,
                                       part, inv_z, n/length))
    return found


def _front_patches(patches, budget, check, topology):
    """Conservatively select whole source triangles which have no nearer rival.

    Decisions are made against immutable projected source pieces.  A partly
    occluded triangle is rejected as a whole; coverage below then proves that
    the remaining pieces still support the complete authored region.
    """
    index = STRtree([patch.ray for patch in patches])
    coordinate_counts = [_coordinate_count(patch.ray) for patch in patches]
    hidden = [False] * len(patches)
    boundary_truncations = []
    for left, patch in enumerate(patches):
        check()
        for right in index.query(patch.ray):
            if right <= left:
                continue
            budget.count_pair()
            if budget.pairs % 1024 == 0:
                check()
            if budget.pairs > MAX_PAIRS:
                raise ValueError("候选面重叠对超过预算。")
            other = patches[right]
            if other.face_id == patch.face_id:
                continue
            # Estimate GEOS result and coordinate expansion before entering
            # the native overlay.  Reject a single oversized pair explicitly.
            left_edges = max(1, coordinate_counts[left])
            right_edges = max(1, coordinate_counts[right])
            estimate = 1024 + 64 * (left_edges + right_edges + left_edges * right_edges)
            linear_estimate = 1024 + 64 * (left_edges + right_edges)
            budget.check_temporary(linear_estimate, stage="交集线性预估", faces=(patch.face_id, other.face_id),
                                   coordinates=left_edges + right_edges)
            if estimate > MAX_BATCH_BYTES:
                check()
                same = patch.ray is other.ray or patch.ray.equals_exact(other.ray, 0)
                check()
                if same:
                    estimate = 1024 + 64 * (left_edges + right_edges)
                elif patch.ray.geom_type == "Polygon" and other.ray.geom_type == "Polygon":
                    check()
                    left_convex = patch.ray.equals(patch.ray.convex_hull)
                    right_convex = other.ray.equals(other.ray.convex_hull)
                    check()
                    if left_convex and right_convex:
                        estimate = 1024 + 64 * (left_edges + right_edges)
            budget.check_temporary(estimate, stage="交集预估", faces=(patch.face_id, other.face_id),
                                   coordinates=left_edges + right_edges)
            check()
            if not patch.ray.intersects(other.ray):
                check()
                continue
            check()
            overlap = patch.ray.intersection(other.ray)
            check()
            if overlap.is_empty:
                continue
            # A GEOS result can be larger than the input rings (e.g. a highly
            # fragmented intersection); account for it before materializing
            # coordinate arrays or exact predicates.
            result_coords = _coordinate_count(overlap)
            coordinate_bytes = result_coords * 32
            budget.check_temporary(estimate + coordinate_bytes, stage="交集展开",
                                   faces=(patch.face_id, other.face_id), coordinates=result_coords)
            shared = shared_vertices(patch.world, other.world)
            legal_edge = legal_shared_edge(patch.face_id, other.face_id, shared, topology)
            legal_vertex = bool(len(shared) == 1 and legal_shared_vertex(
                patch.face_id, other.face_id, shared[0], topology))
            shared_ray = None
            vertex_only = False
            original_checked = False
            if legal_edge:
                # Source vertices project identically through either face.
                # Use stored camera vertices to avoid needing a second transform.
                lookup = {tuple(map(float, w)): c for w, c in zip(patch.world, patch.camera)}
                q = [lookup[tuple(map(float, w))][:2] / lookup[tuple(map(float, w))][2]
                     for w in shared]
                shared_ray = LineString(q)
            elif legal_vertex:
                lookup = {tuple(map(float, w)): c for w, c in zip(patch.world, patch.camera)}
                c = lookup[tuple(map(float, shared[0]))]
                shared_ray = Point(c[:2] / c[2])
            if (legal_edge and overlap.area == 0
                    and projected_triangles_meet_on_edge(patch.camera, other.camera, shared)):
                continue
            if (legal_vertex and overlap.geom_type == "Point"
                    and tuple(overlap.coords[0]) == tuple(shared_ray.coords[0])):
                continue
            coeff = patch.inverse_depth - other.inverse_depth

            def verify_original_contact():
                nonlocal original_checked, vertex_only
                if original_checked:
                    return
                original_checked = True
                check()
                budget.check_temporary(estimate + coordinate_bytes + 64 * 1024,
                                       stage="原三角精算", faces=(patch.face_id, other.face_id),
                                       coordinates=result_coords)
                exact_contacts = exact_triangle_intersection(patch.world, other.world)
                budget.exact_fallbacks += 1
                check()
                if exact_contacts is None or not exact_contacts:
                    return
                shared_points = {tuple(Fraction.from_float(float(value)) for value in point)
                                 for point in shared}
                if legal_edge:
                    allowed = len(exact_contacts) == 2 and set(exact_contacts) == shared_points
                elif legal_vertex:
                    allowed = len(exact_contacts) == 1 and exact_contacts[0] in shared_points
                    vertex_only = allowed
                else:
                    allowed = False
                if not allowed:
                    contact = next((point for point in exact_contacts
                                    if point not in shared_points), exact_contacts[0])
                    raise ValueError(
                        f"面 {patch.face_id} 与 {other.face_id} 在原三角形世界位置 {tuple(float(value) for value in contact)} 有未解释的等深接触。")

            def evaluate_part(part, positive_area):
                xy = (np.vstack([np.asarray(ring.coords) for ring in (part.exterior, *part.interiors)])
                      if part.geom_type == "Polygon" else np.asarray(part.coords))
                # Count generated positive-area overlap pieces as fragments; the
                # source pieces were counted when first clipped to E.
                if positive_area:
                    budget.add_patch(part)
                location = tuple(float(value) for value in xy[0])
                distance = xy @ coeff[:2] + coeff[2]
                err = 32*np.finfo(float).eps * (np.abs(xy) @ np.abs(coeff[:2]) + abs(coeff[2]) + 1.)
                ambiguous = not (np.all(distance > err) or np.all(distance < -err))
                if ambiguous:
                    verify_original_contact()
                if np.all(distance > err):
                    signs = [1] * len(xy)
                elif np.all(distance < -err):
                    signs = [-1] * len(xy)
                else:
                    signs = []
                    for index_in_part, q in enumerate(xy):
                        if index_in_part % 256 == 0:
                            check()
                            budget.check_temporary(estimate + coordinate_bytes + 64 * 1024,
                                                   stage="精算回退", faces=(patch.face_id, other.face_id),
                                                   coordinates=result_coords)
                        budget.exact_fallbacks += 1
                        signs.append(inverse_depth_sign(patch.camera, other.camera, q))
                if vertex_only:
                    shared_coordinate = tuple(shared_ray.coords[0])
                    representative = part.representative_point()
                    q_interior = tuple(representative.coords[0])
                    check()
                    budget.exact_fallbacks += 1
                    strict = inverse_depth_sign(patch.camera, other.camera, q_interior)
                    if strict is not None:
                        # Exact source triangles meet only at the shared
                        # vertex, so no other equal-depth or order-switch locus
                        # exists inside their overlap. Rounded GEOS vertices
                        # can straddle that point; retain the certified strict
                        # order and the single source vertex zero only.
                        signs = [0 if tuple(map(float, q)) == shared_coordinate else strict
                                 for q in xy]
                # Certified non-coplanar triangles sharing an edge intersect
                # in depth only on that edge; do not infer this from rounded q.
                # Validate each zero independently.  A shared vertex explains
                # only that point, even when a larger overlap also has strict
                # depth order elsewhere.
                if legal_edge:
                    # Exact binary plane equality at a point in both projected
                    # triangles means both source triangles contain the same
                    # 3-D point; their certified intersection is their shared
                    # source edge, even when GEOS rounded the overlay point.
                    zero_ok = True
                elif legal_vertex:
                    shared_coordinate = tuple(shared_ray.coords[0])
                    zero_ok = all(sign != 0 or tuple(map(float, q)) == shared_coordinate
                                  for sign, q in zip(signs, xy))
                else:
                    zero_ok = False
                if all(sign == 0 for sign in signs):
                    if positive_area or not zero_ok:
                        raise ValueError(f"面 {patch.face_id} 与 {other.face_id} 在射线位置 {location} 等深重叠或独立接触。")
                    return
                if any(s > 0 for s in signs) and any(s < 0 for s in signs):
                    raise ValueError(f"面 {patch.face_id} 与 {other.face_id} 在射线位置 {location} 等深重叠或相互穿插。")
                if any(s == 0 for s in signs) and not zero_ok:
                    raise ValueError(f"面 {patch.face_id} 与 {other.face_id} 在射线位置 {location} 等深重叠或相互穿插。")
                if positive_area:
                    if all(s >= 0 for s in signs) and any(s > 0 for s in signs): hidden[right] = True
                    elif all(s <= 0 for s in signs) and any(s < 0 for s in signs): hidden[left] = True
                    else: raise ValueError(f"面 {patch.face_id} 与 {other.face_id} 等深重叠或相互穿插。")
                elif all(s > 0 for s in signs):
                    boundary_truncations.append((left, right, location))
                elif all(s < 0 for s in signs):
                    boundary_truncations.append((right, left, location))
            area_parts = polygons(overlap)
            for part in area_parts:
                evaluate_part(part, True)
            # Line/point-only components are evidence, but never hide a face.
            def lower_parts(g):
                if g.geom_type in ("LineString", "Point"): return [g]
                return [p for child in getattr(g, "geoms", ()) for p in lower_parts(child)]
            for part in lower_parts(overlap):
                if part.geom_type == "LineString" and part.length == 0: continue
                evaluate_part(part, False)
    for near, far, location in boundary_truncations:
        if (patches[far].ray.area > 0 and not hidden[far]
                and (hidden[near] or patches[near].ray.area == 0)):
            raise ValueError(f"面 {patches[near].face_id} 与 {patches[far].face_id} 在射线位置 {location} 的前片截断可见表皮。")
    return [not value for value in hidden]


def _admissible_parts(regions, error):
    if error == 0:
        return regions, regions
    padding = outward_distance(error + 1e-10)
    inner, outer = [], []
    for polygon in regions:
        narrow = polygon.buffer(-padding, quad_segs=ARC_STEPS)
        wide = polygon.buffer(padding, quad_segs=ARC_STEPS)
        if any(piece.geom_type != "Polygon" or piece.is_empty or
               len(piece.interiors) != len(polygon.interiors) for piece in (narrow, wide)):
            raise ValueError("畸变误差带内的孔或窄颈无法确定。")
        inner.append(narrow)
        outer.append(wide)
    tree = STRtree(outer)
    if any(len(tree.query(item, predicate="intersects")) > 1 for item in outer):
        raise ValueError("不同外环的畸变误差带相交。")
    return inner, outer


def _verify_surface_adjacency(patches, topology, check):
    active_ids = {patch.face_id for patch in patches}
    neighbors = set()
    for incident in topology.values():
        incident_ids = {item[0] for item in incident}
        if len(incident_ids) == 2 and incident_ids <= active_ids:
            neighbors.add(tuple(sorted(incident_ids)))
        elif len(incident_ids) > 2 and incident_ids & active_ids:
            raise ValueError("允许域包含非流形共边。")
    tree = STRtree([patch.ray for patch in patches])
    for i, patch in enumerate(patches):
        check()
        for j in tree.query(patch.ray, predicate="intersects"):
            if j <= i or patches[j].face_id == patch.face_id:
                continue
            other = patches[j]
            contact = patch.ray.intersection(other.ray)
            if contact.length == 0:
                continue
            if (tuple(sorted((patch.face_id, other.face_id))) not in neighbors
                    or np.dot(patch.normal, other.normal) < _COS_NORMAL):
                raise ValueError(f"面 {patch.face_id} 与 {other.face_id} 间有跳层、裂缝或法向突变。")


def _verify_edge_coverage(active, vertices, faces, region, check, topology):
    """Prove that every selected interior mesh edge has its reverse neighbor."""
    active_ids = {patch.face_id for patch in active}
    patch_by_id = {}
    for patch in active:
        patch_by_id.setdefault(patch.face_id, []).append(patch)
    face_domains = {face_id: (parts[0].ray if len(parts) == 1 else
                              union_all([part.ray for part in parts]))
                    for face_id, parts in patch_by_id.items()}
    for face_id in active_ids:
        check()
        world = vertices[faces[face_id]]
        camera = patch_by_id[face_id][0].camera
        ray = camera[:, :2] / camera[:, 2, None]
        for index in range(3):
            a, b = world[index], world[(index + 1) % 3]
            key = tuple(sorted((tuple(a), tuple(b))))
            edge = LineString((ray[index], ray[(index + 1) % 3]))
            if not any(edge.intersects(part.ray) for part in patch_by_id[face_id]):
                continue
            inside = edge.intersection(region)
            if inside.is_empty or inside.length == 0 or region.boundary.covers(inside):
                continue
            incident = topology.get(key, ())
            reverse = [item for item in incident if item[0] != face_id
                       and item[1] == tuple(b) and item[2] == tuple(a)]
            if len(incident) != 2 or len(reverse) != 1:
                raise ValueError(f"面 {face_id} 的轮廓内部边缺少唯一反向邻面，存在缺口、孔洞或非流形接缝。")
            reverse_id = reverse[0][0]
            reverse_domain = face_domains.get(reverse_id)
            covered_by_same_face = (reverse_domain is not None
                                    and reverse_domain.covers(inside))
            if reverse_id not in active_ids or not covered_by_same_face:
                raise ValueError(f"面 {face_id} 的轮廓内部边邻面未入选，存在局部遮挡或跳层。")


def _has_shared_edge_anchor(triangle, xyz, nearby, ray, inverse_depth, rotation):
    normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
    length = np.linalg.norm(normal)
    if length <= 1e-14:
        return False
    normal = rotation @ (normal / length)
    corners = set(map(tuple, triangle))
    for patch in nearby:
        shared = sorted(corners.intersection(map(tuple, patch.world)))
        if (len(shared) != 2 or np.dot(patch.normal, normal) < _COS_NORMAL
                or abs(patch.inverse_depth @ ray - inverse_depth) >
                64*np.finfo(float).eps*max(abs(patch.inverse_depth @ ray), abs(inverse_depth), 1e-300)):
            continue
        a, b = np.asarray(shared)
        direction = b - a
        fraction = np.clip(np.dot(xyz - a, direction) / np.dot(direction, direction), 0, 1)
        if np.linalg.norm(xyz - (a + fraction * direction)) <= 1e-7:
            return True
    return False


def _verify_anchors(anchors, patches, vertices, faces, transform, coeff, check):
    index = STRtree([patch.ray for patch in patches])
    for index_in_boundary, (ring, edge, t, face, xyz, raw) in enumerate(anchors):
        if index_in_boundary % 1024 == 0:
            check()
        camera = xyz @ transform[:3, :3].T + transform[:3, 3]
        if type(face) is not int or not 0 <= face < len(faces) or not np.isfinite(camera).all() or camera[2] <= 0:
            raise PathBoundaryError(f"环 {ring} 边 {edge+1} t={t:g} 的锚点不在有效表皮。", ring, edge, t, t)
        ray = camera[:2] / camera[2]
        forward = ray if coeff is None else _distort_normalized(ray, coeff)
        projected = forward if coeff is None else (None if forward is None else forward[0])
        homogeneous = np.array([*ray, 1.])
        point = Point(ray)
        nearby = [patches[i] for i in index.query(point.buffer(1e-9), predicate="intersects")]
        facing = next((part for part in nearby if part.face_id == face), None)
        near = max((part.inverse_depth @ homogeneous for part in nearby), default=0.)
        depth = 1/camera[2]
        depth_bound = 64*np.finfo(float).eps*max(abs(near), abs(depth), 1e-300)
        if facing is not None:
            on_face = facing.ray.distance(point) <= 1e-9 and abs(depth - facing.inverse_depth @ homogeneous) <= depth_bound
        else:
            # The projection locator can name the neighboring face even when
            # it touches the approved area only along the authored boundary.
            on_face = _has_shared_edge_anchor(vertices[faces[face]], xyz, nearby, homogeneous, depth, transform[:3, :3])
        if (projected is None or np.linalg.norm(projected - raw) > 1e-8
                or not on_face or near - depth > depth_bound):
            raise PathBoundaryError(f"环 {ring} 边 {edge+1} t={t:g} 的锚点无法复核。", ring, edge, t, t)


def build_charts(vertices, faces, snapshot, params, check):
    transform, coeff, regions, anchors, error = calibrated_boundary(snapshot, check)
    insides, outsides = _admissible_parts(regions, error)
    vertices, faces = np.asarray(vertices), np.asarray(faces)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3
            or not len(faces) or not np.issubdtype(faces.dtype, np.integer)):
        raise ValueError("工件缺少有效三角网格。")
    angle = np.deg2rad(params.angle_deg % 360)
    cosine, sine = np.cos(angle), np.sin(angle)
    axes = np.array([[cosine, -sine], [sine, cosine]])
    all_patches_by_ring = []
    charts = []
    budget = _DomainBudget()
    for interior, exterior in zip(insides, outsides):
        source = _faces_in_cone(vertices, faces, transform, exterior, budget, check)
        all_patches_by_ring.append(source)
        source_ids = {patch.face_id for patch in source}
        topology = edge_incidence(vertices, faces, source_ids)
        budget._retain(512 * len(source_ids) + 160 * sum(len(value) for value in topology.values())
                       + 96 * sum(len(value) for value in topology.vertex_edges.values()))
        logging.getLogger(__name__).info("surface-path stage=candidates faces=%d patches=%d", len(source_ids), len(source))
        front = _front_patches(source, budget, check, topology)
        active = []
        for patch, visible in zip(source, front):
            if visible and patch.ray.area > 0:
                active.append(patch)
        if not active:
            raise ValueError("轮廓内部没有可见曲面。")
        missing = exterior.difference(union_all([patch.ray for patch in active]))
        # GEOS overlay can leave a sub-ulp sliver when the inverse-distortion
        # envelope is assembled from adjacent curved-edge chords.  This is
        # only a diagnostic allowance; it never modifies or fills the domain.
        if missing.area > 1e-18:
            raise ValueError("轮廓内部存在未覆盖缺口，没有可见曲面（可能为局部遮挡或跳层）。")
        _verify_edge_coverage(active, vertices, faces, exterior, check, topology)
        _verify_surface_adjacency(active, topology, check)
        min_cosine = min((abs(patch.normal[2]) for patch in active), default=0.)
        if min_cosine < .25:
            raise ValueError("轮廓表面过陡，不能建立无翻折的局部图。")
        max_q = max(abs(value) for value in exterior.bounds) * 2**.5
        ray_allowance = outward_distance(error + 1e-10) if error else 0.
        allowance = max((ray_allowance*(z + max_q*z*z*np.linalg.norm(patch.inverse_depth[:2]))
                         for patch in active for z in (max(patch.camera[:, 2]),)), default=0.)
        if allowance > min(.05, params.row_mm/20, params.step_mm/20):
            raise ValueError("畸变误差带在毫米坐标下超限。")
        # Local coordinates avoid loss of precision on large translations.
        origin = active[0].camera[0, :2]
        span = np.ptp(np.vstack([patch.camera[:, :2] for patch in active]), axis=0)
        tol = max(1e-7, 1e-10 * np.linalg.norm(span))
        grid = tol / 64
        mapped = []
        for patch in active:
            clipped = patch.ray.intersection(interior)
            if clipped.area == 0:
                continue
            budget.count_fragments(clipped)
            full_triangle = (patch.camera[:, :2] - origin) @ axes
            patch.inverse = np.linalg.inv(np.vstack((full_triangle.T, np.ones(3))))
            patch.chart = set_precision(map_geometry(
                lambda x, y, face=patch: tuple(((face.lift(np.asarray(x), np.asarray(y)) - origin) @ axes).T),
                clipped), grid)
            if not patch.chart.is_empty:
                mapped.append(patch)
        geometries = [patch.chart for patch in mapped]
        domain = union_all(geometries, grid_size=grid)
        if (domain.is_empty or len(polygons(domain)) != 1
                or len(polygons(domain)[0].interiors) != len(interior.interiors)
                or sum(poly.area for poly in geometries) - domain.area > max(grid**2, domain.area*1e-10)):
            raise ValueError("局部曲面无法建立单值区域，存在重叠、缺面或孔拓扑变化。")
        by_face_parts = {}
        for patch in mapped:
            by_face_parts.setdefault(patch.face_id, []).append(patch)
        by_face = {}
        for face_id, parts in by_face_parts.items():
            representative = parts[0]
            by_face[face_id] = FacePatch(
                representative.face_id, representative.world, representative.camera,
                union_all([part.ray for part in parts]), representative.inverse_depth,
                representative.normal, union_all([part.chart for part in parts], grid_size=grid),
                representative.inverse)
        original_tree = STRtree([patch.ray for patch in source])
        charts.append(SurfaceChart(domain, interior, mapped, STRtree(geometries),
                                   by_face, transform,
                                   origin, axes, min_cosine, tol, grid, allowance,
                                   source, original_tree, topology))
        logging.getLogger(__name__).info(
            "surface-path stage=complete faces=%d candidates=%d patches=%d pairs=%d fragments=%d retained=%d temporary_peak=%d exact_fallbacks=%d",
            len(source_ids), len(source), len(mapped), budget.pairs, budget.fragments,
            budget.retained_bytes, budget.peak_temporary_bytes, budget.exact_fallbacks)
    grouped = [[] for _ in all_patches_by_ring]
    for anchor in anchors:
        xyz = anchor[4]
        camera = xyz @ transform[:3, :3].T + transform[:3, 3]
        if camera[2] <= 0:
            raise PathBoundaryError(f"环 {anchor[0]} 锚点位于非正深度。", anchor[0], anchor[1], anchor[2], anchor[2])
        ray = Point(camera[:2] / camera[2])
        distances = [region.distance(ray) for region in insides]
        order = np.argsort(distances)
        if len(order) > 1 and distances[order[1]] == distances[order[0]]:
            raise PathBoundaryError(f"环 {anchor[0]} 锚点所属外环不唯一。", anchor[0], anchor[1], anchor[2], anchor[2])
        grouped[int(order[0])].append(anchor)
    for anchor_group, candidates in zip(grouped, all_patches_by_ring):
        if anchor_group:
            _verify_anchors(anchor_group, candidates, vertices, faces, transform, coeff, check)
    return charts
