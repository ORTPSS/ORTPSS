"""Numerical acceptance fixtures for the surface planning contract."""
import json
from pathlib import Path

import numpy as np
import pytest
import trimesh

from core.contracts.surface_path import PathBoundaryError, PathParameters, projection_snapshot
from service.execution.one_shot_compute.surface_projection import project_scene

pytest.importorskip("shapely", minversion="2.1.2")
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from service.execution.one_shot_compute import surface_path


FIXTURE = Path(__file__).parent / "fixtures" / "surface_projection"
OUTLINE = [(-30, -20), (30, -20), (30, 20), (-30, 20)]
HOLE = [(-5, -8), (5, -8), (5, 8), (-5, 8)]
SWEEP = PathParameters(10, 5, 0)


def _scene(*, name="plane", rings=(), coefficients=None):
    path = FIXTURE / ("scene.json" if name == "plane" else "cylinder_scene.json")
    scene = json.loads(path.read_text(encoding="utf-8"))
    mesh = trimesh.load_mesh(FIXTURE / f"{name}.stl", process=False)
    if coefficients is not None:
        scene["camera"].update(distortion_model="brown_conrady", distortion_coefficients=coefficients)
    annotation = scene["annotations"][-1]
    annotation["closed"] = True
    annotation["rings"] = [
        {"id": f"ring-{i}", "role": role, "pixels": [list(point) for point in pixels]}
        for i, (role, pixels) in enumerate(rings)
    ]
    return scene, mesh


def _pixels(outline):
    return [(320 + 1.4*x, 240 + 1.4*y) for x, y in outline]


def _capture(scene, mesh):
    result = project_scene(mesh.vertices, mesh.faces, scene)
    return projection_snapshot(scene, result["contours"][0], "signature", "request",
                               result["algorithm_version"])


def _edges(path):
    for block in path.blocks:
        start = np.array(block.start)
        for segment in block.segments:
            end = np.array(segment.end)
            yield start, end, segment
            start = end


def test_plane_hole_reference_with_unwelded_faces():
    scene, mesh = _scene(rings=[("outer", _pixels(OUTLINE)), ("inner", _pixels(HOLE))])
    snapshot = _capture(scene, mesh)
    path = surface_path.plan_surface_path(mesh.vertices, mesh.faces, snapshot, SWEEP)
    assert (path.rows, len(path.blocks), path.point_count) == (4, 3, 55)
    assert path.length_mm == pytest.approx(250, abs=1e-7)
    assert path.blocks[0].start == pytest.approx((-30, -15, 0))
    walks = [(a, b) for a, b, s in _edges(path) if s.kind == "turn"]
    assert len(walks) == 6
    assert all(abs(a[0]) == pytest.approx(30) and a[0] == pytest.approx(b[0]) for a, b in walks)
    for a, b, _ in _edges(path):
        assert LineString((a[:2], b[:2])).intersection(Polygon(HOLE).buffer(-1e-7)).is_empty


def test_narrow_slanted_branch_keeps_separate_scan_lines():
    ring = [(-29, -10), (-27, -10), (29, 10), (27, 10)]
    scene, mesh = _scene(rings=[("outer", _pixels(ring))])
    path = surface_path.plan_surface_path(mesh.vertices, mesh.faces, _capture(scene, mesh), SWEEP)
    assert (path.rows, len(path.blocks)) == (2, 2)
    assert path.length_mm == pytest.approx(4, abs=1e-7)
    ends = sorted([xyz for a, b, _ in _edges(path) for xyz in (tuple(a), tuple(b))])
    np.testing.assert_allclose(ends, [(-15, -5, 0), (-13, -5, 0), (13, 5, 0), (15, 5, 0)], atol=1e-7)


def test_planar_margin_and_multiple_outer_rings_on_same_face():
    left = [(-50, 5), (-32, 5), (-32, 27), (-50, 27)]
    right = [(-21, 12), (0, 12), (0, 36), (-21, 36)]
    scene, mesh = _scene(rings=[("outer", _pixels(left)), ("outer", _pixels(right))])
    params = PathParameters(5, 2.5, 2, 31)
    path = surface_path.plan_surface_path(mesh.vertices, mesh.faces, _capture(scene, mesh), params)
    allowed = [Polygon(points).buffer(-2 + 1e-7) for points in (left, right)]
    assert len(path.blocks) >= 2
    for a, b, _ in _edges(path):
        assert any(region.covers(LineString([a[:2], b[:2]])) for region in allowed)


def test_cylinder_segments_stay_on_front_faces():
    pixels = [(275, 200), (365, 200), (365, 280), (275, 280)]
    scene, mesh = _scene(name="cylinder", rings=[("outer", pixels)])
    path = surface_path.plan_surface_path(mesh.vertices, mesh.faces, _capture(scene, mesh),
                                          PathParameters(4, 2, 1))
    triangles = mesh.vertices[mesh.faces]
    world_to_camera = np.array(scene["camera"]["T_camera_from_workpiece"])
    intrinsics = np.array(scene["camera"]["K"])
    r, t = world_to_camera[:3, :3], world_to_camera[:3, 3]
    camera_center = -r.T @ t
    used = set()
    for start, end, segment in _edges(path):
        used.add(segment.face_id)
        assert np.linalg.norm(end-start) <= 2 + 1e-7
        triangle = triangles[segment.face_id]
        assert np.allclose(segment.start_weights @ triangle, start, atol=1e-7)
        assert np.allclose(segment.end_weights @ triangle, end, atol=1e-7)
        for point in np.linspace(start, end, 5):
            hit = r @ point + t
            screen = intrinsics @ (hit / hit[2])
            assert 275 < screen[0] < 365 and 200 < screen[1] < 280
            ray = point - camera_center
            direction = ray / np.linalg.norm(ray)
            # Independent pinhole ray/triangle barycentric intersections.
            v0 = triangles[:, 0]
            e1, e2 = triangles[:, 1] - v0, triangles[:, 2] - v0
            normals = np.cross(e1, e2)
            denominator = normals @ direction
            valid = np.abs(denominator) > 1e-10
            depths = np.einsum("ij,ij->i", normals[valid], (v0-camera_center)[valid]) / denominator[valid]
            hits = camera_center + depths[:, None]*direction
            weights = trimesh.triangles.points_to_barycentric(triangles[valid], hits)
            inside = depths[(weights >= -1e-8).all(axis=1) & (depths > 0)]
            assert inside.min() == pytest.approx(np.linalg.norm(ray), abs=1e-7)
    assert len(used) >= 2


def test_brown_conrady_path_is_inside_original_pixels():
    coefficients = [.12, -.03, .004, -.002]
    pixels = _pixels(OUTLINE)
    scene, mesh = _scene(rings=[("outer", pixels)], coefficients=coefficients)
    path = surface_path.plan_surface_path(mesh.vertices, mesh.faces, _capture(scene, mesh),
                                          PathParameters(10, 5, 1))
    assert 0 < path.boundary_allowance_mm <= .05
    k1, k2, p1, p2 = coefficients
    border = Polygon(pixels)
    for a, b, _ in _edges(path):
        xyz = np.linspace(a, b, 19)
        x, y = (xyz[:, :2] / (xyz[:, 2, None] + 500)).T
        rr = x*x + y*y
        radial = 1 + k1*rr + k2*rr**2
        u = 320 + 700*(x*radial + 2*p1*x*y + p2*(rr + 2*x*x))
        v = 240 + 700*(y*radial + p1*(rr + 2*y*y) + 2*p2*x*y)
        assert border.contains(LineString(zip(u, v)))


@pytest.mark.parametrize("rings", [
    [("outer", [(-30, -20), (30, 20), (30, -20), (-30, 20)])],
    [("outer", OUTLINE), ("inner", [(-30, -8), (-22, -8), (-22, 8), (-30, 8)])],
])
def test_valid_projection_can_still_have_invalid_planning_boundary(rings):
    scene, mesh = _scene(rings=[(role, _pixels(points)) for role, points in rings])
    snapshot = _capture(scene, mesh)
    with pytest.raises(PathBoundaryError, match="自交|未严格落入"):
        surface_path.plan_surface_path(mesh.vertices, mesh.faces, snapshot, SWEEP)


def test_unmarked_mesh_hole_and_missing_boundary_edge_do_not_publish():
    scene, _ = _scene(rings=[("outer", _pixels(OUTLINE))])
    lengths = [-50, -10, 10, 50]
    vertices = [(x, y, 0) for y in lengths for x in lengths]
    triangles = []
    for y in range(3):
        for x in range(3):
            if x == y == 1:
                continue
            a = y*4 + x
            triangles.extend([(a, a+1, a+5), (a, a+5, a+4)])
    mesh = trimesh.Trimesh(vertices=vertices, faces=triangles, process=False)
    snapshot = _capture(scene, mesh)
    with pytest.raises(ValueError, match="没有可见曲面"):
        surface_path.plan_surface_path(mesh.vertices, mesh.faces, snapshot, SWEEP)
    snapshot["rings"][0]["intervals"].pop()
    with pytest.raises(PathBoundaryError, match="未完成"):
        surface_path.plan_surface_path(mesh.vertices, mesh.faces, snapshot, SWEEP)
    scene["annotations"][-1]["closed"] = False
    with pytest.raises(ValueError, match="未闭合"):
        _capture(scene, mesh)


def test_row_and_point_budgets_and_cooperative_cancellation(monkeypatch):
    scene, mesh = _scene(rings=[("outer", _pixels(OUTLINE)), ("inner", _pixels(HOLE))])
    snapshot = _capture(scene, mesh)
    with pytest.raises(ValueError, match="行数超限"):
        surface_path.plan_surface_path(mesh.vertices, mesh.faces, snapshot, PathParameters(.001, 5, 0))
    monkeypatch.setattr(surface_path, "MAX_POINTS", 55)
    assert surface_path.plan_surface_path(mesh.vertices, mesh.faces, snapshot, SWEEP).point_count == 55
    monkeypatch.setattr(surface_path, "MAX_POINTS", 54)
    with pytest.raises(ValueError, match="点数"):
        surface_path.plan_surface_path(mesh.vertices, mesh.faces, snapshot, SWEEP)

    from concurrent.futures import CancelledError

    def cancel():
        raise CancelledError

    with pytest.raises(CancelledError):
        surface_path.plan_surface_path(mesh.vertices, mesh.faces, snapshot, SWEEP, cancel)

@pytest.mark.parametrize("with_hole", [False, True])
def test_zero_margin_uses_unsnapped_rectangle_boundaries(with_hole):
    outer = [(278, 212), (359, 212), (359, 268), (278, 268)]
    hole = [(313, 229), (327, 229), (327, 252), (313, 252)]
    rings = [("outer", outer), ("inner", hole)] if with_hole else [("outer", outer)]
    scene, mesh = _scene(rings=rings)
    result = surface_path.plan_surface_path(mesh.vertices, mesh.faces, _capture(scene, mesh), SWEEP)
    # The authored plane has Z=500 in camera coordinates and focal length 700.
    def original_world(ring):
        return [(5 * (u - 320) / 7, 5 * (v - 240) / 7) for u, v in ring]

    domain = Polygon(original_world(outer), [original_world(hole)] if with_hole else [])
    for start, end, _ in _edges(result):
        segment = LineString((start[:2], end[:2]))
        assert domain.covers(segment), segment.wkt


def test_shared_boundary_anchor_is_independent_of_stl_face_order():
    triangle = [(320, 240), (320, 268), (348, 268)]
    scene, mesh = _scene(rings=[("outer", triangle)])
    results = []
    for faces in (mesh.faces, mesh.faces[::-1]):
        model = trimesh.Trimesh(vertices=mesh.vertices, faces=faces, process=False)
        results.append(surface_path.plan_surface_path(model.vertices, model.faces, _capture(scene, model),
                                                     PathParameters(3, 2, 1)))
    first, last = results
    assert first.rows == last.rows == 6
    assert first.point_count == last.point_count == 39
    assert len(first.blocks) == len(last.blocks)
    for a, b in zip(first.blocks, last.blocks):
        assert a.start == pytest.approx(b.start, abs=1e-7)
        assert len(a.segments) == len(b.segments)
        for x, y in zip(a.segments, b.segments):
            assert x.end == pytest.approx(y.end, abs=1e-7)
            assert x.kind == y.kind


@pytest.mark.parametrize("conflict", ["duplicate", "occluder"])
def test_surface_conflicts_do_not_gain_eligibility_from_anchor_fallback(conflict):
    scene, plane = _scene(rings=[("outer", _pixels(OUTLINE))])
    if conflict == "duplicate":
        vertices = plane.vertices
        faces = np.vstack([plane.faces, plane.faces[0]])
        message = "等深重叠"
    else:
        vertices = np.vstack([plane.vertices, [(-7, -7, -5), (7, -7, -5), (0, 7, -5)]])
        faces = np.vstack([plane.faces, np.arange(len(vertices) - 3, len(vertices))])
        message = "跳层"
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    with pytest.raises(ValueError, match=message):
        surface_path.plan_surface_path(mesh.vertices, mesh.faces, _capture(scene, mesh), SWEEP)


@pytest.mark.parametrize("hole_low", [5, 4, 6])
def test_zero_margin_covers_original_rows_and_hole_branches(hole_low):
    pixels = [(278, 212), (359, 212), (359, 268), (278, 268)]
    hole = [(-5, hole_low), (5, hole_low), (5, 10), (-5, 10)]
    scene, mesh = _scene(rings=[("outer", pixels), ("inner", _pixels(hole))])
    path = surface_path.plan_surface_path(mesh.vertices, mesh.faces, _capture(scene, mesh), SWEEP)
    left, right = -30, 195 / 7
    domain = Polygon([(left, -20), (right, -20), (right, 20), (left, 20)], [hole])

    rows = {}
    for start, end, segment in _edges(path):
        assert np.linalg.norm(end - start) <= 5 + 1e-7
        assert domain.covers(LineString((start[:2], end[:2])))
        if segment.kind != "scan":
            continue
        assert end[1] == pytest.approx(start[1], abs=1e-7)
        height = float((start[1] + end[1]) / 2)
        row = next((y for y in rows if abs(y - height) < 1e-7), height)
        rows.setdefault(row, []).append(sorted((start[0], end[0])))

    assert len(rows) == path.rows
    for y, intervals in rows.items():
        expected = domain.intersection(LineString([(left - 1, y), (right + 1, y)]))
        scanned = unary_union([LineString([(a, y), (b, y)]) for a, b in intervals])
        missing = expected.difference(scanned).length
        assert missing < 2e-7, f"y={y:.15g} mm, unscanned {missing:.12g} mm"

    regular_row = min(rows, key=lambda y: abs(y - 5))
    assert regular_row == pytest.approx(5, abs=1e-7)
    center_scanned = any(a <= 0 <= b for a, b in rows[regular_row])
    assert center_scanned == (hole_low >= 5)
    branch_rows = [intervals for y, intervals in rows.items() if hole_low + 1e-7 < y < 10 - 1e-7]
    assert any(a < -5 and b <= -5 + 1e-7 for row in branch_rows for a, b in row)
    assert any(a >= 5 - 1e-7 and b > 5 for row in branch_rows for a, b in row)
