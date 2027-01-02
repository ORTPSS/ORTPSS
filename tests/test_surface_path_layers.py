"""Synthetic multilayer acceptance cases for TASK-019 v1.1."""
from itertools import permutations

import numpy as np
import pytest

pytest.importorskip("shapely", minversion="2.1.2")

from core.contracts.surface_path import PathParameters, projection_snapshot
from service.execution.one_shot_compute.surface_projection import project_scene
from service.execution.one_shot_compute import surface_path


OUTLINE = [(-30, -20), (30, -20), (30, 20), (-30, 20)]
PARAMS = PathParameters(10, 5, 0)


def _scene():
    return {
        "schema_version": 1,
        "image": {"image_id": "synthetic", "uri": "unused", "width": 640, "height": 480,
                  "pixel_origin": "top_left_pixel_center", "pixel_axes": "u_right_v_down"},
        "camera": {"camera_id": "synthetic", "model": "pinhole", "distortion_model": "none",
                   "K": [[700., 0., 320.], [0., 700., 240.], [0., 0., 1.]],
                   "T_camera_from_workpiece": [[1., 0., 0., 0.], [0., 1., 0., 0.],
                                                [0., 0., 1., 500.], [0., 0., 0., 1.]],
                   "length_unit": "mm", "camera_axes": "opencv"},
        "mesh": {"uri": "unused", "mesh_id": "synthetic", "mesh_revision": 1,
                 "length_unit": "mm", "matching": {"geometry": "synthetic", "bounds_mm": [[-100, -100, -10], [100, 100, 100]]}},
        "annotations": [{"id": "outline", "kind": "contour", "closed": True,
                         "rings": [{"id": "outer", "role": "outer",
                                    "pixels": [[278., 212.], [362., 212.], [362., 268.], [278., 268.]]}]}],
    }


def _plane(z=0.):
    vertices = np.array([[-100., -75., z], [100., -75., z], [100., 75., z], [-100., 75., z]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    return vertices, faces


def _capture(vertices, faces, scene=None):
    scene = _scene() if scene is None else scene
    result = project_scene(vertices, faces, scene)
    return projection_snapshot(scene, result["contours"][0], "synthetic-signature", "synthetic-request",
                               result["algorithm_version"])


def _stack(*layers):
    verts, faces, offset = [], [], 0
    for vertices, triangles in layers:
        verts.append(vertices)
        faces.append(triangles + offset)
        offset += len(vertices)
    return np.vstack(verts), np.vstack(faces)


def _plan(vertices, faces, *, anchor_mesh=None, scene=None):
    anchor_vertices, anchor_faces = (vertices, faces) if anchor_mesh is None else anchor_mesh
    return surface_path.plan_surface_path(vertices, faces, _capture(anchor_vertices, anchor_faces, scene), PARAMS)


@pytest.mark.parametrize("depth,reverse", [(1., False), (1., True), (40., False), (40., True)])
def test_complete_front_surface_is_unchanged_by_back_layer(depth, reverse):
    front = _plane()
    back_v, back_f = _plane(depth)
    if reverse:
        back_f = back_f[:, ::-1]
    vertices, faces = _stack(front, (back_v, back_f))
    baseline = _plan(*front)
    front_v, front_f = _plane()
    result = _plan(vertices, faces, anchor_mesh=(front_v, front_f))
    assert (result.rows, len(result.blocks), result.point_count) == (baseline.rows, len(baseline.blocks), baseline.point_count)
    np.testing.assert_allclose([p for block in result.blocks for p in [block.start] + [s.end for s in block.segments]],
                               [p for block in baseline.blocks for p in [block.start] + [s.end for s in block.segments]], atol=1e-7)
    assert {segment.face_id for block in result.blocks for segment in block.segments} <= {0, 1}


@pytest.mark.parametrize("order", [(0, 1, 2, 3), (3, 1, 0, 2), (2, 0, 3, 1)])
def test_four_layers_and_face_reordering_keep_only_nearest_front(order):
    layers = [_plane(float(depth)) for depth in (0., 1., 4., 40.)]
    vertices = np.vstack([layer[0] for layer in layers])
    faces_by_layer = [layer[1] + 4 * index for index, layer in enumerate(layers)]
    remap = {old: new for new, old in enumerate(order)}
    faces = np.vstack([faces_by_layer[index] for index in order])
    baseline = _plan(*layers[0])
    result = _plan(vertices, faces)
    assert (result.rows, len(result.blocks), result.point_count) == (
        baseline.rows, len(baseline.blocks), baseline.point_count)
    np.testing.assert_allclose(
        [p for block in result.blocks for p in [block.start] + [s.end for s in block.segments]],
        [p for block in baseline.blocks for p in [block.start] + [s.end for s in block.segments]],
        atol=1e-7)
    # The generated IDs are in reordered face space; only the first two
    # triangles of the depth-zero plane can support the output.
    front_ids = {2 * remap[0], 2 * remap[0] + 1}
    assert {segment.face_id for block in result.blocks for segment in block.segments} <= front_ids


def test_rotated_camera_and_mesh_preserve_layer_choice_and_transform_path():
    front_v, front_f = _plane()
    back_v, back_f = _plane(3.)
    vertices, faces = _stack((front_v, front_f), (back_v, back_f))
    baseline = _plan(*((front_v, front_f)))

    angle = np.deg2rad(31.)
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0.],
                         [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
    translation = np.array([17., -9., 6.])
    moved_vertices = vertices @ rotation.T + translation
    scene = _scene()
    moved_from_original = np.eye(4)
    moved_from_original[:3, :3] = rotation
    moved_from_original[:3, 3] = translation
    scene["camera"]["T_camera_from_workpiece"] = (
        np.asarray(scene["camera"]["T_camera_from_workpiece"]) @ np.linalg.inv(moved_from_original)
    ).tolist()
    result = _plan(moved_vertices, faces, anchor_mesh=(moved_vertices[:len(front_v)], front_f), scene=scene)
    expected = [rotation @ np.asarray(p) + translation
                for block in baseline.blocks for p in [block.start] + [s.end for s in block.segments]]
    actual = [p for block in result.blocks for p in [block.start] + [s.end for s in block.segments]]
    assert (result.rows, len(result.blocks), result.point_count) == (
        baseline.rows, len(baseline.blocks), baseline.point_count)
    np.testing.assert_allclose(actual, expected, atol=1e-7)
    assert {segment.face_id for block in result.blocks for segment in block.segments} <= {0, 1}


def test_remote_back_face_touching_only_outer_screen_boundary_is_allowed():
    front_v, front_f = _plane()
    # At z=25 the camera depth is 525 mm. The left edge is exactly at
    # (q_x,q_y)=(.06,±.04); the triangle interior lies outside the domain.
    back_v = np.array([[31.5, -21., 25.], [31.5, 21., 25.], [40.5, 0., 25.]])
    vertices, faces = _stack((front_v, front_f), (back_v, np.array([[0, 1, 2]])))
    baseline = _plan(front_v, front_f)
    result = _plan(vertices, faces, anchor_mesh=(front_v, front_f))
    assert (result.rows, len(result.blocks), result.point_count) == (
        baseline.rows, len(baseline.blocks), baseline.point_count)
    assert {segment.face_id for block in result.blocks for segment in block.segments} <= {0, 1}


def test_front_face_touching_outer_screen_boundary_is_rejected():
    front_v, front_f = _plane()
    # At z=-25, the same projected boundary is exactly x=28.5,y=±19.
    closer_v = np.array([[28.5, -19., -25.], [28.5, 19., -25.], [37.5, 0., -25.]])
    vertices, faces = _stack((front_v, front_f), (closer_v, np.array([[0, 1, 2]])))
    with pytest.raises(ValueError, match="轮廓边界|截断|边界|遮挡"):
        _plan(vertices, faces, anchor_mesh=(front_v, front_f))


def test_near_face_touching_only_unsampled_short_boundary_interval_is_rejected():
    front_v, front_f = _plane()
    # This short edge lies on the projected boundary at depth 475 mm, between
    # the regular boundary samples. Its interior projects beyond the outline.
    near_v = np.array([[28.5, .11, -25.], [28.5, .12, -25.], [29.5, .11, -25.]])
    vertices, faces = _stack((front_v, front_f), (near_v, np.array([[0, 1, 2]])))
    with pytest.raises(ValueError, match="轮廓边界|截断|边界|遮挡"):
        _plan(vertices, faces, anchor_mesh=(front_v, front_f))


def test_locally_reversed_front_triangle_is_rejected():
    vertices, faces = _plane()
    original_faces = faces.copy()
    faces[1] = faces[1, ::-1]
    # Reversing this coplanar half makes the shared diagonal an equal-depth
    # independent contact, which the front-patch validator rejects directly.
    with pytest.raises(ValueError, match="等深重叠|独立接触"):
        _plan(vertices, faces, anchor_mesh=(vertices, original_faces))


def test_back_plate_cannot_fill_a_gap_in_the_front_surface():
    # A shared-vertex 4x4 grid leaves its center cell open. The outer ring
    # leaves a real hole inside the requested contour. Neither a front-only
    # plan nor a rear plate may supply the missing cell.
    coords = (-80., -5., 5., 80.)
    front_v = np.array([(x, y, 0.) for y in coords for x in coords])
    front_f = np.array([tri for row in range(3) for col in range(3)
                        if (row, col) != (1, 1)
                        for tri in ((row*4+col, row*4+col+1, (row+1)*4+col+1),
                                    (row*4+col, (row+1)*4+col+1, (row+1)*4+col))])
    front_snapshot = _capture(front_v, front_f)
    with pytest.raises(ValueError, match="没有可见曲面|缺口"):
        surface_path.plan_surface_path(front_v, front_f, front_snapshot, PARAMS)
    back_v, back_f = _plane(2.)
    vertices, faces = _stack((front_v, front_f), (back_v, back_f))
    snapshot = _capture(vertices, faces)
    with pytest.raises(ValueError, match="没有可见曲面|缺口"):
        surface_path.plan_surface_path(vertices, faces, snapshot, PARAMS)


def test_consistently_wound_adjacent_faces_over_20_degree_fold_are_rejected():
    # Both triangles share their full diagonal, with consistent winding. The
    # second triangle rises by tan(26°) across the x direction.
    # The third vertex is 120 mm from the shared diagonal.
    rise = np.tan(np.deg2rad(26.)) * 120.
    vertices = np.array([[-100., -75., 0.], [100., -75., 0.],
                         [100., 75., 0.], [-100., 75., rise]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    with pytest.raises(ValueError, match="法向突变"):
        _plan(vertices, faces, anchor_mesh=_plane())


def test_sloped_grid_same_and_reverse_back_layer_preserve_path():
    n = 3
    vertices = np.array([(x, y, 0.012*x - 0.041*y + 0.0007*(x*x+y*y))
                         for y in np.linspace(-37, 35, n) for x in np.linspace(-42, 46, n)])
    faces = np.array([tri for i in range(n-1) for j in range(n-1) for a in [i*n+j]
                      for tri in [(a, a+1, a+n+1), (a, a+n+1, a+n)]])
    scene = _scene()
    scene["annotations"][0]["rings"][0]["pixels"] = [[278., 212.], [362., 212.], [362., 268.], [278., 268.]]
    params = PathParameters(10, 5, 1, 23)
    base_snapshot = projection_snapshot(scene, project_scene(vertices, faces, scene)["contours"][0],
                                        "synthetic", "synthetic")
    baseline = surface_path.plan_surface_path(vertices, faces, base_snapshot, params)
    assert (baseline.rows, len(baseline.blocks), baseline.point_count) == (6, 4, 64)
    for reverse in (False, True):
        back_faces = faces[:, ::-1] if reverse else faces
        stacked_v = np.vstack((vertices, vertices + [0., 0., 1.]))
        stacked_f = np.vstack((faces, back_faces + len(vertices)))
        snapshot = projection_snapshot(scene, project_scene(stacked_v, stacked_f, scene)["contours"][0],
                                       "synthetic", "synthetic")
        result = surface_path.plan_surface_path(stacked_v, stacked_f, snapshot, params)
        assert (result.rows, len(result.blocks), result.point_count) == (6, 4, 64)
        np.testing.assert_allclose([p for block in result.blocks for p in [block.start] + [s.end for s in block.segments]],
                                   [p for block in baseline.blocks for p in [block.start] + [s.end for s in block.segments]], atol=1e-7)
        assert {segment.face_id for block in result.blocks for segment in block.segments} <= set(range(len(faces)))
        crossed = 0
        for block in result.blocks:
            previous = None
            for segment in block.segments:
                if previous is not None and previous.face_id != segment.face_id:
                    shared = sorted(set(faces[previous.face_id]) & set(faces[segment.face_id]))
                    assert len(shared) == 2
                    previous_map = dict(zip(faces[previous.face_id], previous.end_weights))
                    current_map = dict(zip(faces[segment.face_id], segment.start_weights))
                    assert previous_map[next(i for i in faces[previous.face_id] if i not in shared)] == 0
                    assert current_map[next(i for i in faces[segment.face_id] if i not in shared)] == 0
                    assert previous_map[shared[0]] == current_map[shared[0]]
                    assert previous_map[shared[1]] == current_map[shared[1]]
                    crossed += 1
                previous = segment
        assert crossed > 0


@pytest.mark.parametrize("order", list(permutations(range(3))))
def test_r2_equal_depth_only_on_real_shared_edge_is_order_independent(order):
    # Full front sheet hides both rear sheets. The rear pair has an area overlap
    # whose inverse-depth difference changes sign only at their shared edge.
    front_v = np.array([[-100., -75., 0.], [100., -75., 0.], [0., 100., 0.]])
    rear_v = np.array([[0., -10., 1.], [0., 10., 1.], [10., 0., 1.], [10., 0., 2.]])
    front_f = np.array([[0, 2, 1]])
    rear_f = np.array([[0, 1, 2], [1, 0, 3]])
    all_v = np.vstack((front_v, rear_v))
    faces = np.vstack((front_f, rear_f + 3))[list(order)]
    snapshot = _capture(all_v, faces)
    result = surface_path.plan_surface_path(all_v, faces, snapshot, PARAMS)
    assert (result.rows, len(result.blocks), result.point_count) == (4, 1, 55)
    assert {segment.face_id for block in result.blocks for segment in block.segments} == {order.index(0)}


@pytest.mark.parametrize("kind", ["intersecting", "duplicate", "independent_touch", "vertex_touch", "local_occluder", "slit"])
def test_ambiguous_or_incomplete_front_layer_is_rejected(kind):
    front_v, front_f = _plane()
    if kind == "duplicate":
        vertices, faces = front_v, np.vstack((front_f, front_f[0]))
    elif kind == "intersecting":
        extra_v = np.array([[-20., -20., -2.], [20., -20., 2.], [0., 20., 0.]])
        vertices, faces = _stack((front_v, front_f), (extra_v, np.array([[0, 1, 2]])))
    elif kind == "independent_touch":
        # An unconnected triangle meets the plane along a geometric line.
        extra_v = np.array([[-10., -5., 0.], [10., -5., 0.], [0., 10., 5.]])
        vertices, faces = _stack((front_v, front_f), (extra_v, np.array([[0, 1, 2]])))
    elif kind == "vertex_touch":
        # An independent coplanar triangle meets the authored rectangle only
        # at its upper-right corner (30, 20).
        extra_v = np.array([[30., 20., 0.], [50., 20., 0.], [30., 50., 0.]])
        vertices, faces = _stack((front_v, front_f), (extra_v, np.array([[0, 1, 2]])))
    elif kind == "local_occluder":
        extra_v = np.array([[-4., -4., -3.], [4., -4., -3.], [0., 4., -3.]])
        vertices, faces = _stack((front_v, front_f), (extra_v, np.array([[0, 1, 2]])))
    else:
        # A narrow missing strip through the requested domain.
        gap = 2.**-36
        half_gap = gap / 2
        vertices = np.array([[-100., -75., 0.], [-half_gap, -75., 0.], [-half_gap, 75., 0.],
                             [-100., 75., 0.], [half_gap, -75., 0.], [100., -75., 0.],
                             [100., 75., 0.], [half_gap, 75., 0.]])
        faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    expected = {
        "intersecting": "穿插|等深|深度",
        "duplicate": "等深|重叠|重复|接触|无法证明",
        "independent_touch": "接触|连续|流形|等深",
        "vertex_touch": "接触|连续|流形|等深",
        "local_occluder": "局部遮挡|跳层|覆盖|连续表面",
        "slit": "连续表面|缺口|跳层|覆盖",
    }[kind]
    with pytest.raises(ValueError, match=expected):
        front_v, front_f = _plane()
        _plan(vertices, faces, anchor_mesh=(front_v, front_f))


def test_back_layer_pseudo_anchor_is_rejected():
    front_v, front_f = _plane()
    # Match the source projection's 1e-5 mm depth offset and corresponding
    # 500.00001 / 500 pixel-ray scale exactly.
    back_v, back_f = _plane(1e-5)
    vertices, faces = _stack((front_v, front_f), (back_v, back_f))
    snapshot = _capture(vertices, faces)
    for ring in snapshot["rings"]:
        ring["anchors"] = [[edge, t, face + len(front_f), x * (500.00001 / 500.),
                            y * (500.00001 / 500.), 1e-5]
                           for edge, t, face, x, y, z in ring["anchors"]]
    with pytest.raises(ValueError, match="锚|最近|贴面|表面"):
        surface_path.plan_surface_path(vertices, faces, snapshot, PARAMS)


def test_r1_rejects_one_ulp_mutation_of_encoded_path_endpoint(monkeypatch):
    original = surface_path._segments_on_faces
    changed = {"done": False}

    def mutate_one_endpoint(*args, **kwargs):
        output = original(*args, **kwargs)
        if output[0] and not changed["done"]:
            _, segment = output[0][0]
            forged = tuple(np.nextafter(value, np.inf) if axis == 0 else value
                           for axis, value in enumerate(segment.end))
            # Preserve identity so the exact proof remains attached; only the
            # emitted binary64 coordinate is changed by one ULP.
            object.__setattr__(segment, "end", forged)
            changed["done"] = True
        return output

    monkeypatch.setattr(surface_path, "_segments_on_faces", mutate_one_endpoint)
    vertices, faces = _plane()
    with pytest.raises(ValueError, match="舍入值|精确编码|实际点序"):
        _plan(vertices, faces)
    assert changed["done"]


def test_third_face_incident_to_r2_common_edge_is_rejected():
    front_v = np.array([[-100., -75., 0.], [100., -75., 0.], [0., 100., 0.]])
    rear_v = np.array([[0., -10., 1.], [0., 10., 1.], [10., 0., 1.],
                       [10., 0., 2.], [-10., 0., 2.]])
    front_f = np.array([[0, 2, 1]])
    rear_f = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]])
    vertices = np.vstack((front_v, rear_v))
    faces = np.vstack((front_f, rear_f + 3))
    snapshot = _capture(vertices, faces)
    with pytest.raises(ValueError):
        surface_path.plan_surface_path(vertices, faces, snapshot, PARAMS)


def test_domain_budget_limits_faces_fragments_pairs_and_contact_storage(monkeypatch):
    from shapely.geometry import Polygon
    from service.execution.one_shot_compute import surface_path_domain as domain

    budget = domain._DomainBudget()
    budget.add_face()
    with monkeypatch.context() as patch:
        patch.setattr(domain, "MAX_FACES", 1)
        with pytest.raises(ValueError, match="候选面"):
            budget.add_face()
    with monkeypatch.context() as patch:
        patch.setattr(domain, "MAX_FRAGMENTS", 0)
        with pytest.raises(ValueError, match="裁剪片"):
            domain._DomainBudget().add_patch(Polygon([(0, 0), (1, 0), (0, 1)]))
    with monkeypatch.context() as patch:
        patch.setattr(domain, "MAX_PAIRS", 0)
        with pytest.raises(ValueError, match="重叠对"):
            domain._DomainBudget().count_pair()
    with monkeypatch.context() as patch:
        patch.setattr(domain, "MAX_BATCH_BYTES", 8)
        with pytest.raises(ValueError, match="临时内存"):
            domain._DomainBudget().check_temporary(9)


def test_cone_filter_preserves_closed_boundary_contact_as_zero_area_patch():
    from shapely.geometry import Polygon
    from service.execution.one_shot_compute import surface_path_domain as domain

    vertices = np.array([[30., -10., 0.], [30., 10., 0.], [40., 0., 0.]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    transform = np.array([[1., 0., 0., 0.], [0., 1., 0., 0.],
                          [0., 0., 1., 500.], [0., 0., 0., 1.]])
    exterior = Polygon([(-.06, -.04), (.06, -.04), (.06, .04), (-.06, .04)])
    budget = domain._DomainBudget()
    found = domain._faces_in_cone(vertices, faces, transform, exterior, budget, lambda: None)
    assert len(found) == 1
    assert found[0].face_id == 0 and found[0].ray.area == 0
    assert len(budget.contacts) == 1 and budget.faces == 1 and budget.fragments == 0


@pytest.mark.parametrize("cancel_at", ["planner_return", "before_commit"])
def test_service_rechecks_cancel_after_planning_and_before_commit(monkeypatch, cancel_at):
    from concurrent.futures import CancelledError
    from contextlib import contextmanager
    from threading import RLock
    from types import SimpleNamespace

    from core.contracts.surface_path import input_digest
    from service import service_manager as service_module

    scene = _scene()
    front_v, front_f = _plane()
    snapshot = _capture(front_v, front_f)
    mesh = SimpleNamespace(vertices=front_v, faces=front_f, metadata={})
    block = {"mesh": mesh, "workpiece_frame_id": "frame"}
    cancelled = {"value": False}
    committed = []
    dispatched = []

    @contextmanager
    def guard(*_args):
        yield True

    class Reservation:
        def resize(self, _size):
            if cancel_at == "before_commit":
                cancelled["value"] = True
        def close(self):
            pass

    class DynamicMemory:
        def get_block(self, _name):
            return block
        guard_block_version = staticmethod(guard)

    class ModelContent:
        def reserve_auxiliary_memory(self, _size):
            return Reservation()

    manager = object.__new__(service_module.ServiceManager)
    manager._memory_manager = SimpleNamespace(dynamic_memory=DynamicMemory())
    manager._model_content = ModelContent()
    manager._lock = RLock()
    manager._tasks = {"task": {"request_context": {"request_id": "request"}}}
    manager._requester = "test"
    manager._thread_processor = SimpleNamespace(has_permit=lambda _requester: True)
    manager._report_long_task_progress = lambda *_args: None
    manager._display = SimpleNamespace(dispatch_result=lambda message: dispatched.append(message))
    manager.is_cancelled = lambda _task_id: cancelled["value"]
    manager._begin_commit = lambda _task_id: committed.append(True)
    manager._computation = SimpleNamespace(run_oneshot=lambda _r, _t, run, **_kw: run())

    def plan(*_args, **_kwargs):
        if cancel_at == "planner_return":
            cancelled["value"] = True
        return SimpleNamespace(point_count=55)

    monkeypatch.setattr(service_module, "geometry_for", lambda _mesh: None)
    monkeypatch.setattr("service.execution.one_shot_compute.surface_path.plan_surface_path", plan)
    with pytest.raises(CancelledError):
        manager._handle_surface_path("task", "part", 1, "frame", snapshot,
                                     input_digest(snapshot), PARAMS)
    assert not committed and not dispatched


def test_surface_path_algorithm_version_is_v2():
    from core.contracts.surface_path import SURFACE_PATH_ALGORITHM

    assert SURFACE_PATH_ALGORITHM == "surface-path-v2"
