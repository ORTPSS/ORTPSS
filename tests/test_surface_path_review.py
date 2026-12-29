"""H-045 regressions: full candidate visibility, exact contacts, budgets, events."""
from unittest.mock import patch

import numpy as np
import pytest
from shapely.geometry import Polygon

pytest.importorskip("shapely", minversion="2.1.2")

from core.contracts.surface_path import PathParameters
from service.execution.one_shot_compute import surface_path, surface_path_domain as domain
from service.execution.one_shot_compute import surface_path_predicates as predicates
from test_surface_path_layers import _capture, _plane, _scene, _stack


def _concave_scene():
    scene = _scene()
    scene["annotations"][0]["rings"][0]["pixels"] = [
        [278., 212.], [362., 212.], [362., 268.], [327., 268.],
        [327., 240.], [313., 240.], [313., 268.], [278., 268.]]
    return scene


def _mixed_geometry(x=-9., z=-25.):
    front = np.array([[-100., -75., 0.], [0., 100., 0.], [100., -75., 0.]])
    scale = (500. + z) / 475.
    rear = np.array([[.01*(500.+z), 12.65625*scale, z],
                     [.01*(500.+z), 12.6875*scale, z], [x, 13., 60.]])
    return np.vstack((front, rear)), np.array([[0, 1, 2], [3, 4, 5]])


def test_mixed_intersection_and_line_contact_are_checked_even_if_screened_out():
    scene, params = _concave_scene(), PathParameters(14, 5, 0)
    for x in (-9., -3.):
        for z in (-25., 25.):
            vertices, faces = _mixed_geometry(x, z)
            snapshot = _capture(vertices, faces, scene)
            if z < 0:
                with pytest.raises(ValueError, match=r"面\s*[01]|面 1|面 0"):
                    surface_path.plan_surface_path(vertices, faces, snapshot, params)
            else:
                baseline = _capture(vertices[:3], np.array([[0, 1, 2]]), scene)
                expected = surface_path.plan_surface_path(vertices[:3], np.array([[0, 1, 2]]), baseline, params)
                result = surface_path.plan_surface_path(vertices, faces, snapshot, params)
                assert (result.rows, len(result.blocks), result.point_count) == (
                    expected.rows, len(expected.blocks), expected.point_count)
                expected_points = [p for block in expected.blocks
                                   for p in [block.start] + [segment.end for segment in block.segments]]
                actual_points = [p for block in result.blocks
                                 for p in [block.start] + [segment.end for segment in block.segments]]
                np.testing.assert_allclose(actual_points, expected_points, atol=1e-7)
            if x == -9. and z < 0:
                # Force the coarse selector to claim only face 0 is visible.
                # The publication verifier must re-query the original index
                # and recover face 1's contact with the emitted segment.
                with patch.object(domain, "_front_patches", lambda items, *a, **k:
                                  [item.face_id == 0 for item in items]):
                    with pytest.raises(ValueError, match=r"面\s*[01]|面 1|面 0"):
                        surface_path.plan_surface_path(vertices, faces, snapshot, params)


@pytest.mark.parametrize("count", [2, 3])
@pytest.mark.parametrize("reverse", [False, True])
def test_equal_depth_vertex_fan_does_not_legalize_zero_segment(count, reverse):
    front = np.array([[-100., -75., 0.], [0., 100., 0.], [100., -75., 0.]])
    v, a, b, c, d = (0., 0., 1.), (10., 0., 1.), (0., 10., 1.), (0., 5., 1.), (10., 10., 2.)
    rear_vertices = np.array([v, a, b, c, d])
    rear_faces = np.array([[0, 1, 2], [0, 3, 4], [0, 4, 1]][:count])
    if reverse:
        rear_faces = rear_faces[::-1]
    vertices = np.vstack((front, rear_vertices))
    faces = np.vstack(([[0, 2, 1]], rear_faces + 3))
    snapshot = _capture(vertices, faces)
    with pytest.raises(ValueError, match=r"面\s*\d+"):
        surface_path.plan_surface_path(vertices, faces, snapshot, PathParameters(10, 5, 0))


@pytest.mark.parametrize("count", [2, 3])
def test_shifted_fan_with_equal_depth_segment_is_still_rejected(count):
    front = np.array([[-100., -75., 0.], [0., 100., 0.], [100., -75., 0.]])
    rear = np.array([[0., 0., 1.], [10., 0., 1.], [0., 10., 1.],
                     [0., 5., 1.], [10., 10., 2.]])
    rear[:, 0] -= 1.
    vertices = np.vstack((front, rear))
    faces = np.array([[0, 2, 1], [3, 4, 5], [3, 6, 7], [3, 7, 4]])[:count + 1]
    with pytest.raises(ValueError, match=r"面\s*\d+"):
        surface_path.plan_surface_path(vertices, faces, _capture(vertices, faces),
                                       PathParameters(10, 5, 0))


def test_shifted_two_faces_with_disjoint_vertices_and_equal_depth_subsegment_are_rejected():
    front = np.array([[-100., -75., 0.], [0., 100., 0.], [100., -75., 0.]])
    # The triangles have no shared mesh vertex. Their equal-depth set is a
    # subsegment between independently named vertices, so fan connectivity
    # cannot certify it as a legal contact.
    rear = np.array([[0., 0., 1.], [10., 0., 1.], [0., 10., 1.],
                     [0., 1., 1.], [0., 5., 1.], [10., 10., 2.]])
    rear[:, 0] -= 1.
    vertices = np.vstack((front, rear))
    faces = np.array([[0, 2, 1], [3, 4, 5], [6, 7, 8]])
    with pytest.raises(ValueError):
        surface_path.plan_surface_path(vertices, faces, _capture(vertices, faces),
                                       PathParameters(10, 5, 0))


@pytest.mark.parametrize("shift", [-1., 0., 1.])
def test_legal_shared_vertex_fan_survives_exact_near_zero_reprojection(shift):
    front = np.array([[-100., -75., 0.], [0., 100., 0.], [100., -75., 0.]])
    rear = np.array([[0., 0., 1.], [10., 0., 1.], [0., 10., 1.],
                     [0., 5., 2.], [10., 10., 2.]])
    rear[:, 0] += shift
    vertices = np.vstack((front, rear))
    faces = np.array([[0, 2, 1], [3, 4, 5], [3, 6, 7], [3, 7, 4]])
    snapshot = _capture(vertices, faces)
    result = surface_path.plan_surface_path(vertices, faces, snapshot, PathParameters(10, 5, 0))
    assert result.point_count == 55


def test_near_zero_parallel_depth_order_is_certified_without_rounding_to_contact():
    items, topology = _pair_fixture()
    selected = domain._front_patches(items, domain._DomainBudget(), lambda: None, topology)
    assert selected == [True, False]


def test_independent_occluder_inside_annotated_hole_does_not_change_path():
    front_v, front_f = _plane()
    scene = _scene()
    scene["annotations"][0]["rings"].append(
        {"id": "hole", "role": "inner", "pixels": [[316., 236.], [324., 236.],
         [324., 244.], [316., 244.]]})
    baseline = surface_path.plan_surface_path(front_v, front_f, _capture(front_v, front_f, scene),
                                              PathParameters(10, 5, 0))
    blocker = np.array([[-2., -2., -25.], [2., -2., -25.], [0., 2., -25.]])
    vertices, faces = _stack((front_v, front_f), (blocker, np.array([[0, 1, 2]])))
    result = surface_path.plan_surface_path(vertices, faces, _capture(vertices, faces, scene),
                                            PathParameters(10, 5, 0))
    assert (result.rows, len(result.blocks), result.point_count) == (
        baseline.rows, len(baseline.blocks), baseline.point_count)


def test_edge_coverage_rejects_missing_piece_even_when_same_face_id_remains():
    vertices, faces = _plane()
    # Both source faces exist topologically, but face 1's retained clipped
    # piece is remote from the shared interior diagonal. Face ID membership
    # alone must not stand in for an actual piece covering that edge.
    def patch(face_id, ray):
        world = vertices[faces[face_id]]
        camera = world + np.array([0., 0., 500.])
        return domain.FacePatch(face_id, world, camera, ray, np.array([0., 0., 1/500]),
                                np.array([0., 0., -1.]))
    triangle0 = Polygon(vertices[faces[0], :2] / 500.)
    remote_piece = Polygon([(-.11, .08), (-.09, .08), (-.10, .10)])
    other_remote_piece = Polygon([(-.08, .09), (-.07, .09), (-.075, .10)])
    # Two disconnected clips still carry the same source face ID; the missing
    # clip at the shared edge cannot be inferred from either remote clip.
    active = [patch(0, triangle0), patch(1, remote_piece), patch(1, other_remote_piece)]
    topology = predicates.edge_incidence(vertices, faces)
    region = Polygon([(-.06, -.04), (.06, -.04), (.06, .04), (-.06, .04)])
    with pytest.raises(ValueError, match="邻面|缺口|非流形"):
        domain._verify_edge_coverage(active, vertices, faces, region, lambda: None, topology)


def _pair_fixture():
    angle = np.arange(2048) * np.pi / 1024
    ray = Polygon(.02 * np.column_stack((np.cos(angle), np.sin(angle))))
    items = []
    for face_id, depth in enumerate((500., 500. + 1e-10)):
        camera = np.array([[-100., -75., depth], [0., 100., depth], [100., -75., depth]])
        items.append(domain.FacePatch(face_id, camera.copy(), camera, ray,
                                      np.array([0., 0., 1/depth]), np.array([0., 0., -1.])))
    topology = predicates.edge_incidence(np.vstack([p.world for p in items]), np.arange(6).reshape(2, 3))
    return items, topology


def test_pair_overlay_estimates_real_2048_vertex_work_and_enforces_boundary():
    items, topology = _pair_fixture()
    measure = domain._DomainBudget()
    with patch.object(domain, "MAX_BATCH_BYTES", 2**26):
        domain._front_patches(items, measure, lambda: None, topology)
    assert measure.peak_temporary_bytes >= 2048 * 16
    for cap, should_pass in ((measure.peak_temporary_bytes, True), (measure.peak_temporary_bytes - 1, False)):
        budget = domain._DomainBudget()
        with patch.object(domain, "MAX_BATCH_BYTES", cap):
            if should_pass:
                domain._front_patches(items, budget, lambda: None, topology)
                assert budget.peak_temporary_bytes == cap
            else:
                with pytest.raises(ValueError, match="临时|预算"):
                    domain._front_patches(items, budget, lambda: None, topology)


def test_pair_overlay_cancels_inside_exact_predicate_work():
    items, topology = _pair_fixture()
    calls = {"n": 0}
    original = domain.inverse_depth_sign
    class Cancelled(Exception):
        pass
    def count_sign(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)
    def check():
        if calls["n"]:
            raise Cancelled()
    with patch.object(domain, "inverse_depth_sign", count_sign), patch.object(domain, "MAX_BATCH_BYTES", 2**26):
        with pytest.raises(Cancelled):
            domain._front_patches(items, domain._DomainBudget(), check, topology)
    assert 0 < calls["n"] <= 256


def test_cancelled_service_run_keeps_prior_result_and_does_not_dispatch_partial_result(monkeypatch):
    from concurrent.futures import CancelledError
    from contextlib import contextmanager
    from threading import RLock
    from types import SimpleNamespace
    from core.contracts.surface_path import input_digest
    from service import service_manager

    vertices, faces = _plane()
    snapshot = _capture(vertices, faces)
    block = {"mesh": SimpleNamespace(vertices=vertices, faces=faces, metadata={}),
             "workpiece_frame_id": "frame"}
    old_result = object()
    dispatched = [old_result]
    cancelled = {"value": False}

    @contextmanager
    def guard(*_args):
        yield True

    class Reservation:
        def resize(self, _size):
            pass
        def close(self):
            pass
    class DynamicMemory:
        def get_block(self, _name):
            return block
        guard_block_version = staticmethod(guard)
    class ModelContent:
        def reserve_auxiliary_memory(self, _size):
            return Reservation()

    manager = object.__new__(service_manager.ServiceManager)
    manager._memory_manager = SimpleNamespace(dynamic_memory=DynamicMemory())
    manager._model_content = ModelContent()
    manager._lock = RLock()
    manager._tasks = {"task": {"request_context": {"request_id": "request"}}}
    manager._requester = "test"
    manager._thread_processor = SimpleNamespace(has_permit=lambda _requester: True)
    manager._report_long_task_progress = lambda *_args: None
    manager._display = SimpleNamespace(dispatch_result=dispatched.append)
    manager.is_cancelled = lambda _task_id: cancelled["value"]
    manager._begin_commit = lambda _task_id: pytest.fail("cancelled run reached commit")
    manager._computation = SimpleNamespace(run_oneshot=lambda _r, _t, run, **_kw: run())

    def planner(*_args, **_kwargs):
        cancelled["value"] = True
        return SimpleNamespace(point_count=55)
    monkeypatch.setattr(service_manager, "geometry_for", lambda _mesh: None)
    monkeypatch.setattr("service.execution.one_shot_compute.surface_path.plan_surface_path", planner)
    with pytest.raises(CancelledError):
        manager._handle_surface_path("task", "part", 1, "frame", snapshot,
                                     input_digest(snapshot), PathParameters(10, 5, 0))
    assert dispatched == [old_result]


def test_359_reclip_and_cancel_leave_only_unique_completed_event_records():
    scene = _scene()
    for index in (1, 2):
        scene["annotations"][0]["rings"][0]["pixels"][index][0] = 359.
    vertices, faces = _plane()
    snapshot = _capture(vertices, faces, scene)
    events = []
    result = surface_path.plan_surface_path(vertices, faces, snapshot, PathParameters(10, 5, 0),
                                            event_sink=events.append)
    segments = sum(len(block.segments) for block in result.blocks)
    assert segments == 55
    attempts = [item for item in events if item.get("type") == "attempt"]
    assert len(attempts) == 1
    assert attempts[0]["attempt_id"] == 2
    assert attempts[0]["reclip_count"] == 1
    assert attempts[0]["status"] == "validated"
    for tag in ("published_segment", "support_intervals"):
        keys = [(item["block"], item["segment"]) for item in events if item["type"] == tag]
        assert len(keys) == segments
        assert len(keys) == len(set(keys))

    class Cancelled(Exception):
        pass
    cancelled_events = []
    def cancel_after_first_record():
        if cancelled_events:
            raise Cancelled()
    with pytest.raises(Cancelled):
        surface_path.plan_surface_path(vertices, faces, snapshot, PathParameters(10, 5, 0),
                                       check_cancelled=cancel_after_first_record,
                                       event_sink=cancelled_events.append)
    assert cancelled_events and cancelled_events[0].get("type") == "attempt"
    assert cancelled_events[0]["attempt_id"] == 2
    assert cancelled_events[0]["reclip_count"] == 1
    assert all(item["type"] not in ("published_segment", "support_intervals")
                                    for item in cancelled_events)

