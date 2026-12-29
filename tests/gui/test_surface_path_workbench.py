"""Exercise TASK-017 with the regular workbench and native path frames."""
from unittest.mock import patch
from dataclasses import replace

import pytest

from core.contracts.surface_path import SURFACE_PATH_ACTION, SurfacePathUpdated, input_digest, projection_snapshot
from core.contracts.ui_messages import DEFECT_PROJECT_ACTION, CommandReply
from core.contracts.workpiece_geometry import geometry_for, set_geometry


pytest.importorskip("shapely", minversion="2.1.2")


def test_surface_path_native_commit_undo_and_failed_registration(monkeypatch, tmp_path):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from interaction.gui import main_window
    from interaction.gui.defect_projection_dialog import SAMPLE_SCENE
    from interaction.gui.workbench_window import create_workbench_window
    from main import build_app_context
    from test_defect_projection import wait_for

    settings = QSettings(str(tmp_path / "workbench.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(main_window, "QSettings", lambda *_: settings)
    app = QApplication.instance() or QApplication([])
    context = build_app_context(max_workers=2)
    window = create_workbench_window(context, mode="normal")
    window.show()
    controller = window._controller
    session = controller._surface_paths
    history = controller._undo_session.history
    panel, viewport = session.panel, session.viewport
    try:
        controller.submit("import.workpiece", {"path": str(SAMPLE_SCENE.with_name("plane.stl"))})
        wait_for(app, lambda: controller._projection_target() is not None
                 and viewport.path_model_actor(controller._projection_target()[0]) is not None)
        window._action_registry.actions[DEFECT_PROJECT_ACTION].trigger()
        projection = controller._projection_dialog
        assert projection.load_scene(SAMPLE_SCENE)
        projection.project.click()
        wait_for(app, lambda: controller._projection_result is not None)
        projection.hide()

        window._action_registry.actions[SURFACE_PATH_ACTION].trigger()
        assert session.dialog.isVisible()
        cursor = history.cursor
        session._generate.click()
        wait_for(app, lambda: panel.path is not None or (session.run is None and session.presentation is None))
        assert panel.path is not None, session._message.text()
        original = panel.path
        assert panel.table.rowCount() == original.path.point_count
        assert set(viewport.path_frame_actors()) == session.names
        assert original.path.max_step_mm <= original.params.step_mm + 1e-7
        assert history.cursor == cursor + 1
        assert viewport._path_cover is None

        add = viewport.add_overlay

        def fail_after_native_registration(name, mesh, **style):
            if name.startswith("surface_path:") and not fail_after_native_registration.failed:
                fail_after_native_registration.failed = True
                viewport.plotter.add_mesh(mesh, name=name, reset_camera=False, render=False)
                raise RuntimeError("injected partial actor registration")
            return add(name, mesh, **style)

        fail_after_native_registration.failed = False
        session._fields["row_mm"].setValue(7)
        with patch.object(viewport, "add_overlay", side_effect=fail_after_native_registration):
            session._generate.click()
            wait_for(app, lambda: fail_after_native_registration.failed and session.presentation is None)
        assert panel.path is original
        assert history.cursor == cursor + 1 and not history.pending
        assert viewport._path_cover is None
        assert {name for name in viewport.plotter.renderer.actors if name.startswith("surface_path:")} == session.names

        render = viewport.plotter.render
        render_failures = []

        def fail_first_path_frame():
            if viewport._path_frame_watch is not None and not render_failures:
                render_failures.append(True)
                viewport.plotter.render_window.InvokeEvent("ErrorEvent")
            render()

        with patch.object(viewport.plotter, "render", side_effect=fail_first_path_frame):
            session._generate.click()
            wait_for(app, lambda: render_failures and session.presentation is None)
        assert panel.path is original and history.cursor == cursor + 1
        assert not history.pending and viewport._path_cover is None
        assert "轨迹帧" in session._message.text()

        complete = history.complete
        lost_reservations = []

        def invalidate_at_commit(token, **fields):
            if fields.get("effective") and token in history.pending:
                lost_reservations.append(token)
                complete(token, effective=False)
                return False
            return complete(token, **fields)

        with patch.object(history, "complete", side_effect=invalidate_at_commit):
            session._generate.click()
            wait_for(app, lambda: lost_reservations and session.presentation is None)
        assert panel.path is original and history.cursor == cursor + 1
        assert not history.pending and viewport._path_cover is None

        deliver, watch = controller.handle_result, viewport.watch_path_frame
        outputs, scheduled = [], []

        def hold_output(message):
            if isinstance(message, SurfacePathUpdated):
                outputs.append(message)
                return True
            return deliver(message)

        def hold_frame(*args):
            scheduled.append(args)
            return viewport._frame_number

        session._fields["step_mm"].setValue(.4)
        with patch.object(controller, "handle_result", side_effect=hold_output):
            with patch.object(viewport, "watch_path_frame", side_effect=hold_frame):
                session._generate.click()
                wait_for(app, lambda: outputs and session.run is not None and session.run.succeeded)
                controller._clear_finished_tasks()
                assert panel.path is original and session.presentation is None
                deliver(outputs[0])
                deliver(outputs[0])
                assert len(scheduled) == 1
                assert panel.path is original and viewport._path_cover is not None
                key = scheduled[0][0]
                session.on_frame(key - 1, viewport._frame_number + 1, None, True)
                assert session.presentation.key == key and history.cursor == cursor + 1
        watch(*scheduled[0])
        wait_for(app, lambda: panel.path is not original)
        revised = panel.path
        assert revised.params.row_mm == 7
        assert panel.table.rowCount() == panel.PAGE_SIZE
        last = panel.table.item(panel.PAGE_SIZE - 1, 1).text()
        panel.show_page(1)
        assert int(panel.table.item(0, 1).text()) == int(last) + 1
        assert panel.path is revised
        assert history.cursor == cursor + 2
        session.dialog.hide()
        controller.dispatch("history.undo", "撤销")
        wait_for(app, lambda: panel.path is original)
        controller.dispatch("history.redo", "重做")
        wait_for(app, lambda: panel.path is revised)
        controller.dispatch("history.undo", "撤销")
        wait_for(app, lambda: panel.path is original)
        controller.dispatch("history.undo", "撤销")
        wait_for(app, lambda: panel.path is None)
        assert not viewport.path_frame_actors()
        assert history.cursor == cursor

        controller.dispatch("history.redo", "重做")
        wait_for(app, lambda: panel.path is original)
        controller.begin_pose_preview(original.block)
        wait_for(app, lambda: panel.path is None and session.presentation is None)
        assert not viewport.path_frame_actors()
        controller.end_pose_preview()
        wait_for(app, lambda: panel.path is original)

        mesh = session.geometry[original.block][2]()
        geometry = geometry_for(mesh)
        try:
            set_geometry(mesh, replace(geometry, scale_mm=10))
            controller.availability_changed.emit()
            wait_for(app, lambda: panel.path is None and session.presentation is None)
            session.open()
            session._generate.click()
            assert "尺度" in session._message.text()
            assert history.cursor == cursor + 1 and not history.pending
        finally:
            set_geometry(mesh, geometry)
            controller.availability_changed.emit()
        wait_for(app, lambda: panel.path is original)

        controller.set_model_visible(original.block, False)
        wait_for(app, lambda: panel.path is None and session.presentation is None)
        assert not viewport.path_frame_actors()
        controller.dispatch("history.undo", "撤销")
        wait_for(app, lambda: panel.path is original)
    finally:
        window.close()
        app.processEvents()
        context.throttle.stop()
        context.svc.stop()
        context.log_svc.close()

@pytest.fixture
def planning_workbench(monkeypatch, tmp_path):
    import json
    from shutil import copy2

    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from interaction.gui import main_window
    from interaction.gui.defect_projection_dialog import SAMPLE_SCENE
    from interaction.gui.workbench_window import create_workbench_window
    from main import build_app_context
    from test_defect_projection import wait_for

    settings = QSettings(str(tmp_path / "workbench.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(main_window, "QSettings", lambda *_: settings)
    app = QApplication.instance() or QApplication([])
    context = build_app_context(max_workers=2)
    window = create_workbench_window(context, mode="normal")
    window.show()
    controller = window._controller
    copy2(SAMPLE_SCENE.with_name("scene.png"), tmp_path / "scene.png")

    def import_plane(name):
        model_path = tmp_path / f"{name}.stl"
        copy2(SAMPLE_SCENE.with_name("plane.stl"), model_path)
        assert controller.submit("import.workpiece", {"path": str(model_path)})
        wait_for(app, lambda: (target := controller._projection_target()) is not None
                 and target[4] == str(model_path)
                 and window._viewport.path_model_actor(target[0]) is not None)
        return controller._projection_target()

    def ready_for_planning(*, second_contour=False):
        _, name, revision, _, _ = controller._projection_target()
        scene = json.loads(SAMPLE_SCENE.read_text(encoding="utf-8"))
        scene["mesh"].update(uri=name, mesh_revision=revision)
        outer = {"id": "outer", "role": "outer", "pixels": [[278, 212], [362, 212], [362, 268], [278, 268]]}
        hole = {"id": "hole", "role": "inner", "pixels": [[313, 228.8], [327, 228.8], [327, 251.2], [313, 251.2]]}
        scene["annotations"] = [{"id": "area-A", "kind": "contour", "closed": True, "rings": [outer, hole]}]
        if second_contour:
            scene["annotations"].append({"id": "area-B", "kind": "contour", "closed": True, "rings": [outer, hole]})
        manifest = tmp_path / "plane-hole.json"
        manifest.write_text(json.dumps(scene), encoding="utf-8")
        window._action_registry.actions[DEFECT_PROJECT_ACTION].trigger()
        dialog = controller._projection_dialog
        assert dialog.load_scene(manifest)
        dialog.project.click()
        wait_for(app, lambda: controller._projection_result is not None)
        dialog.hide()
        window._action_registry.actions[SURFACE_PATH_ACTION].trigger()
        return controller._surface_paths

    try:
        yield app, controller, import_plane, ready_for_planning
    finally:
        window.close()
        app.processEvents()
        context.throttle.stop()
        context.svc.stop()
        context.log_svc.close()


def test_workbench_zero_margin_default_and_submission(planning_workbench):
    from test_defect_projection import wait_for

    app, controller, import_plane, ready = planning_workbench
    block, _, revision, frame, _ = import_plane("margin")
    session = ready()
    margin = session._fields["margin_mm"]
    assert margin.value() == 0 and margin.minimum() == 0
    assert session._fields["row_mm"].minimum() > 0 and session._fields["step_mm"].minimum() > 0
    session._generate.click()
    wait_for(app, lambda: session.panel.path is not None or (session.run is None and session.presentation is None))
    result = session.panel.path
    assert result is not None, session._message.text()
    assert result.params.margin_mm == 0
    assert (result.path.rows, len(result.path.blocks), result.path.point_count) == (4, 3, 55)
    assert result.path.length_mm == pytest.approx(250, abs=1e-7)

    _, scene, projection, signature = session.projection.planning_source()
    snapshot = projection_snapshot(scene, projection.result["contours"][0], signature, projection.request_id)
    deliver, replies = controller.handle_result, {}

    def watch_rejection(message):
        if isinstance(message, CommandReply) and message.action_id == SURFACE_PATH_ACTION:
            replies[message.request_id] = message
        return deliver(message)

    with patch.object(controller, "handle_result", side_effect=watch_rejection):
        for bad in ({"margin_mm": -1}, {"row_mm": 0}, {"step_mm": 0}):
            params = {"row_mm": 10, "step_mm": 5, "margin_mm": 0} | bad
            command = controller._gateway.create(SURFACE_PATH_ACTION, payload={
                "block": block, "mesh_revision": revision, "workpiece_frame_id": frame,
                "snapshot": snapshot, "snapshot_digest": input_digest(snapshot), "params": params,
            })
            assert not controller._gateway.send(command)
            wait_for(app, lambda: command.request_id in replies)
            assert replies[command.request_id].status == "rejected"
    assert session.panel.path is result


def test_pose_replay_leaves_earlier_workpiece_undo_reachable(planning_workbench):
    from test_defect_projection import wait_for

    app, controller, import_plane, ready = planning_workbench
    a, *_ = import_plane("earlier")
    b, _, version, frame, _ = import_plane("planned")
    session = ready()
    history = controller._undo_session.history
    controller.set_model_visible(a, False)
    earlier = history.next_record("undo")
    session._generate.click()
    wait_for(app, lambda: session.panel.path is not None or (session.run is None and session.presentation is None))
    assert session.panel.path is not None, session._message.text()
    path_record = history.next_record("undo")
    session.dialog.hide()

    matrix = [1, 0, 0, 2, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    request = controller.submit("model.transform", {"block": b, "matrix": matrix})
    assert request
    wait_for(app, lambda: controller._projection_target()[2] > version
             and any(event.request_id == request and event.status == "succeeded" for event in controller._live_tasks.values())
             and history.can_undo)
    moved = controller._projection_target()[2]
    controller.dispatch("history.undo", "撤销位姿")
    wait_for(app, lambda: controller._projection_target()[2] > moved
             and history.can_undo and session.presentation is None)
    assert controller._projection_target()[3] == frame
    assert session.panel.path is None and not session.viewport.path_frame_actors()
    assert path_record not in history.records
    assert history.next_record("undo") is earlier
    controller.dispatch("history.undo", "撤销隐藏")
    assert controller.state.entities[f"live:{a}"]["visible"]
    assert session.panel.path is None


def test_committed_annotation_label_tracks_failure_replay_and_pages(planning_workbench):
    from test_defect_projection import wait_for

    app, controller, import_plane, ready = planning_workbench
    import_plane("annotation")
    session = ready(second_contour=True)
    panel = session.panel
    session._fields["step_mm"].setValue(.25)
    session._generate.click()
    wait_for(app, lambda: panel.path is not None or (session.run is None and session.presentation is None))
    first = panel.path
    assert first is not None, session._message.text()
    assert "area-A" in panel._path_summary.text()
    session._contour.setCurrentIndex(session._contour.findData("area-B"))
    assert panel.path is first and "area-A" in panel._path_summary.text()
    with patch.object(session.viewport, "add_path_overlay", side_effect=RuntimeError("injected actor failure")) as add:
        session._generate.click()
        wait_for(app, lambda: add.called and session.presentation is None)
    assert panel.path is first and "area-A" in panel._path_summary.text()
    session._generate.click()
    wait_for(app, lambda: panel.path is not first)
    second = panel.path
    assert first.params == second.params and second.annotation_id == "area-B"
    assert "area-B" in panel._path_summary.text()
    panel.show_page(1)
    assert panel.page == 1 and "area-B" in panel._path_summary.text()
    session.dialog.hide()
    controller.dispatch("history.undo", "撤销")
    wait_for(app, lambda: panel.path is first)
    assert "area-A" in panel._path_summary.text()
    controller.dispatch("history.redo", "重做")
    wait_for(app, lambda: panel.path is second)
    assert "area-B" in panel._path_summary.text()


def test_incomplete_scan_refuses_replacement_in_workbench(planning_workbench):
    from service.execution.one_shot_compute import surface_path
    from test_defect_projection import wait_for

    app, controller, import_plane, ready = planning_workbench
    import_plane("coverage")
    session = ready()
    session._generate.click()
    wait_for(app, lambda: session.panel.path is not None or (session.run is None and session.presentation is None))
    before = session.panel.path
    assert before is not None, session._message.text()
    history = controller._undo_session.history
    cursor = history.cursor
    actors = session.viewport.path_frame_actors()
    events = set(controller._live_tasks)

    segment = surface_path._segments_on_faces
    omitted = []

    def omit_first_row(chart, start, end, kind, step, check, maximum):
        # On this unrotated plane, the first scan lies below y=-10 mm.
        if kind == "scan" and start[1] + chart.origin[1] < -10:
            omitted.append(start)
            return [], maximum
        return segment(chart, start, end, kind, step, check, maximum)

    session._fields["row_mm"].setValue(9)
    with patch.object(surface_path, "_segments_on_faces", side_effect=omit_first_row):
        session._generate.click()
        wait_for(app, lambda: omitted and session.run is None and session.presentation is None)
    terminal = [event for task_id, event in controller._live_tasks.items() if task_id not in events
                and event.diagnostics.get("action_id") == SURFACE_PATH_ACTION]
    assert len(terminal) == 1 and terminal[0].status == "failed"
    assert "扫描" in terminal[0].diagnostics["message"] or "覆盖" in terminal[0].diagnostics["message"]
    assert session.panel.path is before and session.viewport.path_frame_actors() == actors
    assert history.cursor == cursor and not history.pending

@pytest.mark.parametrize("parallel_projection", [0, 1], ids=["perspective", "parallel"])
def test_surface_path_scan_colors_are_visible_only_from_front(planning_workbench, parallel_projection):
    import numpy as np

    from test_defect_projection import wait_for

    app, controller, import_plane, ready = planning_workbench
    import_plane("sided")
    session = ready()
    session._generate.click()
    wait_for(app, lambda: session.panel.path is not None)
    for name, actor in session.viewport._overlays.items():
        if name.startswith("surface_projection_"):
            actor.VisibilityOff()

    plotter = session.viewport.plotter
    camera = plotter.camera
    camera.SetFocalPoint(0, 0, 0)
    camera.SetViewUp(0, -1, 0)
    camera.SetParallelProjection(parallel_projection)
    camera.SetParallelScale(88)
    plotter.renderer.ResetCameraClippingRange()

    def color_pixel_counts(sign):
        camera.SetPosition(0, 0, sign * 500)
        plotter.renderer.ResetCameraClippingRange()
        plotter.render_window.Render()
        pixels = plotter.screenshot()[:, :, :3].astype(float)
        return tuple(int(np.count_nonzero(np.max(np.abs(pixels - np.asarray(rgb)), axis=2) < 10))
                     for rgb in ([41, 212, 250], [255, 189, 84]))

    front = color_pixel_counts(-1)
    assert front[0] > 20 and front[1] > 20
    back = color_pixel_counts(1)
    assert back == (0, 0)
    restored = color_pixel_counts(-1)
    assert restored[0] > 20 and restored[1] > 20

