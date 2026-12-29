"""Exercise the thickness feature through the real workbench entry points."""

from dataclasses import replace
from threading import Event
from time import monotonic, sleep

import numpy as np
import pytest
import trimesh
from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDockWidget, QMenu

from core.contracts.model_messages import ModelUpdated
from core.contracts.ui_messages import CommandReply, DEFECT_IMPORT_ACTION, DEFECT_PROJECT_ACTION, TaskEvent
from interaction.gui import main_window
from interaction.gui.workbench_window import create_workbench_window
from main import build_app_context
from service.execution.one_shot_compute import surface_thickness
from service.execution.one_shot_compute.model_memory_budget import GIB, MemorySample


def _wait(app, predicate):
    deadline = monotonic() + 15
    while monotonic() < deadline:
        app.processEvents()
        if predicate():
            return
        sleep(.01)
    pytest.fail("The workbench did not reach the expected thickness state")


def _set_memory_sample(monkeypatch, context):
    # Exercise admission with a repeatable sample while retaining the real shared reservations.
    sample = MemorySample(32 * GIB, 24 * GIB, 30 * GIB, 40 * GIB, "test",
                          valid_fields=("T", "A", "K"))
    monkeypatch.setattr(context.svc._model_content, "_memory_sampler", lambda: sample)


@pytest.fixture
def native_workbench(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    if app.platformName() == "offscreen":
        pytest.skip("This test verifies the normal VTK workbench")
    monkeypatch.setattr(main_window, "QSettings", lambda *_: QSettings(
        str(tmp_path / "thickness.ini"), QSettings.Format.IniFormat,
    ))
    windows = []

    def open_window():
        context = build_app_context(max_workers=2)
        _set_memory_sample(monkeypatch, context)
        window = create_workbench_window(context, mode="normal")
        windows.append((context, window))
        window.show()
        return app, window

    yield open_window
    for context, window in windows:
        window.close()
        app.processEvents()
        context.throttle.stop()
        context.svc.stop()
        context.log_svc.close()


def _plane(path):
    trimesh.Trimesh([[-10, -10, 0], [40, -10, 0], [40, 40, 0], [-10, 40, 0]],
                    [[0, 1, 2], [0, 2, 3]], process=False).export(path)
    return path


def _confirm_points(app, window, data):
    thickness = window._thickness
    actions = window._action_registry.actions
    history = window._controller._undo_session.history
    _wait(app, lambda: actions["import.thickness"].isEnabled() and not history.pending)
    actions["import.thickness"].trigger()
    dialog = thickness._import_dialog
    dialog.path.setText(str(data))
    dialog.preview_button.click()
    _wait(app, lambda: not thickness._pending)
    assert dialog.confirm_button.isEnabled(), dialog.preview_label.text()
    dialog.confirm_button.click()
    _wait(app, lambda: actions["thickness.generate"].isEnabled() and not history.pending)
    return thickness._key(thickness._target())


def _submit_field(window, step=5, spacing=20):
    window._action_registry.actions["thickness.generate"].trigger()
    dialog = window._thickness._generate_dialog
    dialog.d.setValue(step)
    dialog.s.setValue(spacing)
    dialog.submit.click()


def test_foldback_readout_names_both_sweep_pairs(native_workbench, tmp_path):
    app, window = native_workbench()
    thickness = window._thickness
    window._controller.submit("import.workpiece", {"path": str(_plane(tmp_path / "part.stl"))})
    data = tmp_path / "foldback.csv"
    data.write_text("x,y,z,thickness\n0,0,0,100\n5,0,0,100\n10,0,0,100\n"
                    "10,20,0,100\n5,20,0,100\n0,20,0,100\n"
                    "0,0.5,0,140\n5,0.5,0,140\n10,0.5,0,140\n", encoding="utf-8")
    key = _confirm_points(app, window, data)
    _submit_field(window)
    _wait(app, lambda: thickness._groups[key].field is not None)
    field = thickness._groups[key].field.field
    point = np.array([5., 10.25, 0.])
    face = next(face for face in field._source_triangles
                if field.sample(point, face).reason == "ambiguous_coverage")
    thickness._face_clicked(key[0], face, point)
    assert thickness.panel.readout.text().splitlines() == [
        "缺测·扫线覆盖歧义", "扫线 1–2 · 文件行 2、3、4、5、6、7", "扫线 2–3 · 文件行 5、6、7、8、9、10",
    ]
    tooltip = thickness.panel.status.toolTip()
    assert "扫线覆盖歧义" in tooltip and "扫线 1–2" in tooltip and "扫线 2–3" in tooltip
    thickness._raw_table_clicked(7, 0)
    assert "实测 140" in thickness.panel.readout.text() and "文件行 9" in thickness.panel.readout.text()


def test_thickness_switch_disables_capabilities_and_dock(native_workbench, monkeypatch, tmp_path):
    monkeypatch.setenv("ORTPSS_THICKNESS", "0")
    app, window = native_workbench()
    controller = window._controller
    actions = window._action_registry.actions
    _wait(app, lambda: "thickness.generate" in controller._capabilities)
    assert not controller._capabilities["import.thickness"].available
    assert not controller._capabilities["thickness.generate"].available
    assert window._thickness is None
    assert window.findChild(QDockWidget, "thicknessDock") is None
    controller.submit("import.workpiece", {"path": str(_plane(tmp_path / "part.stl"))})
    history = controller._undo_session.history
    _wait(app, lambda: controller._projection_target() is not None and not history.pending)
    for name in ("import.thickness", "thickness.generate", "view.thickness"):
        assert not actions[name].isVisible() and not actions[name].isEnabled()
    assert controller._capabilities["import.workpiece"].available
    assert actions["history.undo"].isEnabled()


def test_query_marker_tracks_hits_and_clears_on_workspace_changes(native_workbench, tmp_path):
    app, window = native_workbench()
    thickness = window._thickness
    controller = window._controller
    controller.submit("import.workpiece", {"path": str(_plane(tmp_path / "part.stl"))})
    data = tmp_path / "reads.csv"
    data.write_text("x,y,z,thickness\n0,0,0,100\n5,0,0,105\n10,0,0,110\n"
                    "10,20,0,120\n5,20,0,115\n0,20,0,110\n"
                    "0,40,0,120\n5,40,0,125\n10,40,0,130\n", encoding="utf-8")
    key = _confirm_points(app, window, data)
    _submit_field(window)
    _wait(app, lambda: thickness._groups[key].field is not None)
    viewport = window._viewport
    plotter = viewport.plotter
    renderer = plotter.renderer
    plotter.view_xy(render=False)
    plotter.render()
    layers = thickness.layers._layers[key[0]]
    raw_actor, field_actor = layers.raw, layers.field
    original_visibility = (raw_actor.GetVisibility(), field_actor.GetVisibility())
    camera = renderer.GetActiveCamera()
    camera_state = (camera.GetPosition(), camera.GetFocalPoint(), camera.GetViewUp())

    def capture_layers():
        plotter.render_window.Render()
        return plotter.screenshot().copy()

    raw_actor.SetVisibility(False)
    field_actor.SetVisibility(False)
    front_empty = capture_layers()
    raw_actor.SetVisibility(True)
    front_raw = capture_layers()
    raw_actor.SetVisibility(False)
    field_actor.SetVisibility(True)
    front_field = capture_layers()
    assert np.any(front_raw != front_empty)
    assert np.any(front_field != front_empty)

    camera.Azimuth(180)
    raw_actor.SetVisibility(False)
    field_actor.SetVisibility(False)
    back_empty = capture_layers()
    raw_actor.SetVisibility(True)
    back_raw = capture_layers()
    raw_actor.SetVisibility(False)
    field_actor.SetVisibility(True)
    back_field = capture_layers()
    assert np.array_equal(back_raw, back_empty)
    assert np.array_equal(back_field, back_empty)

    camera.SetPosition(*camera_state[0])
    camera.SetFocalPoint(*camera_state[1])
    camera.SetViewUp(*camera_state[2])
    raw_actor.SetVisibility(original_visibility[0])
    field_actor.SetVisibility(original_visibility[1])
    plotter.render_window.Render()
    thickness.panel.query_toggle.setChecked(True)
    legend = thickness.layers._legend[1]
    legend_image = legend.GetMapper().GetInput()
    legend_width, legend_height, _ = legend_image.GetDimensions()
    assert legend_height > legend_width and not legend.GetPickable()
    assert legend_image.GetScalarComponentAsDouble(0, 0, 0, 3) == 0
    legend_x, _ = legend.GetPositionCoordinate().GetComputedDisplayValue(renderer)
    right = renderer.GetOrigin()[0] + renderer.GetSize()[0]
    assert right - legend_x - legend_width == pytest.approx(round(16 * plotter.devicePixelRatioF()), abs=1)

    def click(world):
        x, y, _ = viewport._display_of_world(renderer, world)
        ratio = plotter.devicePixelRatioF()
        position = QPoint(round(x / ratio), plotter.height() - 1 - round(y / ratio))
        QTest.mouseClick(plotter, Qt.MouseButton.LeftButton, pos=position)
        app.processEvents()
        marker = thickness.layers._query_marker
        assert marker is not None
        _, dot, caption, anchor = marker
        assert dot.GetPosition() == pytest.approx(world, abs=.25)
        assert anchor.GetValue() == dot.GetPosition()
        return dot, caption

    def cleared(marker):
        assert thickness.layers._query_marker is None
        assert all(not renderer.HasViewProp(prop) for prop in marker)

    raw_point, face_point = (5., 20., 0.), (2.5, 10., 0.)
    raw_marker = click(raw_point)
    assert not any(prop.GetPickable() for prop in raw_marker)
    raw_size = raw_marker[1].GetMapper().GetInput().GetDimensions()
    assert thickness.panel.readout.text().startswith("实测 115 ")
    assert click(raw_point) == raw_marker
    face_marker = click(face_point)
    assert face_marker == raw_marker
    assert face_marker[1].GetMapper().GetInput().GetDimensions() == raw_size
    assert thickness.panel.readout.text().startswith("插值 ")
    assert float(thickness.panel.readout.text().split()[1]) == pytest.approx(107.5, abs=.3)

    thickness.panel.field_toggle.click()
    cleared(face_marker)
    assert thickness.layers._legend is None and not renderer.HasViewProp(legend)
    raw_marker = click(raw_point)
    thickness.panel.raw_toggle.click()
    cleared(raw_marker)
    thickness.panel.raw_toggle.click()
    raw_marker = click(raw_point)
    thickness.panel.query_toggle.setChecked(False)
    cleared(raw_marker)

    thickness.panel.query_toggle.setChecked(True)
    raw_marker = click(raw_point)
    controller.submit("import.workpiece", {"path": str(_plane(tmp_path / "other.stl"))})
    _wait(app, lambda: thickness._target() is not None and thickness._target()[0] != key[0])
    cleared(raw_marker)


def test_generation_stays_with_origin_during_another_stl_import(native_workbench, monkeypatch, tmp_path):
    app, window = native_workbench()
    thickness = window._thickness
    controller = window._controller
    history = controller._undo_session.history
    controller.submit("import.workpiece", {"path": str(_plane(tmp_path / "origin.stl"))})
    data = tmp_path / "reads.csv"
    data.write_text("x,y,z,thickness\n0,0,0,100\n5,0,0,105\n10,0,0,110\n"
                    "10,20,0,120\n5,20,0,115\n0,20,0,110\n", encoding="utf-8")
    key = _confirm_points(app, window, data)
    cursor = history.cursor
    other = tmp_path / "other.stl"
    trimesh.creation.box().export(other)
    entered, finish = Event(), Event()
    generate_field = surface_thickness.generate_field

    def hold_generation(*args, **kwargs):
        entered.set()
        assert finish.wait(30), "Test did not release the worker"
        return generate_field(*args, **kwargs)

    monkeypatch.setattr(surface_thickness, "generate_field", hold_generation)
    cancel_requests = []
    send = controller._gateway.send

    def record_command(command):
        if command.action_id == "task.cancel":
            cancel_requests.append(command.payload["task_id"])
        return send(command)

    monkeypatch.setattr(controller._gateway, "send", record_command)
    try:
        _submit_field(window)
        generation_id = next(iter(thickness._pending))
        _wait(app, entered.is_set)
        import_id = controller.submit("import.workpiece", {"path": str(other)})
        _wait(app, lambda: thickness._target() is not None and thickness._target()[0] != key[0]
              and import_id in controller._live_tasks and controller._live_tasks[import_id].status == "succeeded")
        other_block = thickness._target()[0]
        assert generation_id in thickness._pending, f"Selecting {other_block} sent task.cancel for {cancel_requests}"
        assert generation_id not in cancel_requests
        assert thickness.panel.table.rowCount() == 0
        assert thickness._groups[key].field is None
        finish.set()
        _wait(app, lambda: thickness._groups[key].field is not None and not history.pending
              and controller._live_tasks[generation_id].status == "succeeded")
        original = thickness._groups[key]
        assert original.field.field.sample((2.5, 10, 0)).value_um == pytest.approx(107.5)
        assert history.cursor == cursor + 2 and history.records[-2].label == "生成膜厚云图"
        assert thickness._target()[0] == other_block and thickness.panel.table.rowCount() == 0
        assert thickness.layers._layers[key[0]].field.GetVisibility()
        assert other_block not in thickness.layers._layers and len(thickness._groups) == 1

        thickness._target_selected(key[0])
        assert thickness.panel.table.rowCount() == 6
        assert thickness.layers._legend is not None
        _wait(app, lambda: thickness.panel.generate_button.isEnabled())
        entered.clear()
        finish.clear()
        _submit_field(window, spacing=19)
        cancelled_id = next(iter(thickness._pending))
        _wait(app, entered.is_set)
        thickness._target_selected(other_block)
        cursor_before_cancel = history.cursor
        assert controller.submit("task.cancel", {"task_id": cancelled_id})
        finish.set()
        _wait(app, lambda: controller._live_tasks[cancelled_id].status == "cancelled" and not history.pending)
        assert cancel_requests == [cancelled_id]
        assert "取消" in window.statusBar().currentMessage()
        assert thickness._groups[key] is original and history.cursor == cursor_before_cancel
    finally:
        finish.set()


def test_ordered_thickness_preview_generation_and_pose_history(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    if app.platformName() == "offscreen":
        pytest.skip("This test verifies the normal VTK workbench")
    monkeypatch.setattr(main_window, "QSettings", lambda *_: QSettings(
        str(tmp_path / "thickness.ini"), QSettings.Format.IniFormat,
    ))
    model_file = _plane(tmp_path / "part.stl")
    data = tmp_path / "reads.csv"
    data.write_text("x,y,z,thickness\n0,0,0,100\n5,0,0,105\n10,0,0,110\n"
                    "10,20,0,120\n5,20,0,115\n0,20,0,110\n", encoding="utf-8")
    context = build_app_context(max_workers=2)
    _set_memory_sample(monkeypatch, context)
    window = create_workbench_window(context, mode="normal")
    window.show()
    thickness = window._thickness
    controller = window._controller
    history = controller._undo_session.history
    actions = window._action_registry.actions
    try:
        assert actions["view.thickness"].isVisible() and actions["view.thickness"].isEnabled()
        import_actions = window.findChild(QMenu, "menuImport").actions()
        view_actions = window.findChild(QMenu, "menuView").actions()
        generate_action = actions["thickness.generate"]
        assert view_actions[view_actions.index(actions["view.thickness"]) + 1] is generate_action
        assert generate_action not in import_actions
        assert all(action.data() != DEFECT_IMPORT_ACTION for action in import_actions)
        assert actions[DEFECT_PROJECT_ACTION] in import_actions
        controller.submit("import.workpiece", {"path": str(model_file)})
        _wait(app, lambda: thickness._target() is not None and actions["import.thickness"].isEnabled()
              and not history.pending)
        target = thickness._target()
        block = target[0]
        key = thickness._key(target)
        imported = history.cursor

        actions["import.thickness"].trigger()
        dialog = thickness._import_dialog
        dialog.path.setText(str(data))
        dialog.preview_button.click()
        _wait(app, dialog.confirm_button.isEnabled)
        digest = thickness._preview.batch.digest
        with data.open("a", encoding="utf-8") as file:
            file.write("0,0,0,999\n")
        dialog.confirm_button.click()
        _wait(app, lambda: key in thickness._groups and actions["thickness.generate"].isEnabled())
        measurement = thickness._groups[key].measurement
        assert len(measurement.preview.batch.rows) == 6 and measurement.preview.batch.digest == digest
        assert thickness.panel.table.rowCount() == 6
        assert history.cursor == imported + 1
        assert thickness.layers._layers[block].raw.GetVisibility()

        generate_action.trigger()
        dialog = thickness._generate_dialog
        dialog.d.setValue(5)
        dialog.s.setValue(20)
        dialog.inspect.click()
        _wait(app, lambda: "扫线 1 · 有效段文件行 2–4" in dialog.diagnostics.toPlainText()
              and actions["thickness.generate"].isEnabled())
        assert history.cursor == imported + 1
        dialog.submit.click()
        _wait(app, lambda: thickness._groups[key].field is not None and not history.pending)
        field = thickness._groups[key].field.field
        assert len(field.faces) and thickness.layers._layers[block].field.GetVisibility()
        assert thickness.layers._legend is not None
        thickness._raw_table_clicked(1, 0)
        assert "实测 105" in thickness.panel.readout.text() and "文件行 3" in thickness.panel.readout.text()
        sample_xyz = np.array([2.5, 10, 0])
        sample_face = next(face for face in field._source_triangles
                           if field.sample(sample_xyz, face).value_um is not None)
        thickness._face_clicked(block, sample_face, sample_xyz)
        assert "插值 107.5" in thickness.panel.readout.text()
        viewport = window._viewport
        plotter = viewport.plotter
        plotter.view_xy(render=False)
        plotter.render()
        thickness.panel.query_toggle.setChecked(True)
        click = viewport._display_of_world(plotter.renderer, sample_xyz)
        assert thickness.layers.pick(tuple(round(value) for value in click[:2]), plotter.renderer)
        assert thickness.panel.readout.text().startswith("插值 ")
        thickness._face_clicked(block, sample_face, np.array([12, 10, 0]))
        assert thickness.panel.readout.text() == "缺测"
        assert history.cursor == imported + 2

        data.unlink()
        controller._undo_session.move("undo")
        assert thickness._groups[key].field is None
        controller._undo_session.move("undo")
        assert key not in thickness._groups
        controller._undo_session.move("redo")
        controller._undo_session.move("redo")
        assert thickness._groups[key].measurement is measurement and thickness._groups[key].field.field is field

        thickness.panel.raw_toggle.click()
        assert not thickness.layers._layers[block].raw.GetVisibility()
        assert thickness.layers._layers[block].field.GetVisibility()
        controller._undo_session.move("undo")
        assert thickness.layers._layers[block].raw.GetVisibility()
        revision = thickness._target()[2]
        controller.submit("model.transform", {"block": block, "matrix": [
            0, -1, 0, 4, 1, 0, 0, 7, 0, 0, 1, 2, 0, 0, 0, 1,
        ]})
        _wait(app, lambda: thickness._target()[2] > revision and not history.pending)
        assert thickness.layers._layers[block].raw.GetMapper().GetInput().GetPoint(0) == pytest.approx((4, 7, 2))
        thickness._face_clicked(block, sample_face, np.array([-6, 9.5, 2]))
        assert "插值 107.5" in thickness.panel.readout.text()

        revision = thickness._target()[2]
        controller.submit("model.transform", {"block": block, "matrix": [
            -1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
        ]})
        _wait(app, lambda: thickness._target()[2] > revision and not history.pending)
        assert block not in thickness.layers._layers and thickness.panel.table.rowCount() == 6
        assert "未绑定" in thickness.panel.status.text()
        controller._undo_session.move("undo")
        _wait(app, lambda: block in thickness.layers._layers and not history._move)
        assert thickness.layers._layers[block].raw.GetVisibility()
        controller._undo_session.move("redo")
        _wait(app, lambda: block not in thickness.layers._layers and not history._move)
        assert thickness.panel.table.rowCount() == 6
    finally:
        window.close()
        app.processEvents()
        context.throttle.stop()
        context.svc.stop()
        context.log_svc.close()

def _pose_with_visible_thickness(native_workbench, tmp_path):
    app, window = native_workbench()
    window._controller.submit("import.workpiece", {"path": str(_plane(tmp_path / "pose.stl"))})
    data = tmp_path / "pose-points.csv"
    data.write_text("x,y,z,thickness\n0,0,0,100\n5,0,0,105\n10,0,0,110\n"
                    "10,20,0,120\n5,20,0,115\n0,20,0,110\n", encoding="utf-8")
    key = _confirm_points(app, window, data)
    _submit_field(window)
    thickness = window._thickness
    _wait(app, lambda: thickness._groups[key].field is not None)
    thickness.panel.query_toggle.setChecked(True)
    viewport = window._viewport
    plotter = viewport.plotter
    window.activateWindow()
    plotter.setFocus()
    window._on_toggle_pca_ball(True)
    _wait(app, lambda: viewport._pca_renderer is not None)
    viewport.set_pose_edit_active(True)
    block = key[0]
    field = thickness.layers._layers[block].field
    assert field.GetVisibility() and thickness.layers._query_target == block
    return app, window, block


def _gizmo_points(window):
    viewport = window._viewport
    plotter = viewport.plotter
    x, y, _ = viewport._display_of_world(viewport._pca_renderer, (0, 0, 0))
    ratio = plotter.devicePixelRatioF()
    center = QPoint(round(x / ratio), plotter.height() - 1 - round(y / ratio))
    return center, center + QPoint(40, -24)


def _gesture(window, operation):
    plotter = window._viewport.plotter
    center, moved = _gizmo_points(window)
    QTest.mousePress(plotter, Qt.MouseButton.LeftButton, pos=center)
    assert window._viewport.is_dragging()
    if operation != "click":
        QTest.mouseMove(plotter, moved)
    if operation == "escape":
        QTest.keyClick(plotter, Qt.Key.Key_Escape)
        assert not window._viewport.is_dragging()
    QTest.mouseRelease(plotter, Qt.MouseButton.LeftButton, pos=center if operation == "click" else moved)


def _reject_transform(window, signal):
    request = signal["request"]
    window._forward_display(CommandReply(
        "command_reply", signal["task_id"], signal["kind"], request["project_id"],
        request["ui_generation"], "rejected", "live", message="test rejection",
    ))


@pytest.mark.parametrize("second", ["click", "escape"])
def test_pending_pose_keeps_native_thickness_hidden_until_rejection(native_workbench, tmp_path, second):
    app, window, block = _pose_with_visible_thickness(native_workbench, tmp_path)
    requests = []
    window._biz.register_handler("model.transform", lambda signal: requests.append(signal) or True)
    layers = window._thickness.layers
    visibility = layers._layers[block].field
    restored = []
    window._controller.pose_preview_rejected.connect(restored.append)
    _gesture(window, "move")
    assert len(requests) == 1 and not visibility.GetVisibility() and layers._query_target is None
    _gesture(window, second)
    assert len(requests) == 1 and not restored
    assert not visibility.GetVisibility() and layers._query_target is None
    view = window._viewport
    x, y, _ = view._display_of_world(view.plotter.renderer, (2.5, 10, 0))
    assert not layers.pick((round(x), round(y)), view.plotter.renderer)
    _reject_transform(window, requests[0])
    _reject_transform(window, requests[0])
    _wait(app, lambda: visibility.GetVisibility() and layers._query_target == block)
    assert restored == [block]


@pytest.mark.parametrize("latest", ["rejected", "succeeded"])
def test_late_committed_geometry_preserves_new_native_pose_preview(native_workbench, tmp_path, latest):
    app, window, block = _pose_with_visible_thickness(native_workbench, tmp_path)
    controller = window._controller
    viewport = window._viewport
    initial_version = window._model_versions[block]
    old_geometry = []

    def delay(result):
        if isinstance(result, ModelUpdated) and result.block == block and not old_geometry:
            old_geometry.append(result)
        else:
            window._forward_display(result)

    window._display.set_sink(delay)
    _gesture(window, "move")
    _wait(app, lambda: old_geometry and any(
        event.status == "succeeded" and event.diagnostics["action_id"] == "model.transform"
        for event in controller._live_tasks.values()
    ))
    result = old_geometry[0]
    assert result.version > initial_version
    requests = []
    window._biz.register_handler("model.transform", lambda signal: requests.append(signal) or True)
    _gesture(window, "move")
    assert len(requests) == 1
    preview_actor = viewport._models[block]["actor"]
    preview_matrix = tuple(preview_actor.GetMatrix().GetElement(i, j) for i in range(4) for j in range(4))
    assert preview_matrix != tuple(np.eye(4).ravel())
    window._forward_display(result)
    app.processEvents()
    assert viewport._models[block]["actor"] is preview_actor
    assert tuple(preview_actor.GetMatrix().GetElement(i, j) for i in range(4) for j in range(4)) == preview_matrix
    layers = window._thickness.layers
    assert not layers._layers[block].field.GetVisibility() and layers._query_target is None

    if latest == "rejected":
        _reject_transform(window, requests[0])
    else:
        signal = requests[0]
        command = signal["request"]
        result = replace(result, version=result.version + 1)
        window._forward_display(TaskEvent(
            signal["task_id"], signal["task_id"], command["project_id"], command["ui_generation"],
            None, 10000, "succeeded", diagnostics={"action_id": signal["kind"], "block": block,
                                                   "message": "已完成", "version": result.version},
        ))
        app.processEvents()
        assert viewport._models[block]["actor"] is preview_actor
        assert not layers._layers[block].field.GetVisibility()
        window._forward_display(result)
    _wait(app, lambda: window._model_versions[block] == result.version and
          layers._layers[block].field.GetVisibility() and layers._query_target == block)
    committed = viewport._models[block]["actor"]
    assert committed is not preview_actor
    assert committed.GetMapper().GetInput().GetBounds() == pytest.approx(result.mesh.bounds.T.ravel())
    assert tuple(committed.GetMatrix().GetElement(i, j) for i in range(4) for j in range(4)) == pytest.approx(np.eye(4).ravel())
