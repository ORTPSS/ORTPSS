"""Regression coverage for projection-dialog annotations entering path planning."""
from __future__ import annotations

import json
from copy import deepcopy
from time import monotonic, sleep

import pytest


def _wait_for(app, predicate, timeout=30):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        app.processEvents()
        if predicate():
            return
        sleep(0.01)
    pytest.fail("Expected projection/planning state did not arrive")


def _annotations():
    return [{"id": "outline", "kind": "contour", "closed": True, "rings": [
        {"id": "outer-1", "role": "outer", "pixels": [[278., 212.], [362., 212.], [362., 268.], [278., 268.]]},
        {"id": "inner-1", "role": "inner", "pixels": [[313., 228.8], [327., 228.8], [327., 251.2], [313., 251.2]]},
    ]}]


@pytest.mark.parametrize("entry", ["vertex_table", "edited_vertex_table"])
def test_vertex_table_scene_is_used_for_projection_and_planning(monkeypatch, tmp_path, entry):
    """Both authoring routes must plan from the exact scene accepted by projection."""
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from core.contracts.ui_messages import DEFECT_PROJECT_ACTION
    from interaction.gui import main_window
    from interaction.gui.defect_projection_dialog import SAMPLE_SCENE, scene_signature
    from interaction.gui.workbench_window import create_workbench_window
    from main import build_app_context

    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / "workbench.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(main_window, "QSettings", lambda *_: settings)
    context = build_app_context(max_workers=2)
    window = create_workbench_window(context, mode="normal")
    window.show()
    controller = window._controller
    viewport = controller._surface_paths.viewport
    mesh = tmp_path / "plane.stl"
    image = tmp_path / "scene.png"
    mesh.write_bytes(SAMPLE_SCENE.with_name("plane.stl").read_bytes())
    image.write_bytes(SAMPLE_SCENE.with_name("scene.png").read_bytes())
    try:
        controller.submit("import.workpiece", {"path": str(mesh)})
        _wait_for(app, lambda: (target := controller._projection_target()) is not None
                   and viewport.path_model_actor(target[0]) is not None)
        target = controller._projection_target()
        scene = json.loads(SAMPLE_SCENE.read_text(encoding="utf-8"))
        scene["mesh"].update(uri=mesh.as_posix(), mesh_revision=target[2])
        scene["image"]["uri"] = image.as_posix()
        scene["annotations"] = _annotations() if entry == "edited_vertex_table" else []
        manifest = tmp_path / f"{entry}.json"
        manifest.write_text(json.dumps(scene), encoding="utf-8")

        window._action_registry.actions[DEFECT_PROJECT_ACTION].trigger()
        dialog = controller._projection_dialog
        assert dialog.load_scene(manifest), dialog.status.text()
        if entry == "vertex_table":
            dialog._editing = True
            for _ in range(8):
                dialog._add_row("contour")
            for row, (u, v) in enumerate(_annotations()[0]["rings"][0]["pixels"] +
                                         _annotations()[0]["rings"][1]["pixels"]):
                for column, value in enumerate(("outline", "contour", "outer-1" if row < 4 else "inner-1",
                                                "outer" if row < 4 else "inner", "true")):
                    dialog.table.item(row, column).setText(value)
                dialog.table.item(row, 5).setText(f"{u:g}")
                dialog.table.item(row, 6).setText(f"{v:g}")
            dialog._editing = False
            dialog._changed()
            assert dialog._input_row_count() == 8
        else:
            dialog._editing = True
            dialog.table.item(0, 6).setText("216")
            dialog._editing = False
            dialog._changed()

        dialog.project.click()
        _wait_for(app, lambda: controller._projection_result is not None and dialog.project.isEnabled())
        projection = controller._projection_result
        assert projection.result["contours"][0]["status"] == "valid_closed"
        if entry == "edited_vertex_table":
            assert projection.result["contours"][0]["rings"][0]["points"][0]["pixel"] == [278.0, 216.0]

        dialog.hide()
        session = controller._surface_paths
        session.open()
        for key, value in {"row_mm": 10, "step_mm": 5, "margin_mm": 0, "angle_deg": 0}.items():
            session._fields[key].setValue(value)
        session._generate.click()
        _wait_for(app, lambda: session.run is None and session.presentation is None)
        assert session.panel.path is not None, session._message.text()
        path = session.panel.path.path
        assert path.rows == 4
        assert len(path.blocks) == 3
        assert path.point_count == 55
        assert path.length_mm == pytest.approx(250.0, abs=0.01)

        source = session.projection.planning_source()
        assert source is not None
        planned_scene = source[1]
        assert scene_signature(planned_scene) == source[3]
        if entry == "vertex_table":
            assert len(planned_scene["annotations"]) == 1
            assert len(planned_scene["annotations"][0]["rings"][0]["pixels"]) == 4
        else:
            pixels = planned_scene["annotations"][0]["rings"][0]["pixels"]
            assert pixels[0] == [278.0, 216.0]
            assert [278.0, 212.0] not in pixels

        # Mutating retained draft data without a matching result signature fails closed.
        draft = session.projection._current_state(target[3]).draft
        original_scene = deepcopy(draft.scene)
        draft.scene["annotations"].clear()
        assert session.projection.planning_source() is None
        draft.scene.update(original_scene)
        assert session.projection.planning_source() is not None

        # A result for another frame cannot supply this planning source.
        target = controller._projection_target()
        with monkeypatch.context() as patch:
            patch.setattr(session.projection, "target", lambda: (*target[:3], "wrong-frame", target[4]))
            assert session.projection.planning_source() is None

        # Empty annotations and mismatched contour IDs produce distinct diagnoses.
        scope, model, source = session._active()
        output = source[2]
        with monkeypatch.context() as patch:
            for annotations, expected in (
                ([], "当前场景没有可用标注"),
                ([{"id": "other", "kind": "contour"}], "所选轮廓与当前场景标注不一致"),
            ):
                invalid_scene = deepcopy(source[1])
                invalid_scene["annotations"] = annotations
                invalid_source = (source[0], invalid_scene, output, scene_signature(invalid_scene))
                patch.setattr(session, "_active", lambda invalid_source=invalid_source:
                              (scope, model, invalid_source))
                session.generate()
                assert expected in session._message.text()

        # A subsequent edit invalidates the accepted projection and cannot reuse it.
        dialog.show()
        dialog.table.item(0, 6).setText("217")
        _wait_for(app, lambda: session.projection.planning_source() is None)
    finally:
        window.close()
        app.processEvents()
        context.throttle.stop()
        context.svc.stop()
        context.log_svc.close()
