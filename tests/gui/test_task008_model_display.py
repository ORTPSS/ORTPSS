"""TASK-008 model display lifecycle regressions."""

from time import monotonic, sleep
from unittest.mock import Mock, call

import numpy as np
import pytest
import trimesh
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QMainWindow

from core.contracts.model_messages import MODEL_DISPLAY_CONTROL, MODEL_DISPLAY_PROTOCOL, ModelDisplayNotice
from core.contracts.ui_messages import CommandReply
from interaction.gui import main_window
from interaction.gui.workbench_window import create_workbench_window
from interaction.gui.workbench_model_display import WorkbenchModelDisplay
from interaction.gui.workbench_controller import WorkbenchController
from main import build_app_context
from service.execution.one_shot_compute.model_memory_budget import GIB, MemorySample


def _wait(app, predicate, timeout=20):
    end = monotonic() + timeout
    while monotonic() < end:
        app.processEvents()
        if predicate():
            return True
        sleep(.01)
    return False


def test_model_display_retries_failed_negotiation_and_starts_timer_on_confirmation():
    app = QApplication.instance() or QApplication([])
    window = QMainWindow()
    controller = Mock(_model_history_enabled=True)
    controller._undo_session._session = "display-session"

    attempts = iter(("not-sent", "negotiation-retry"))

    def send(_payload, *, on_request=None):
        if on_request is None:
            return True
        request_id = next(attempts)
        on_request(request_id)
        return request_id != "not-sent"

    controller.send_model_display.side_effect = send
    display = WorkbenchModelDisplay(window, controller, Mock())
    negotiate = call({"session": "display-session", "operation": "negotiate", "protocol": MODEL_DISPLAY_PROTOCOL},
                     on_request=display._remember_negotiation)
    try:
        display.start()
        assert not display._timer.isActive()
        display.start()
        display.start()
        assert controller.send_model_display.call_args_list == [negotiate, negotiate]
        assert not display._timer.isActive()
        assert display.handle_reply(CommandReply(
            "command_reply", "not-sent", MODEL_DISPLAY_CONTROL, None, 0, "succeeded", "live",
            payload={"operation": "negotiate", "protocol": MODEL_DISPLAY_PROTOCOL},
        ))
        assert not display._timer.isActive()
        assert display.handle_reply(CommandReply(
            "command_reply", "negotiation-retry", MODEL_DISPLAY_CONTROL, None, 0, "succeeded", "live",
            payload={"operation": "negotiate", "protocol": MODEL_DISPLAY_PROTOCOL},
        ))
        assert display._timer.isActive()
        assert display.handle_reply(CommandReply(
            "command_reply", "negotiation-retry", MODEL_DISPLAY_CONTROL, None, 0, "succeeded", "live",
            payload={"operation": "negotiate", "protocol": MODEL_DISPLAY_PROTOCOL},
        ))
        display.start()
        assert controller.send_model_display.call_args_list == [
            negotiate, negotiate, call({"session": "display-session", "operation": "query"}),
        ]
    finally:
        display.close()
        window.close()
        app.processEvents()



@pytest.mark.parametrize("payload", [
    {},
    {"operation": "query", "protocol": MODEL_DISPLAY_PROTOCOL, "notices": [{"invalid": True}]},
    {"operation": "negotiate", "protocol": MODEL_DISPLAY_PROTOCOL + 1},
    {"operation": "negotiate", "protocol": True},
])
def test_bad_display_negotiation_reports_and_disconnects_once(payload):
    app = QApplication.instance() or QApplication([])
    window = QMainWindow()
    window._log_service = Mock()
    controller = Mock(_model_history_enabled=True)
    controller._undo_session._session = "display-session"
    controller.has_pending_model_imports.return_value = False
    sent = []

    def send(data, *, on_request=None):
        sent.append(data["operation"])
        if on_request is not None:
            on_request("negotiation" if data["operation"] == "negotiate" else "disconnect")
        return True

    controller.send_model_display.side_effect = send
    display = WorkbenchModelDisplay(window, controller, Mock())
    reply = CommandReply("command_reply", "negotiation", MODEL_DISPLAY_CONTROL, None, 0, "succeeded", "live",
                         payload=payload)
    try:
        display.start()
        assert display.handle_reply(reply)
        assert not display._timer.isActive()
        assert sent == ["negotiate", "disconnect"]
        assert "协议不匹配" in window.statusBar().currentMessage()
        window._log_service.warning.assert_called_once()
        display.start()
        # Late success and duplicate bad replies cannot start polling or repeat the downgrade.
        assert display.handle_reply(CommandReply(
            "command_reply", "negotiation", MODEL_DISPLAY_CONTROL, None, 0, "succeeded", "live",
            payload={"operation": "negotiate", "protocol": MODEL_DISPLAY_PROTOCOL},
        ))
        assert display.handle_reply(reply)
        assert sent == ["negotiate", "disconnect"] and not display._timer.isActive()
        window._log_service.warning.assert_called_once()
    finally:
        display.close()
        window.close()
        app.processEvents()


def test_bad_display_negotiation_falls_back_to_legacy_stl_display(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    if app.platformName() == "offscreen":
        pytest.skip("The test verifies the native model display")
    monkeypatch.setattr(main_window, "QSettings", lambda *_: QSettings(
        str(tmp_path / "negotiation-settings.ini"), QSettings.Format.IniFormat,
    ))
    context = build_app_context(max_workers=2)
    operations = []
    content = context.svc._model_content
    original = content.display_control

    def corrupt_protocol(session, operation, **params):
        details, geometry = original(session, operation, **params)
        operations.append(operation)
        if operation == "negotiate":
            assert details["protocol"] == MODEL_DISPLAY_PROTOCOL
            details["protocol"] += 1
        return details, geometry

    monkeypatch.setattr(content, "display_control", corrupt_protocol)
    window = create_workbench_window(context, mode="normal")
    window.show()
    controller = window._controller
    display = window._model_display
    try:
        assert _wait(app, lambda: "disconnect" in operations, timeout=8)
        assert display._session not in content._display_sessions
        assert not display._timer.isActive()
        path = tmp_path / "legacy.stl"
        trimesh.creation.box().export(path)
        request = controller.submit("import.workpiece", {"path": str(path)})
        assert _wait(app, lambda: request in controller._live_tasks and
                     controller._live_tasks[request].status == "succeeded")
        block = controller._live_tasks[request].diagnostics["block"]
        assert _wait(app, lambda: window._viewport.has_model(block))
        actor = window._viewport._models[block]["actor"]
        assert actor.GetVisibility() and actor.GetMapper().GetInput().GetNumberOfCells() == 12
        assert block not in display._models and operations == ["negotiate", "disconnect"]
    finally:
        window.close()
        app.processEvents()
        context.throttle.stop()
        context.svc.stop()
        context.log_svc.close()


def test_overwrite_undo_paused_display_then_user_retry(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    if app.platformName() == "offscreen":
        pytest.skip("The test verifies real VTK frame completion")
    monkeypatch.setattr(main_window, "QSettings", lambda *_: QSettings(
        str(tmp_path / "task008-settings.ini"), QSettings.Format.IniFormat))
    context = build_app_context(max_workers=2)
    window = create_workbench_window(context, mode="normal")
    window.show()
    controller = window._controller
    path = tmp_path / "same.stl"

    def import_box(extents, *, wait_for_frame=True):
        trimesh.creation.box(extents=extents).export(path)
        request = controller.submit("import.workpiece", {"path": str(path)})
        assert _wait(app, lambda: request in controller._live_tasks and
                     controller._live_tasks[request].status in {"succeeded", "failed"})
        task = controller._live_tasks[request]
        assert task.status == "succeeded"
        block_id = task.diagnostics["block"]
        assert _wait(app, lambda: window._viewport.has_model(block_id))
        if wait_for_frame:
            assert _wait(app, lambda: window._model_display._models[block_id].notice.state == "displayed")
        return block_id

    try:
        viewport = window._viewport
        with monkeypatch.context() as delayed_frame:
            delayed_frame.setattr(viewport.plotter, "render", lambda: None)
            block_id = import_box((1, 2, 3), wait_for_frame=False)
            assert window._model_display._models[block_id].notice.state == "pending"
            assert context.svc._model_content.diagnostics()["pending_display_bytes"] > 0
        viewport.render()
        assert _wait(app, lambda: window._model_display._models[block_id].notice.state == "displayed")
        assert context.svc._model_content.diagnostics()["pending_display_bytes"] == 0
        block = context.mm.dynamic_memory.get_block(block_id)
        actor_a = window._viewport._models[block_id]["actor"]
        assert actor_a.GetVisibility()
        import_box((4, 5, 6))
        actor_b = window._viewport._models[block_id]["actor"]
        assert actor_b is not actor_a
        assert window._viewport.plotter.render_window is not None

        low = MemorySample(32 * GIB, 1 * GIB, 1 * GIB, 40 * GIB, "low",
                           valid_fields=("T", "A", "K"))
        high = MemorySample(32 * GIB, 24 * GIB, 30 * GIB, 40 * GIB, "high",
                            valid_fields=("T", "A", "K"))
        context.svc._model_content._memory_sampler = lambda: low
        conversions = []
        original_install = window._install_model_geometry

        def count_conversion(*args, **kwargs):
            conversions.append(1)
            return original_install(*args, **kwargs)

        monkeypatch.setattr(window, "_install_model_geometry", count_conversion)
        history = controller._undo_session.history
        with monkeypatch.context() as delayed_frame:
            delayed_frame.setattr(viewport.plotter, "render", lambda: None)
            controller._undo_session.move("undo")
            assert _wait(app, lambda: history._move is None and block.version >= 3)
            entity = controller.state.entities[f"live:{block_id}"]
            assert entity["visible"] and controller._tree._items[entity["entity_id"]]
            assert block.get("mesh").extents == pytest.approx((1, 2, 3))
            assert not actor_b.GetVisibility() and not actor_b.GetPickable()
            assert not viewport.has_model(block_id)
            assert viewport._pick_identity(actor_b) is None
            assert viewport._withdraw_cover is not None and viewport._withdraw_cover.isVisible()
            assert not conversions
            assert history.cursor == 1 and len(history.records) == 2
        viewport.render()
        assert _wait(app, lambda: viewport._withdraw_cover is None)
        assert not conversions

        context.svc._model_content._memory_sampler = lambda: high
        window._model_display.retry(block=block_id)
        assert _wait(app, lambda: window._model_display._models[block_id].notice.state == "displayed")
        current = window._viewport._models[block_id]["actor"]
        assert current.GetVisibility()
        assert np.subtract(current.GetBounds()[1::2], current.GetBounds()[::2]) == pytest.approx((1, 2, 3))
        assert history.cursor == 1 and len(history.records) == 2
        assert len(conversions) == 1
    finally:
        window.close()
        app.processEvents()
        context.throttle.stop()
        context.svc.stop()
        context.log_svc.close()



def test_failed_disconnect_recovers_in_same_native_window(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    if app.platformName() == "offscreen":
        pytest.skip("This test verifies the native model display")
    monkeypatch.setattr(main_window, "QSettings", lambda *_: QSettings(
        str(tmp_path / "disconnect.ini"), QSettings.Format.IniFormat,
    ))
    context = build_app_context(max_workers=2)
    content = context.svc._model_content
    display_control = content.display_control
    operations = []
    send_control = WorkbenchController.send_model_display
    refused = []

    def corrupt(session, operation, **params):
        details, geometry = display_control(session, operation, **params)
        operations.append(operation)
        if operation == "negotiate":
            details["protocol"] += 1
        return details, geometry

    def send(controller, payload, **callbacks):
        if payload["operation"] == "disconnect" and not refused:
            refused.append(payload["session"])
            return False
        return send_control(controller, payload, **callbacks)

    monkeypatch.setattr(content, "display_control", corrupt)
    monkeypatch.setattr(WorkbenchController, "send_model_display", send)
    window = create_workbench_window(context, mode="normal")
    window.show()
    display = window._model_display
    controller = window._controller
    try:
        assert _wait(app, lambda: bool(refused))
        assert display._session in content._display_sessions
        held = []
        context.display.set_sink(lambda result: held.append(result) if isinstance(result, ModelDisplayNotice)
                                 else window._forward_display(result))
        first_path = tmp_path / "pending.stl"
        trimesh.creation.box().export(first_path)
        request = controller.submit("import.workpiece", {"path": str(first_path)})
        assert _wait(app, lambda: request in controller._live_tasks and
                     controller._live_tasks[request].status == "succeeded" and bool(held))
        first_block = controller._live_tasks[request].diagnostics["block"]
        assert content.diagnostics()["pending_display_bytes"] > 0
        display._retry.click()
        assert _wait(app, lambda: display._legacy_only and display._session not in content._display_sessions,
                     timeout=5), operations
        assert _wait(app, lambda: content.diagnostics()["pending_display_bytes"] == 0 and
                     window._viewport.has_model(first_block))
        actor = window._viewport._models[first_block]["actor"]
        for notice in held:
            window._forward_display(notice)
        app.processEvents()
        assert window._viewport._models[first_block]["actor"] is actor and actor.GetVisibility()
        assert not display._timer.isActive()
        second_path = tmp_path / "ordinary.stl"
        trimesh.creation.box(extents=(3, 1, 1)).export(second_path)
        viewport = window._viewport
        render_window = viewport.plotter.render_window
        frames = []
        observer = render_window.AddObserver("EndEvent", lambda *_: frames.append(tuple(viewport._models)))
        try:
            request = controller.submit("import.workpiece", {"path": str(second_path)})
            assert _wait(app, lambda: request in controller._live_tasks and
                         controller._live_tasks[request].status == "succeeded")
            block = controller._live_tasks[request].diagnostics["block"]
            assert _wait(app, lambda: any(block in frame for frame in frames))
        finally:
            render_window.RemoveObserver(observer)
        assert window._viewport._models[block]["actor"].GetMapper().GetInput().GetNumberOfCells() == 12
        assert operations.count("negotiate") == operations.count("disconnect") == 1
        assert content.diagnostics()["pending_display_bytes"] == 0
    finally:
        window.close()
        app.processEvents()
        context.throttle.stop()
        context.svc.stop()
        context.log_svc.close()
