"""First-batch action, command, and scene-isolation checks."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from business.business_scheduler import BusinessScheduler
from business.modules.ui_shell import register_ui_handlers
from core.contracts.ui_messages import CAPABILITIES_ACTION, CommandReply
from interaction.gui.actions import ACTION_SPECS, MENU_OBJECT_NAMES, OLD_NAMES, build_action_registry
from interaction.gui.command_gateway import CommandGateway
from interaction.input.input_interactor import InputInteractor
from interaction.output.display import Display
from interaction.output.output_interactor import OutputInteractor


@pytest.mark.parametrize("action_id", ["project.save", "plan.surface_defect", "export.execute"])
def test_unavailable_command_replies_once_without_forwarding(action_id):
    service = Mock()
    writer = Mock()
    replies = []
    biz = BusinessScheduler(service_manager=service)
    biz.set_output_interactor(OutputInteractor(Display(replies.append), writer))
    register_ui_handlers(biz, [action_id], [])
    gateway = CommandGateway(InputInteractor(sink=biz.receive_input))

    first = gateway.create(action_id, project_id="project", ui_generation=7)
    second = gateway.create(action_id, project_id="project", ui_generation=7)
    assert first.request_id != second.request_id
    assert gateway.send(first) is False
    assert gateway.send(second) is False
    assert all(isinstance(reply, CommandReply) for reply in replies)
    assert [reply.request_id for reply in replies] == [first.request_id, second.request_id]
    assert {(reply.status, reply.source, reply.project_id, reply.ui_generation) for reply in replies} == {
        ("not_connected", "live", "project", 7),
    }
    service.send_signal.assert_not_called()
    writer.write.assert_not_called()


def test_capability_snapshot_reflects_assembly_mode():
    replies = []
    biz = BusinessScheduler()
    biz.set_output_interactor(OutputInteractor(Display(replies.append)))
    register_ui_handlers(biz, ["export.execute"], ["import.workpiece"])
    gateway = CommandGateway(InputInteractor(sink=biz.receive_input))
    assert gateway.send(gateway.create(CAPABILITIES_ACTION))
    rows = {row["action_id"]: row for row in replies[0].payload["capabilities"]}
    assert rows["export.execute"]["available"] is False
    assert rows["import.workpiece"]["available"] is False
    assert rows["import.workpiece"]["reason_code"] == "local_only"


@pytest.mark.parametrize("payload", [{"invalid": float("nan")}, {"invalid": object()}])
def test_command_rejects_non_plain_payload(payload):
    gateway = CommandGateway(InputInteractor())
    with pytest.raises(ValueError):
        gateway.create("project.save", payload=payload)


def test_action_catalog_registers_each_id_once_and_reuses_legacy_objects(monkeypatch):
    from PySide6.QtGui import QAction
    from PySide6.QtUiTools import QUiLoader
    from PySide6.QtWidgets import QApplication, QMenu, QToolBar

    app = QApplication.instance() or QApplication([])
    ui_path = Path(__file__).resolve().parents[2] / "src/interaction/gui/main_window.ui"
    window = QUiLoader().load(str(ui_path))
    registry = build_action_registry(window)
    menus = {key: window.findChild(QMenu, value) for key, value in MENU_OBJECT_NAMES.items()}
    registry.add_to_menus(menus)
    toolbar = window.findChild(QToolBar, "workbenchToolBar")
    registry.add_to_toolbar(toolbar)
    assert len({spec.action_id for spec in ACTION_SPECS}) == len(ACTION_SPECS)
    assert registry.actions.keys() == {spec.action_id for spec in ACTION_SPECS if spec.menu is not None}
    for spec in ACTION_SPECS:
        if spec.menu is not None:
            assert menus[spec.menu].actions().count(registry.actions[spec.action_id]) == 1
    for action_id, object_name in OLD_NAMES.items():
        assert registry.actions[action_id] is window.findChild(QAction, object_name)
    assert registry.actions["import.workpiece"] in toolbar.actions()
    assert window.findChild(QMenu, "menuPreview") is None
    assert not any(action_id.startswith("preview.") for action_id in registry.actions)
    window.close()
    app.processEvents()


def test_renderer_is_logged_once_after_the_first_visible_frame(monkeypatch):
    from PySide6.QtWidgets import QApplication, QWidget

    from interaction.gui.viewport_widget import ViewportWidget

    class Interactor(QWidget):
        def __init__(self, parent, *, auto_update):
            super().__init__(parent)
            self.render_window = Mock()
            self.render = Mock()

    monkeypatch.setitem(sys.modules, "pyvistaqt", SimpleNamespace(QtInteractor=Interactor))

    def ensure_origin_marker_stub(self):
        # A regular function preserves descriptor binding on Qt 6.11 QWidget
        # subclasses; storing Mock in the class dictionary can crash Qt type setup.
        return None

    monkeypatch.setattr(ViewportWidget, "_ensure_origin_marker", ensure_origin_marker_stub)
    app = QApplication.instance() or QApplication([])
    logger = Mock()
    view = ViewportWidget(log_service=logger)
    try:
        render_window = view.plotter.render_window
        render_window.AddObserver.return_value = 42
        render_window.GetClassName.return_value = "vtkOpenGLRenderWindow"
        render_window.ReportCapabilities.return_value = "OpenGL renderer string: Test GPU"
        app.processEvents()
        render_window.AddObserver.assert_not_called()
        view.show()
        app.processEvents()
        view.plotter.render.assert_called_once()
        logger.info.assert_not_called()
        event, callback = render_window.AddObserver.call_args.args
        assert event == "EndEvent"
        callback(render_window, "EndEvent")
        render_window.RemoveObserver.assert_called_once_with(42)
        logger.info.assert_called_once_with(
            "render_backend", window="vtkOpenGLRenderWindow", renderer="Test GPU",
        )
        view.render()
        app.processEvents()
        render_window.AddObserver.assert_called_once()
        logger.info.assert_called_once()
    finally:
        view.close()
        app.processEvents()
