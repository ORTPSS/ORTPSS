"""Verify the capability boundary using the same assembly as the application."""

from unittest.mock import Mock

from business.modules.ui_operations import surface_path_dependency_ready
from core.contracts.ui_messages import CAPABILITIES_ACTION, CommandReply, POSE_WORKBENCH_ACTIONS
from core.contracts.model_messages import MODEL_DISPLAY_CONTROL
from interaction.gui.actions import ACTION_SPECS
from interaction.gui.command_gateway import CommandGateway
from main import build_app_context


TRAJECTORY_ACTIONS = (
    "path.point.insert", "path.point.update", "path.point.delete",
    "path.event.insert", "path.event.update", "path.event.delete",
    "path.offset", "path.extend", "path.block.delete",
)
CONNECTED_ACTIONS = {
    "import.workpiece", "model.transform", "model.pose.undo", "model.pose.redo",
    "resource.release", "task.cancel", "import.defects", "defect.project",
    "import.thickness", "thickness.generate",
}
UNAVAILABLE_ACTIONS = (
    "project.new", "project.open", "project.save", "project.save_as",
    "import.respray_image",
    "region.evaluate_micropore", "region.evaluate_thickness", "region.evaluate_defect",
    "region.evaluate_respray", "region.accept", "region.ignore", "region.partition",
    "plan.micropore", "plan.over_thickness", "plan.surface_defect", "plan.respray",
    *TRAJECTORY_ACTIONS,
    "library.quality", "library.process", "export.settings", "export.preview",
    "export.execute", "account.login", "account.session",
)


def test_workbench_capability_inventory_and_unavailable_commands(monkeypatch):
    context = build_app_context(max_workers=2)
    replies = []
    context.display.set_sink(replies.append)
    gateway = CommandGateway(context.interactor)
    send_to_service = Mock()
    monkeypatch.setattr(context.svc, "receive_signal", send_to_service)
    try:
        registered = {spec.action_id for spec in ACTION_SPECS if spec.route == "business"}
        assert registered | {"model.transform"} == CONNECTED_ACTIONS | set(UNAVAILABLE_ACTIONS)
        query = gateway.create(CAPABILITIES_ACTION)
        assert gateway.send(query)
        assert len(replies) == 1
        inventory = replies.pop()
        assert inventory.request_id == query.request_id
        assert inventory.status == "succeeded"
        rows = inventory.payload["capabilities"]
        capabilities = {row["action_id"]: row["available"] for row in rows}
        controls = {MODEL_DISPLAY_CONTROL, *POSE_WORKBENCH_ACTIONS}
        surface_planning = {"plan.surface_defect"} if surface_path_dependency_ready() else set()
        expected_connected = CONNECTED_ACTIONS | controls | surface_planning
        expected_inventory = registered | {"model.transform"} | controls
        assert len(rows) == len(capabilities)
        assert capabilities == {
            action_id: action_id in expected_connected for action_id in expected_inventory
        }

        for action_id in sorted(set(capabilities) - expected_connected):
            command = gateway.create(
                action_id, project_id="project", entity_ids=("block.1",),
                ui_generation=4, input_version=1, payload={"point_id": "p.001"},
            )
            assert not gateway.send(command), action_id
            assert len(replies) == 1, action_id
            reply = replies.pop()
            assert isinstance(reply, CommandReply)
            assert (reply.request_id, reply.action_id, reply.project_id, reply.ui_generation) == (
                command.request_id, action_id, "project", 4,
            )
            reason = "dependency_unavailable" if action_id == "plan.surface_defect" else "not_connected"
            assert (reply.status, reply.reason_code, reply.source) == ("not_connected", reason, "live"), action_id
            assert reply.payload == {}

        send_to_service.assert_not_called()
        assert context.file_writer.write_count == 0
    finally:
        context.display.set_sink(None)
        context.throttle.stop()
        context.svc.stop()
        context.log_svc.close()
