"""Capability discovery and explicit replies for disconnected actions."""

from collections.abc import Callable, Iterable
from dataclasses import asdict
from typing import Any

from core.contracts.ui_messages import (
    CAPABILITIES_ACTION,
    Capability,
    CommandReply,
)

NOT_CONNECTED = "该功能尚未接入。"


def reply_to(signal: dict, *, status: str, source: str, **details: Any) -> CommandReply:
    request = signal.get("request", {})
    if not isinstance(request, dict):
        raise ValueError("request must be a mapping")
    return CommandReply(
        message_type="command_reply",
        request_id=signal.get("task_id"),
        action_id=signal.get("kind"),
        project_id=request.get("project_id"),
        ui_generation=request.get("ui_generation", 0),
        status=status,
        source=source,
        **details,
    )


class UnavailableFeatureHandler:
    def __init__(
        self,
        reply_sink: Callable[[CommandReply], None],
        *,
        source: str = "live",
        message: str = NOT_CONNECTED,
        reason_code: str = "not_connected",
        status: str = "not_connected",
    ) -> None:
        self._reply_sink = reply_sink
        self._source = source
        self._message = message
        self._reason_code = reason_code
        self._status = status

    def __call__(self, signal: dict) -> bool:
        try:
            reply = reply_to(
                signal, status=self._status, source=self._source,
                reason_code=self._reason_code, message=self._message,
            )
        except (TypeError, ValueError):
            return False
        self._reply_sink(reply)
        return False


def register_ui_handlers(
    biz: Any,
    unsupported_action_ids: Iterable[str],
    legacy_action_ids: Iterable[str],
    *,
    connected_handlers: dict | None = None,
    unavailable_reasons: dict | None = None,
) -> None:
    unavailable = UnavailableFeatureHandler(biz.on_result)
    capabilities = []
    for action_id in unsupported_action_ids:
        handler = (connected_handlers or {}).get(action_id)
        if handler:
            biz.register_handler(action_id, handler)
            capabilities.append(Capability(action_id, True))
        else:
            reason, message = (unavailable_reasons or {}).get(action_id, ("not_connected", NOT_CONNECTED))
            fallback = unavailable if reason == "not_connected" else UnavailableFeatureHandler(
                biz.on_result, reason_code=reason, message=message,
            )
            biz.register_handler(action_id, fallback)
            capabilities.append(Capability(action_id, False, reason, message))
    for action_id in legacy_action_ids:
        # Legacy GUI actions remain local, but direct gateway submission is
        # explicitly rejected here rather than leaking into the service layer.
        local_only = UnavailableFeatureHandler(
            biz.on_result, status="rejected", reason_code="local_only",
            message="该入口由本地界面处理，不能通过命令网关执行。",
        )
        biz.register_handler(action_id, local_only)
        capabilities.append(Capability(
            action_id, False, "local_only", "该入口由本地界面处理，不能通过命令网关执行。",
        ))

    def query_capabilities(signal: dict) -> bool:
        try:
            reply = reply_to(
                signal, status="succeeded", source="live",
                payload={"capabilities": [asdict(capability) for capability in capabilities]},
            )
        except (TypeError, ValueError):
            return False
        biz.on_result(reply)
        return True

    biz.register_handler(CAPABILITIES_ACTION, query_capabilities)
