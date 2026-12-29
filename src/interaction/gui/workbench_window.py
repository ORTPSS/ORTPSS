"""Assemble a workbench window from its application context."""

from types import SimpleNamespace

from .main_window import MainWindow


def create_workbench_window(context: SimpleNamespace, *, mode: str) -> MainWindow:
    return MainWindow(
        log_service=context.log_svc, business=context.biz, input_interactor=context.interactor,
        output_interactor=context.output, display=context.display, mode=mode,
    )
