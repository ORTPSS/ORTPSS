"""Background checks and the one-shot publication handshake."""

from threading import Event
from time import monotonic

from PySide6.QtCore import QObject, QRunnable, Signal


class Events(QObject):
    finished = Signal(object)
    ready = Signal(object)
    progress = Signal(object, int)


class Operation(QRunnable):
    def __init__(self, function):
        super().__init__()
        self.events = Events()
        self.function = function
        self.value = None
        self.error = ""

    def run(self):
        try:
            self.value = self.function()
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
        finally:
            self.function = None
            self.events.finished.emit(self)


class Write(Operation):
    def __init__(self, writer, path, workpiece_id, export_id, checked):
        super().__init__(lambda: writer(
            path, workpiece_id, export_id, checked, self.cancelled.is_set,
            self._progress, self._authorize,
        ))
        self.cancelled = Event()
        self.decision = Event()
        self.committing = False
        self.last_update = 0.
        self.target = checked.target
        self.total = path.point_count

    def _progress(self, count):
        now = monotonic()
        if now - self.last_update >= .1:
            self.last_update = now
            self.events.progress.emit(self, count)

    def _authorize(self):
        if self.decision.is_set():
            return False
        self.events.ready.emit(self)
        self.decision.wait()
        return self.committing

    def decide(self, publish):
        """Called only on the GUI thread, including cancellation during a write."""
        if not self.decision.is_set():
            self.committing = publish
            if not publish:
                self.cancelled.set()
            self.decision.set()
