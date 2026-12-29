from threading import Event
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QObject, QSettings, Signal, Qt
from PySide6.QtGui import QAction
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget

from core.contracts.surface_path import PathBlock, PathSegment, SurfacePath
from interaction.gui.path_csv_export import EXPORT, DIRECTORY, PathCsvExport
from interaction.gui.path_csv_preferences import KEY


class Session(QObject):
    export_changed = Signal()
    revision = 0

    def export_source(self):
        return self.revision, "projection", self.result

    def export_reason(self):
        return "尚无轨迹"


class Result(SimpleNamespace):
    pass


def wait(condition):
    for _ in range(500):
        QApplication.processEvents()
        if condition():
            return
        QTest.qWait(10)
    assert condition()


@pytest.fixture
def gui(tmp_path):
    app = QApplication.instance() or QApplication([])
    window = QWidget()
    window.show()
    session = Session()
    weights = (1., 0., 0.)
    edge = PathSegment((1., 0., 0.), 0, weights, weights, "scan")
    path = SurfacePath((PathBlock((0., 0., 0.), (edge,)),), 1, 2, 1., 1., 0.)
    session.result = Result(block="part", mesh_revision=1, workpiece_frame_id="f",
                            annotation_id="A", path=path, scale_mm=None)
    session.mesh = SimpleNamespace(metadata={"source_sha256": "a" * 64})
    session.result.mesh_instance = id(session.mesh)
    session.geometry = {"part": (1, "f", lambda: session.mesh)}
    state = SimpleNamespace(entities={"live:part": {"projection_target": ("part", 0, 1, "f", "中文.stl")}})
    actions = {key: QAction(key, window) for key in (EXPORT, DIRECTORY)}

    def settings():
        return QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)

    flow = PathCsvExport(window, session, state, actions, settings_factory=settings)
    try:
        yield flow
    finally:
        if flow.job:
            flow._cancel()
            wait(lambda: flow.job is None)
        flow.shutdown()
        window.close()
        window.deleteLater()
        app.processEvents()


def choose(gui, directory):
    picker = gui.child
    picker.directory.setText(str(directory))
    wait(picker.choose.isEnabled)
    picker.choose.click()
    wait(lambda: gui.dialog.save.isEnabled() or gui.checked is not None)


def test_export_consent(gui, tmp_path):
    gui.open(EXPORT)
    view = gui.dialog
    gui.open(EXPORT)
    assert gui.dialog is view and not view.remember.isChecked()
    view.choose.click()
    choose(gui, tmp_path)
    gui._save()
    assert not gui.job
    view.agree.click()
    for widget in (view.target, view.agree, view.save):
        QTest.keyClick(widget, Qt.Key.Key_Return)
        QTest.keyClick(widget, Qt.Key.Key_Enter)
    assert not gui.job and not list(tmp_path.glob("*.csv"))
    view.remember.click()
    expected = gui.checked.target
    view.save.click()
    wait(lambda: not gui.job)
    assert expected.exists()
    assert gui.preferences.read().value == str(tmp_path)
    gui.open(EXPORT)
    wait(lambda: gui.checked)
    assert not gui.dialog.agree.isChecked()
    gui.dialog.once.click()
    gui.dialog.choose.click()
    choose(gui, tmp_path)
    gui.dialog.agree.click()
    gui.dialog.prefix.setText("零件.csv")
    wait(lambda: gui.checked)
    assert not gui.dialog.save.isEnabled()
    assert gui.checked.target.name.startswith("零件_W")
    gui.dialog.reject()
    assert list(tmp_path.glob("*.csv")) == [expected]


def test_settings_and_stale_dialog(gui, tmp_path):
    gui.open(DIRECTORY)
    gui.dialog.browse.click()
    choose(gui, tmp_path)
    gui.dialog.save.click()
    wait(lambda: gui.dialog is None)
    assert gui.preferences.read().value == str(tmp_path)
    gui.open(EXPORT)
    wait(lambda: gui.checked)
    gui.dialog.once.click()
    gui.dialog.choose.click()
    gui.session.revision += 1
    gui.session.export_changed.emit()
    assert not gui.dialog and not gui.child
    gui.open(DIRECTORY)
    gui.dialog.clear.click()
    gui.dialog.accept()
    assert gui.preferences.read().value is None


@pytest.mark.parametrize("stop", ["stale", "cancel", "close", "change", "ok"])
def test_last_authorization(gui, tmp_path, stop):
    entered, release, published = Event(), Event(), Event()

    def writer(path, wid, eid, checked, cancelled, progress, authorize):
        entered.set()
        release.wait(3)
        if authorize():
            published.set()
        return path.point_count

    gui.writer = writer
    gui.session.result.scale_mm = 1.
    gui.preferences.factory().setValue(KEY, str(tmp_path))
    gui.open(EXPORT)
    wait(lambda: gui.checked)
    gui.dialog.save.click()
    try:
        wait(entered.is_set)
        if stop == "stale":
            gui.session.revision += 1
        elif stop == "cancel":
            gui.dialog.reject()
        elif stop == "close":
            assert gui.defer_close()
            gui.exit_question.accept()
        elif stop == "change":
            gui.preferences.factory().setValue(KEY, str(tmp_path.parent))
    finally:
        release.set()
    wait(lambda: gui.job is None)
    assert published.is_set() == (stop == "ok")
    assert gui.owner is None
    assert gui.closing == (stop == "close")
