"""Window-local trajectory CSV workflow, including final publication consent."""

from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from weakref import ref

from PySide6.QtCore import QObject, QThreadPool, QTimer, Qt, Slot
from PySide6.QtWidgets import QMessageBox

from ..output import path_csv
from . import path_csv_dialogs as dialogs
from .path_csv_preferences import DirectoryPreferences
from .path_csv_worker import Operation, Write


EXPORT = "export.path_csv"
DIRECTORY = "export.path_csv_directory"
STALE = "轨迹已变化，请确认当前预览后重新导出。"
CHANGED = "默认目录已更改，请核对后重新确认。"


@dataclass(frozen=True)
class Source:
    revision: int
    projection: str
    result: ref
    workpiece: str
    name: str


class PathCsvExport(QObject):
    def __init__(self, window, session, state, actions, *, settings_factory,
                 views=dialogs, writer=path_csv.write_csv):
        super().__init__(window)
        self.window, self.session, self.state = window, session, state
        self.actions, self.views, self.writer = actions, views, writer
        self.preferences = DirectoryPreferences(settings_factory)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.closed = False
        self.closing = False
        self.source = self.owner = self.job = None
        self.dialog = self.child = self.exit_question = None
        self.check = self.checked = None
        self.serial = 0
        self.selection = 0
        self.session.export_changed.connect(self.sync)
        self.sync()

    def _source(self):
        accepted = self.session.export_source()
        if not accepted:
            return None
        revision, projection, result = accepted
        target = self.state.entities.get(f"live:{result.block}", {}).get("projection_target")
        if not target or (target[0], target[2], target[3]) != (
            result.block, result.mesh_revision, result.workpiece_frame_id,
        ):
            return None
        version, frame, get_mesh = self.session.geometry[result.block]
        mesh = get_mesh()
        if mesh is None or (version, frame, id(mesh)) != (
            result.mesh_revision, result.workpiece_frame_id, result.mesh_instance,
        ):
            return None
        wid = path_csv.workpiece_id(mesh.metadata.get("source_sha256"))
        return Source(revision, projection, ref(result), wid, PureWindowsPath(target[4] or "").name)

    def _valid(self):
        if self.closed:
            return False
        if self.source is None:
            return True
        try:
            now = self._source()
        except (ValueError, TypeError, KeyError, AttributeError):
            return False
        return (now is not None and self.source.result() is now.result()
                and now.revision == self.source.revision and now.projection == self.source.projection
                and now.workpiece == self.source.workpiece and now.name == self.source.name)

    def sync(self):
        reason = ""
        if self.closed:
            return
        if self.dialog:
            reason = "正在处理轨迹 CSV，请先完成当前操作。"
            if self.source and not self._valid():
                if self.job:
                    self._cancel(STALE)
                else:
                    self._finish(STALE)
                    return
        else:
            try:
                if not self._source():
                    reason = self.session.export_reason()
            except (ValueError, TypeError, KeyError, AttributeError):
                reason = "无法确认当前 STL 来源，请核对工件并重新导入、生成轨迹。"
        action = self.actions[EXPORT]
        action.setEnabled(not reason)
        action.setStatusTip(reason or action.text())
        action.setToolTip(reason or action.text())
        self.actions[DIRECTORY].setEnabled(self.dialog is None)

    def open(self, action):
        if self.closed:
            return
        if self.dialog:
            (self.exit_question or self.child or self.dialog).activateWindow()
            return
        self.serial += 1
        if action == DIRECTORY:
            self._settings()
        elif action == EXPORT:
            self.sync()
            if not self.actions[EXPORT].isEnabled():
                self._message(self.actions[EXPORT].statusTip())
                return
            self.source = self._source()
            self.export_id = path_csv.new_export_id()
            self._prompt()
        self.sync()

    def _show(self, dialog, done, *, child=False):
        attr = "child" if child else "dialog"
        serial, sequence = self.serial, self.selection
        setattr(self, attr, dialog)

        def finished(code):
            if (self.closed or self.serial != serial or getattr(self, attr) is not dialog
                    or child and self.selection != sequence):
                return
            setattr(self, attr, None)
            dialog.deleteLater()
            if not self._valid():
                self._finish(STALE)
            else:
                done(code)

        dialog.finished.connect(finished)
        dialog.open()

    def _discard(self):
        self.serial += 1
        self._invalidate()
        for dialog in (self.child, self.dialog):
            if dialog:
                dialog.hide()
                dialog.deleteLater()
        self.child = self.dialog = None

    def _finish(self, message=""):
        self._discard()
        self.source = self.owner = None
        self.sync()
        if message:
            self._message(message)

    def _message(self, message, callback=None):
        box = self.views.Dialog(self.window, "轨迹点 CSV")
        box.label(message)
        box.button("确定", box.accept, True)
        if callback:
            self._show(box, lambda _code: callback())
        else:
            box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            box.open()

    def _invalidate(self):
        self.selection += 1
        self.checked = self.check = self.checked_text = self.on_checked = None
        self.pool.clear()

    def _check(self, operation, callback):
        task = self.check = Operation(operation)
        self.on_checked = callback
        task.events.finished.connect(self._checked, Qt.ConnectionType.QueuedConnection)
        try:
            self.pool.start(task)
        except Exception as exc:
            self.check = None
            callback(None, f"无法启动检查，请重新选择。{exc}")

    @Slot(object)
    def _checked(self, task):
        if self.closed or self.check is not task:
            return
        self.check = None
        if not self._valid():
            self._finish(STALE)
            return
        callback, self.on_checked = self.on_checked, None
        callback(task.value, task.error)

    def _pick(self, start, selected):
        if self.child or self.job:
            return
        self._invalidate()
        picker = self.views.DirectoryPicker(self.dialog, start)

        def validate():
            if self.child is not picker:
                return
            self.check = None
            self.pool.clear()
            picker.choose.setEnabled(False)
            raw = picker.directory.text()
            if not raw or not Path(raw).is_absolute():
                picker.status.setText("请选择现有本地绝对目录。")
                return
            picker.status.setText("正在检查目录…")

            def ready(_, error):
                picker.status.setText(error)
                picker.choose.setEnabled(not error)

            self._check(lambda: path_csv.check_directory(Path(raw)), ready)

        def returned(code):
            selected(picker.directory.text() if code == 1 and picker.choose.isEnabled() else None)

        picker.directory.textChanged.connect(validate)
        if hasattr(self.dialog, "agree"):
            self.dialog.agree.setChecked(False)
            self.dialog.save.setEnabled(False)
        self._show(picker, returned, child=True)
        validate()

    def _settings(self):
        self._invalidate()
        baseline = self.preferences.read()
        view = self.views.DirectorySettings(self.window, baseline)
        chosen = None

        def select(directory):
            nonlocal chosen
            if directory:
                chosen = directory
                view.target.setText("新默认目录  " + chosen)
            view.save.setEnabled(False)
            if chosen:
                view.status.setText("正在检查目录…")

                def ready(_, error):
                    view.status.setText(error or baseline.error)
                    view.save.setEnabled(baseline.readable and not error)

                self._check(lambda: path_csv.check_directory(Path(chosen)), ready)

        def save(directory):
            error = self.preferences.save(baseline, directory)
            self._return_to_prompt(error or "默认目录已更新，后续取消导出仍保留此设置。")

        def done(code):
            if code == 1 and chosen and view.save.isEnabled():
                self._show_settings_check(chosen, save)
            elif code == 2 and view.clear.isEnabled():
                ask = self.views.Dialog(self.window, "清除默认目录")
                ask.label("是否清除默认目录设置？已保存的文件将保留。")
                ask.button("清除默认目录", ask.accept)
                ask.button("取消", ask.reject, True)
                self._show(ask, lambda answer: save(None) if answer else self._settings())
            else:
                self._return_to_prompt()

        view.browse.clicked.connect(lambda: self._pick(chosen, select))
        self._show(view, done)

    def _show_settings_check(self, directory, save):
        view = self.views.Dialog(self.window, "轨迹 CSV 默认目录")
        view.label("正在检查目录…")
        view.button("取消", view.reject)
        self._show(view, lambda _: self._return_to_prompt())

        def ready(_, error):
            if error:
                self._return_to_prompt(error)
            else:
                save(directory)

        self._check(lambda: path_csv.check_directory(Path(directory)), ready)

    def _return_to_prompt(self, message=""):
        self._discard()
        if self.source:
            self._prompt(message)
        else:
            self._finish(message)

    def _prompt(self, message="", mode="default", start=None):
        self._invalidate()
        if not self._valid():
            self._finish(STALE)
            return
        self.baseline = self.preferences.read()
        directory = None
        if mode == "default" and self.baseline.value is None and not self.baseline.error:
            mode = "first"
        if mode == "default" and not self.baseline.error:
            directory = self.baseline.value
        view = self.views.ExportPrompt(
            self.window, self.source.result(), self.source.name, self.source.workpiece,
            self.export_id, path_csv.default_prefix(self.source.name), mode,
        )
        self.directory = directory
        self.remember = self.using_default = False
        self.notice = message
        if mode == "first":
            view.question.setText("尚未设置默认目录。请选择本次保存位置。")
            view.remember.setEnabled(False)
        view.modify.setEnabled(self.baseline.readable)
        view.once.clicked.connect(lambda: self._switch("once", self.directory if self.checked else None))
        view.modify.clicked.connect(lambda: self._switch("settings"))
        view.choose.clicked.connect(lambda: self._pick(self.directory or start, self._selected))
        view.prefix.textChanged.connect(self._preview)
        view.agree.toggled.connect(self._enable)
        view.save.clicked.connect(self._save)
        self._show(view, lambda code: self._return_to_prompt() if code == 2 else self._finish())
        self._preview()

    def _switch(self, mode, start=None):
        if self.child or self.job or not self.source:
            return
        if not self._valid():
            self._finish(STALE)
            return
        self._discard()
        if mode == "settings":
            self._settings()
        else:
            self._prompt(mode=mode, start=start)

    def _selected(self, directory):
        if directory:
            self.directory = directory
        self.dialog.remember.setChecked(False)
        self._preview()
        if self.dialog.unknown:
            self.dialog.cancel.setFocus()

    def _preview(self):
        view = self.dialog
        if not isinstance(view, self.views.ExportPrompt) or self.child:
            return
        self._invalidate()
        view.agree.setChecked(False)
        view.save.setEnabled(False)
        view.remember.setEnabled(bool(self.directory) and self.baseline.readable)
        view.target.clear()
        view.status.setText(self.notice)
        if view.mode == "default":
            total = self.source.result().path.point_count
            view.question.setText(f"是否将全部 {total} 个轨迹点保存到默认目录？")
        try:
            name = path_csv.filename(view.prefix.text(), self.source.workpiece, self.export_id)
        except ValueError as exc:
            view.status.setText(str(exc))
            return
        if not self.directory or not Path(self.directory).is_absolute():
            view.target.setText(f"建议文件名  {name}")
            if view.mode == "default":
                self._unavailable(self.baseline.error or "设置路径不是绝对目录。")
            return
        target = Path(self.directory) / name
        view.target.setText(str(target))
        view.status.setText(self.notice + "\n正在检查目标…")

        def ready(checked, error):
            if error and view.mode == "default":
                self._unavailable(error)
                return
            view.status.setText(self.notice + ("\n" + error if error else ""))
            self.checked = checked
            self.checked_text = view.prefix.text()
            self._enable()
            if view.mode == "default" and not view.unknown and checked:
                view.save.setDefault(True)
                view.save.setFocus()

        self._check(lambda: path_csv.check_target(target), ready)

    def _unavailable(self, error):
        self.dialog.question.setText("默认目录不可用，请另选位置或修改默认目录。")
        self.dialog.status.setText(f"{self.notice}\n原设置  {self.baseline.value}\n{error}")

    def _ready(self):
        view = self.dialog
        return (self.checked is not None and self.child is None and not self.job
                and view.prefix.text() == self.checked_text
                and view.target.text() == str(self.checked.target)
                and (not view.unknown or view.agree.isChecked()))

    def _enable(self):
        if self.dialog and not self.job:
            self.dialog.save.setEnabled(self._ready())

    def _save(self):
        if not self._ready() or not self.dialog.save.isEnabled():
            return
        if not self._valid():
            self._finish(STALE)
            return
        self.using_default = self.dialog.mode == "default"
        self.remember = self.dialog.mode == "first" and self.dialog.remember.isChecked()
        if self.using_default and self.preferences.read() != self.baseline:
            self._return_to_prompt(CHANGED)
            return
        self.owner = self.source.result()
        target = self.checked
        self._discard()
        self.failure = ""
        view = self.views.Progress(self.window, self.owner.path.point_count)
        view.cancel.clicked.connect(self._cancel)
        self.dialog = view
        view.open()
        try:
            job = self.job = Write(self.writer, self.owner.path, self.source.workpiece,
                                   self.export_id, target)
            queued = Qt.ConnectionType.QueuedConnection
            job.events.progress.connect(self._progress, queued)
            job.events.ready.connect(self._authorize, queued)
            job.events.finished.connect(self._complete, queued)
            if not self._valid():
                self.job = None
                self._finish(STALE)
                return
            self.pool.start(job)
        except Exception as exc:
            self.job = None
            self._finish(f"无法启动导出，请重试。\n{target.target}\n{exc}")

    @Slot(object, int)
    def _progress(self, job, count):
        if self.job is job and not job.decision.is_set():
            self.dialog.status.setText(f"正在导出 {count} / {job.total}")

    def _cancel(self, reason=""):
        job = self.job
        if not job or job.decision.is_set():
            return
        self.failure = reason or "已取消导出。"
        job.decide(False)
        self.dialog.cancel.setEnabled(False)
        self.dialog.status.setText("正在取消…")

    @Slot(object)
    def _authorize(self, job):
        if self.job is not job or job.decision.is_set():
            return
        if self.using_default and self.preferences.read() != self.baseline:
            self._cancel(CHANGED)
            return
        if not self._valid():
            self._cancel(STALE)
            return
        job.decide(True)
        self.dialog.status.setText("正在提交…")
        self.dialog.cancel.setEnabled(False)
        if self.exit_question:
            self.exit_question.label_text.setText("正在提交，请等待导出结束。")
            self.exit_question.proceed.setText("等待结束并继续关闭")

    @Slot(object)
    def _complete(self, job):
        if self.job is not job:
            return
        self.job = None
        if self.exit_question:
            self.exit_question.reject()
        if job.error or not job.committing:
            message = f"{self.failure}\n{job.error or '导出未完成。'}\n{job.target}\n请核对后重新导出。"
        else:
            message = f"CSV 已保存，共 {job.value} 点。\n{job.target}\n导出 ID  {self.export_id}"
            if self.remember:
                error = self.preferences.save(self.baseline, str(job.target.parent))
                message += "\n" + ("CSV 已保存，默认目录未确认。" + error if error else "默认目录已更新。")
        self._finish()
        if self.closing:
            self._message(message, self._resume_close)
        else:
            self._message(message)

    def _resume_close(self):
        self.closing = False
        QTimer.singleShot(0, self.window, self.window.close)

    def defer_close(self):
        if self.closing:
            return True
        if not self.job:
            self._finish()
            return False
        if self.exit_question:
            self.exit_question.activateWindow()
            return True
        ask = self.exit_question = self.views.Dialog(self.dialog, "关闭工作台")
        busy = self.job.committing
        ask.label_text = ask.label("正在提交，请等待导出结束。" if busy else "导出尚未完成，是否继续关闭？")
        ask.button("返回工作台", ask.reject, True)
        ask.proceed = ask.button("等待结束并继续关闭" if busy else "取消导出并继续关闭", ask.accept)

        def finished(code):
            if self.exit_question is ask:
                self.exit_question = None
                ask.deleteLater()
                if code and self.job:
                    self.closing = True
                    self._cancel()

        ask.finished.connect(finished)
        ask.open()
        return True

    def shutdown(self):
        self.closed = True
        self._discard()
