"""Keep task completion, native presentation and workbench history in one GUI session."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from itertools import count
from math import ceil
from time import monotonic
from weakref import WeakValueDictionary, ref

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QLabel,
)

from core.contracts.surface_path import (
    SURFACE_PATH_ACTION, SURFACE_PATH_ALGORITHM, PathParameters, SurfacePathUpdated, input_digest, projection_snapshot,
)
from core.contracts.ui_messages import TASK_CANCEL_ACTION
from core.contracts.workpiece_geometry import geometry_for


@dataclass(frozen=True)
class _Geometry:
    block: str
    version: int
    frame: str
    mesh: int
    scale: float | None


@dataclass(frozen=True)
class _Scope:
    project: str | None
    generation: int
    geometry: _Geometry
    signature: str


@dataclass
class _Run:
    request: str
    scope: _Scope
    projection_request: str
    annotation: str
    digest: str
    params: PathParameters
    token: int
    deadline: float
    algorithm: str
    task: str | None = None
    succeeded: bool = False
    output: SurfacePathUpdated | None = None


@dataclass(frozen=True)
class _ReplayTarget:
    scope: _Scope
    result: SurfacePathUpdated | None
    fallback: ref | None = None


@dataclass(frozen=True)
class _Replay:
    session: SurfacePathSession
    target: _ReplayTarget
    direction: str

    def __call__(self):
        return self.session._replay(self.target, self.direction)


@dataclass(frozen=True)
class _Display:
    key: int
    scope: _Scope
    model: object
    actors: dict
    result: SurfacePathUpdated


@dataclass
class _Presentation:
    key: int
    scope: _Scope | None
    model: object
    result: SurfacePathUpdated | None
    deadline: float
    token: int | None = None
    move: int | None = None
    restoring: bool = False
    target: _ReplayTarget | None = None
    previous: SurfacePathUpdated | None = None
    projection_request: str | None = None
    algorithm: str | None = None
    names: set[str] = field(default_factory=set)
    actors: dict = field(default_factory=dict)
    reusing_actors: bool = False
    after_frame: int = 0


class SurfacePathSession(QObject):
    export_changed = Signal()

    def __init__(self, controller, projection, viewport, panel):
        super().__init__(controller)
        self.controller, self.projection = controller, projection
        self.viewport, self.panel = viewport, panel
        self.undo = controller._undo_session
        self.geometry = {}
        self.versions = {}
        self.cache = WeakValueDictionary()
        self.fallback = WeakValueDictionary()
        self.origins = WeakValueDictionary()
        self.accepted = None
        self.export_revision = 0
        self.current = {}
        self.run = self.presentation = None
        self.names = set()
        self.actor_result = None
        self.display_id = count(1)
        self.session_dependency = ("surface_path", id(self))
        self.observed = None
        self.dialog = None
        self.choices = None
        self.frame_failure = None
        self.closed = self.needs_restore = False
        self.pair_timer = QTimer(self, singleShot=True)
        self.pair_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.pair_timer.timeout.connect(self._expire_run)
        self.frame_timer = QTimer(self, singleShot=True)
        self.frame_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.frame_timer.timeout.connect(self._expire_frame)

    def _invalidate_export(self, *, withdraw=True):
        if withdraw:
            self.accepted = None
        self.export_revision += 1
        self.export_changed.emit()

    def _trusted(self, scope, result):
        return self.origins.get((SURFACE_PATH_ALGORITHM, scope, id(result))) is result

    @staticmethod
    def _same_actors(expected, actual):
        return expected.keys() == actual.keys() and all(actual[name] is actor for name, actor in expected.items())

    def _displayed(self):
        display = self.accepted
        if (self.closed or self.run or self.presentation or self.needs_restore or display is None
                or self.viewport._path_cover is not None):
            return None
        scope, model, source = self._active()
        result = display.result
        if (scope != display.scope or model is not display.model or self.cache.get(scope) is not result
                or self.panel.path is not result or self.actor_result is not result
                or not self.names or self.names != display.actors.keys()
                or not self._same_actors(display.actors, self.viewport.registered_path_actors(self.names))
                or not self._same_actors(display.actors, self.viewport.path_frame_actors())):
            return None
        return self.export_revision, source[2].request_id, result

    def export_source(self):
        source = self._displayed()
        if source is None:
            return None
        result = source[2]
        if (not self._trusted(self.accepted.scope, result) or not result.path.blocks
                or not 1 <= result.path.point_count <= 100_000
                or result.scale_mm is not None and (type(result.scale_mm) not in (float, int) or result.scale_mm != 1)):
            return None
        return source

    def export_reason(self):
        if self.needs_restore:
            return "轨迹预览待恢复，请先重试预览"
        if self.accepted is not None and not self._trusted(self.accepted.scope, self.accepted.result):
            return "当前轨迹来源无法确认，请按原参数重新生成"
        return "请先生成并确认当前工件的轨迹预览"

    def _status(self, message):
        self.controller._status(message)
        if self.dialog is not None:
            self._message.setText(message)
            self._retry.setEnabled(self.needs_restore)

    def geometry_ready(self, message):
        self.geometry[message.block] = (message.version, message.workpiece_frame_id, ref(message.mesh))
        key = message.block, message.workpiece_frame_id
        saved = self.current.get(key)
        if saved is not None and (saved.mesh_revision, saved.mesh_instance) != (message.version, id(message.mesh)):
            self.current.pop(key)
        self.sync()

    @staticmethod
    def _version_dependency(block, frame, revision):
        return ("surface_path_version", block, frame, revision)

    def record_version(self, block, frame, revision):
        key = block, frame
        previous = self.versions.get(key)
        if previous is not None and revision <= previous:
            return
        self.versions[key] = revision
        if previous is not None:
            dependency = self._version_dependency(block, frame, previous)
            self.undo.history.invalidate_dependency(dependency, "工件网格版本已更新")
            self.current.pop(key, None)
            for scope in set(self.cache) | set(self.fallback):
                mark = scope.geometry
                if (mark.block, mark.frame, mark.version) == (*key, previous):
                    self.cache.pop(scope, None)
                    self.fallback.pop(scope, None)
            self.sync()

    def _geometry(self, block):
        record = self.geometry.get(block)
        if record is None or (mesh := record[2]()) is None:
            return None
        version, frame, _ = record
        geometry = geometry_for(mesh)
        if geometry is not None and geometry.frame != frame:
            return None
        return _Geometry(block, version, frame, id(mesh), geometry.scale_mm if geometry is not None else None)

    def forget(self, block, frame):
        mark = self.geometry.get(block)
        if mark is not None and mark[1] == frame:
            self.geometry.pop(block)
        self.current.pop((block, frame), None)
        self.versions.pop((block, frame), None)
        for scope in set(self.cache) | set(self.fallback):
            if (scope.geometry.block, scope.geometry.frame) == (block, frame):
                self.cache.pop(scope, None)
                self.fallback.pop(scope, None)
        self.sync()

    def _active(self):
        source = self.projection.planning_source()
        if source is None:
            return None, None, None
        target, _, _, signature = source
        block, _, version, frame, _ = target
        mark = self._geometry(block)
        if (mark is None or self.versions.get((block, frame)) != version or (mark.version, mark.frame) != (version, frame)
                or self.controller.pose_preview_active(block)):
            return None, None, source
        model = self.viewport.path_model_actor(block)
        if model is None:
            return None, None, source
        state = self.controller.state
        return _Scope(state.project_id, state.generation, mark, signature), model, source

    def open(self):
        capability = self.controller._capabilities.get(SURFACE_PATH_ACTION)
        if capability is None or not capability.available:
            self._status(capability.message if capability and capability.message else "轨迹规划能力不可用。")
            return
        scope, _, source = self._active()
        if scope is None and not self.needs_restore:
            self._status("请显示工件，并对闭合轮廓完成贴面计算后再生成轨迹。")
            return
        if self.dialog is None:
            self._create_dialog()
        self._refresh_choices(source)
        if scope is not None and scope.geometry.scale is None:
            self._status("未确认工件单位，按场景毫米计算。")
        self._retry.setEnabled(self.needs_restore)
        self.dialog.show()
        self.dialog.raise_()

    def _create_dialog(self):
        self.dialog = dialog = QDialog(self.controller._window)
        dialog.setWindowTitle("表观缺陷修复规划")
        dialog.setObjectName("surfacePathDialog")
        layout = QFormLayout(dialog)
        self._contour = QComboBox(dialog)
        self._contour.setObjectName("surfacePathContour")
        layout.addRow("缺陷轮廓", self._contour)
        self._contour.currentIndexChanged.connect(self._inputs_edited)
        self._fields = {}
        for key, label, value in (("angle_deg", "扫描方向（°）", 0), ("row_mm", "行距（mm）", 10),
                                  ("step_mm", "最大点距（mm）", 5), ("margin_mm", "边界余量（mm）", 0)):
            spin = QDoubleSpinBox(dialog)
            spin.setObjectName(f"surfacePath_{key}")
            spin.setDecimals(3)
            if key == "angle_deg":
                spin.setRange(0, 360)
            else:
                spin.setRange(0 if key == "margin_mm" else .001, 1_000_000)
            spin.setValue(value)
            spin.valueChanged.connect(self._inputs_edited)
            layout.addRow(label, spin)
            self._fields[key] = spin
        hint = QLabel("按贴面相机的最近连续表面规划。行距是相邻行在共同横截线上沿表面的间距上限；遇孔或凹口时轨迹可分块。", dialog)
        hint.setWordWrap(True)
        layout.addRow(hint)
        self._message = QLabel(dialog)
        self._message.setTextFormat(Qt.TextFormat.PlainText)
        self._message.setWordWrap(True)
        layout.addRow(self._message)
        controls = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, dialog)
        role = QDialogButtonBox.ButtonRole.ActionRole
        self._generate = controls.addButton("生成轨迹", role)
        self._generate.setObjectName("surfacePathGenerate")
        self._cancel = controls.addButton("取消规划", role)
        self._retry = controls.addButton("重试预览", role)
        self._cancel.setEnabled(False)
        self._generate.clicked.connect(self.generate)
        self._cancel.clicked.connect(self.cancel)
        self._retry.clicked.connect(self.retry)
        controls.rejected.connect(dialog.hide)
        layout.addRow(controls)

    def _refresh_choices(self, source):
        output = source[2] if source is not None else None
        key = output.request_id if output is not None else None
        if self.dialog is None or self.choices == key:
            return
        self.choices = key
        previous = self._contour.currentData()
        self._contour.blockSignals(True)
        try:
            self._contour.clear()
            for contour in output.result["contours"] if output is not None else ():
                name = contour["annotation_id"]
                label = name if contour["status"] == "valid_closed" else f"{name}（需检查闭合或贴面完整性）"
                self._contour.addItem(label, name)
            index = self._contour.findData(previous)
            self._contour.setCurrentIndex(max(index, 0))
        finally:
            self._contour.blockSignals(False)

    def _inputs_edited(self, *_):
        if self.run is not None:
            self._abandon_run("规划参数已修改，请重新生成。", cancel=True)
        if self.presentation is not None and self.presentation.token is not None:
            self._fail_frame("规划参数已修改，请重新生成。")

    def cancel(self):
        if self.run is not None:
            self._abandon_run("已取消轨迹规划。", cancel=True)
        elif self.presentation is not None and self.presentation.token is not None:
            self._fail_frame("已放弃本次轨迹预览。")

    def _show_boundary(self, annotation, message, location):
        dialog = self.projection.dialog
        if dialog is not None:
            dialog.show_path_issue(annotation, message, location)

    def generate(self):
        scope, _, source = self._active()
        if scope is None or source is None:
            self._status("当前工件或贴面结果已变化，请重新选择。")
            return
        if not self.controller.projection_available(SURFACE_PATH_ACTION):
            return
        _, scene, output, signature = source
        self._refresh_choices(source)
        contour = next((item for item in output.result["contours"]
                        if item["annotation_id"] == self._contour.currentData()), None)
        try:
            annotations = scene.get("annotations", [])
            if not annotations:
                raise ValueError("当前场景没有可用标注，请添加轮廓标注并重新贴面。")
            if contour is None:
                if not output.result["contours"]:
                    raise ValueError("当前贴面结果没有可规划的轮廓，请补充轮廓标注并重新贴面。")
                raise ValueError("所选轮廓与当前贴面结果不一致，请重新选择轮廓。")
            if not any(item.get("id") == contour["annotation_id"] and item.get("kind") == "contour"
                       for item in annotations):
                raise ValueError("所选轮廓与当前场景标注不一致，请重新贴面后再规划。")
            if contour["status"] != "valid_closed":
                ring = next((ring for ring in contour["rings"] if ring["status"] != "valid_closed"), None)
                location = {}
                if ring is not None:
                    location["ring"] = ring["ring_id"]
                    segment = next((part for part in ring["segments"] if part["status"] != "valid"), None)
                    if segment is not None:
                        location.update(edge=segment["edge_index"], start=segment["t_start"], end=segment["t_end"])
                if ring is None:
                    message = "轮廓状态与贴面结果不一致，请重新贴面。"
                elif ring.get("status") == "valid":
                    message = "标注轮廓未闭合，请闭合轮廓后重新贴面。"
                else:
                    message = "轮廓贴面有缺段，请修正标注后重新贴面。"
                self._show_boundary(contour["annotation_id"], message, location)
                raise ValueError(message)
            scale = scope.geometry.scale
            if scale is not None and (type(scale) not in (int, float) or scale != 1.):
                raise ValueError(f"工件尺度 {scale!r} 与毫米场景冲突，请统一单位后重新贴面。")
            params = PathParameters(**{key: spin.value() for key, spin in self._fields.items()})
            snapshot = projection_snapshot(scene, contour, signature, output.request_id,
                                           output.result.get("algorithm_version"))
            digest = input_digest(snapshot)
        except (ValueError, TypeError, KeyError) as exc:
            self._status(str(exc))
            return
        self.controller.submit(SURFACE_PATH_ACTION, {
            "block": scope.geometry.block, "workpiece_frame_id": scope.geometry.frame,
            "mesh_revision": scope.geometry.version, "params": asdict(params),
            "snapshot": snapshot, "snapshot_digest": digest,
        })

    def begin(self, command):
        scope, _, source = self._active()
        if (self.closed or scope is None or source is None or self.run is not None
                or self.presentation is not None and not self.presentation.restoring):
            return False
        payload = command.payload
        target = scope.geometry
        origin = source[2].request_id
        snapshot = payload.get("snapshot")
        if (not isinstance(snapshot, dict) or
                (payload.get("block"), payload.get("mesh_revision"), payload.get("workpiece_frame_id"),
                 snapshot.get("projection_request"), snapshot.get("scene_signature")) != (
                    target.block, target.version, target.frame, origin, scope.signature)):
            return False
        try:
            params = PathParameters(**payload["params"])
            digest = payload["snapshot_digest"]
            annotation = snapshot["annotation_id"]
        except (TypeError, KeyError, ValueError):
            return False
        if self.presentation is not None:
            self._abandon_presentation()
            self.needs_restore = True
        token = self.undo.history.reserve("生成表观缺陷修复轨迹", self._deps(scope))
        self.run = _Run(command.request_id, scope, origin, annotation, digest, params, token, monotonic() + 150,
                        snapshot.get("algorithm"))
        self._invalidate_export(withdraw=False)
        self.pair_timer.start(150_000)
        if self.dialog is not None:
            self._generate.setEnabled(False)
            self._cancel.setEnabled(True)
        self._status("正在计算曲面轨迹。")
        return True

    def _deps(self, scope):
        mark = scope.geometry
        return (("workpiece", mark.block, mark.frame), self._version_dependency(mark.block, mark.frame, mark.version),
                self.session_dependency)

    def reject(self, request, message):
        if self.run is not None and self.run.request == request:
            self._abandon_run(message, cancel=False)

    def on_task(self, event):
        run = self.run
        if (run is None or event.request_id != run.request
                or event.diagnostics.get("action_id") != SURFACE_PATH_ACTION
                or event.diagnostics.get("block") != run.scope.geometry.block
                or event.input_version != run.scope.geometry.version
                or (run.task is not None and run.task != event.task_id)):
            return
        run.task = event.task_id
        if event.status in {"failed", "cancelled"}:
            message = event.diagnostics.get("message") or event.diagnostics.get("reason") or (
                "轨迹规划已取消。" if event.status == "cancelled" else "轨迹规划失败。")
            if (location := event.diagnostics.get("path_boundary")) and self._active()[0] == run.scope:
                self._show_boundary(run.annotation, message, location)
            self._abandon_run(message, cancel=False)
        elif event.status == "succeeded":
            run.succeeded = True
            self._ready()

    def on_result(self, result):
        run = self.run
        if run is None or result.request_id != run.request or run.output is not None:
            return
        target = run.scope.geometry
        if ((result.project_id, result.ui_generation, result.block, result.mesh_revision,
             result.workpiece_frame_id, result.mesh_instance, result.scale_mm, result.snapshot_digest,
             result.annotation_id, result.params) != (run.scope.project, run.scope.generation, target.block,
                                                     target.version, target.frame, target.mesh, target.scale,
                                                     run.digest, run.annotation, run.params)
                or (run.task is not None and run.task != result.task_id)):
            return
        run.task = result.task_id
        run.output = result
        self._ready()

    def _take_run(self):
        run, self.run = self.run, None
        self.pair_timer.stop()
        self.controller._pending.pop(run.request, None)
        if self.dialog is not None:
            self._generate.setEnabled(True)
            self._cancel.setEnabled(False)
        return run

    def _abandon_run(self, message, *, cancel):
        if self.run is None:
            return
        run = self._take_run()
        self.undo.history.complete(run.token, effective=False)
        self.export_changed.emit()
        if cancel and not run.succeeded:
            self.controller.submit(TASK_CANCEL_ACTION, {"task_id": run.task or run.request})
        self._status(message)
        self.controller.availability_changed.emit()

    def _expire_run(self):
        if self.run is not None:
            self._abandon_run("等待轨迹计算结果超时，请重新生成。", cancel=True)

    def _ready(self):
        run = self.run
        if monotonic() >= run.deadline:
            self._expire_run()
            return
        if not run.succeeded or run.output is None:
            return
        scope, model, source = self._active()
        if scope != run.scope or source[2].request_id != run.projection_request:
            self._abandon_run("规划目标或贴面已变化。", cancel=False)
            return
        self._take_run()
        previous = self._lookup_for_restore(scope)
        if (previous is not None and previous.params == run.params
                and previous.content_digest == run.output.content_digest and previous.path == run.output.path):
            if self._trusted(scope, previous) or previous is run.output:
                self.undo.history.complete(run.token, effective=False)
                self._status("轨迹与当前版本一致。" if self._trusted(scope, previous) else self.export_reason())
                if self._displayed() is None:
                    self.retry()
                self.export_changed.emit()
                self.controller.availability_changed.emit()
                return
            self._stage(scope, model, run.output, token=run.token, previous=previous,
                        projection_request=run.projection_request, algorithm=run.algorithm)
            return
        self._stage(scope, model, run.output, token=run.token, algorithm=run.algorithm)

    def _clear_names(self, names):
        for name in names:
            try:
                self.viewport.remove_path_overlay(name)
            except Exception as exc:
                self._status(f"清理轨迹图形失败 · {exc}")

    def _abandon_presentation(self):
        attempt, self.presentation = self.presentation, None
        self.frame_timer.stop()
        self.viewport.unwatch_path_frame()
        if attempt is not None:
            try:
                if attempt.reusing_actors:
                    self.viewport.set_path_actors_visible(attempt.names, False)
                else:
                    self._clear_names(attempt.names)
            finally:
                if attempt.token in self.undo.history.pending:
                    self.undo.history.complete(attempt.token, effective=False)
                if attempt.move is not None and self._pending_move(attempt.move):
                    self.undo.history.resolve_move(attempt.move, committed=False)
        return attempt

    def _stage(self, scope, model, result, *, token=None, move=None, restoring=False,
               target=None, previous=None, projection_request=None, algorithm=None):
        self._abandon_presentation()
        attempt = _Presentation(next(self.display_id), scope, model, result, monotonic() + 5,
                                token, move, restoring, target, previous, projection_request, algorithm)
        self.presentation = attempt
        self._invalidate_export()
        self.needs_restore = False
        try:
            self.viewport.set_path_cover("正在确认轨迹预览…")
            if self.dialog is not None and token is not None:
                self._generate.setEnabled(False)
                self._cancel.setEnabled(True)
            if (previous is None and result is not None and result is self.actor_result and self.names
                    and set(self.viewport.registered_path_actors(self.names)) == self.names):
                attempt.names.update(self.names)
                attempt.reusing_actors = True
                self.viewport.set_path_actors_visible(self.names, True)
            else:
                self.viewport.set_path_actors_visible(self.names, False)
            if result is not None and not attempt.reusing_actors:
                self._draw(attempt)
            attempt.actors = self.viewport.registered_path_actors(attempt.names)
            if set(attempt.actors) != attempt.names:
                raise RuntimeError("轨迹图形登记不完整。")
            delay = ceil((attempt.deadline - monotonic()) * 1_000)
            if delay <= 0:
                raise TimeoutError("轨迹显示超时。")
            block = scope.geometry.block if scope is not None else None
            attempt.after_frame = self.viewport.watch_path_frame(attempt.key, block, self.on_frame)
            self.frame_timer.start(delay)
            return True
        except Exception as exc:
            self._fail_frame(f"无法准备轨迹预览 · {exc}")
            return False

    def _draw(self, attempt):
        import numpy as np
        import pyvista as pv

        path = attempt.result.path
        record = self.geometry.get(attempt.result.block)
        mesh = record[2]() if record is not None else None
        source = self.projection.planning_source()
        camera = source[1]['camera']['T_camera_from_workpiece'] if source is not None else None
        if mesh is None or camera is None:
            raise RuntimeError("轨迹几何或相机信息已失效。")
        camera = np.asarray(camera, dtype=np.float64)
        camera_center = -camera[:3, :3].T @ camera[:3, 3]
        starts, ends, face_ids, kinds = [], [], [], []
        for block in path.blocks:
            start = block.start
            for segment in block.segments:
                starts.append(start)
                ends.append(segment.end)
                face_ids.append(segment.face_id)
                kinds.append(segment.kind)
                start = segment.end
        starts = np.asarray(starts, dtype=np.float64)
        ends = np.asarray(ends, dtype=np.float64)
        face_ids = np.asarray(face_ids, dtype=np.int64)
        kinds = np.asarray(kinds)
        triangles = np.asarray(mesh.vertices)[np.asarray(mesh.faces)[face_ids]]
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)
        midpoint = (starts + ends) * 0.5
        normals[np.einsum("ij,ij->i", normals, camera_center - midpoint) < 0] *= -1
        for kind, color in (("scan", "#29d4fa"), ("turn", "#ffbd54")):
            selected = kinds == kind
            if np.any(selected):
                count = int(selected.sum())
                poly = pv.PolyData()
                poly.points = np.stack((starts[selected], ends[selected]), axis=1).reshape(-1, 3)
                poly.point_data["surface_path_normal"] = normals[selected].astype(np.float32).repeat(2, axis=0)
                poly.lines = np.column_stack((np.full(count, 2, dtype=np.int64),
                                              np.arange(2 * count, dtype=np.int64).reshape(-1, 2))).ravel()
                name = f"surface_path:{attempt.key}:{kind}"
                attempt.names.add(name)
                self.viewport.add_path_overlay(name, poly, color=color, line_width=3, lighting=False)

    def _expire_frame(self):
        if self.presentation is not None:
            self._fail_frame("轨迹首帧确认超时。")

    def _fail_frame(self, message):
        attempt = self._abandon_presentation()
        if attempt is None:
            return
        self._planning_done()
        if attempt.restoring:
            self.needs_restore = True
            self.viewport.set_path_cover("预览待恢复 · 从规划窗口重试")
            self._status(f"{message} 预览待恢复，可重试。")
        else:
            self.frame_failure = message
            self._status(message)
            self.retry()
        self.controller.availability_changed.emit()

    def _planning_done(self):
        if self.dialog is not None and self.run is None:
            self._generate.setEnabled(True)
            self._cancel.setEnabled(False)

    def on_frame(self, key, frame, members, succeeded):
        attempt = self.presentation
        if attempt is None or attempt.key != key:
            return
        scope, model, _ = self._active()
        before, before_page = self.panel.path, self.panel.page
        if (not succeeded or not members or frame <= attempt.after_frame or monotonic() >= attempt.deadline
                or members[0] is not attempt.model or not self._same_actors(attempt.actors, members[1])
                or scope != attempt.scope or model is not attempt.model):
            self._fail_frame("轨迹帧未包含完整的当前工件及轨迹。")
            return
        if not self._history_valid(attempt):
            self._fail_frame("轨迹历史操作已失效。")
            return
        result = attempt.result
        try:
            page = before_page if before is result or before is attempt.previous and before is not None else 0
            records = self.panel.prepare_page(result, page)
            if self.presentation is not attempt:
                return
            self.panel.bind_path(result, records, page)
            if self.presentation is not attempt:
                return
            if (monotonic() >= attempt.deadline or self.panel.path is not result
                    or not self._same_actors(attempt.actors, self.viewport.path_frame_actors())
                    or not self._same_actors(attempt.actors, self.viewport.registered_path_actors(attempt.names))
                    or not self._history_valid(attempt)):
                raise TimeoutError("轨迹绑定已超时或工件已变化。")
            self._commit(attempt)
        except Exception as exc:
            if self.presentation is not attempt:
                return
            try:
                self.panel.bind_path(before, self.panel.prepare_page(before, before_page), before_page)
            except Exception as rollback:
                self._status(f"轨迹点表恢复待重试 · {rollback}")
            if self.presentation is attempt:
                self._fail_frame(f"无法绑定轨迹点表 · {exc}")
            return
        self.presentation = None
        self.frame_timer.stop()
        retired = self.names - attempt.names
        self.names = attempt.names
        self.actor_result = result
        self._clear_names(retired)
        self._planning_done()
        self.viewport.set_path_cover(None)
        if result is not None and self.cache.get(scope) is result and self.presentation is None and not self.closed:
            self.accepted = _Display(key, scope, model, attempt.actors, result)
            if attempt.algorithm is not None:
                self.origins[attempt.algorithm, scope, id(result)] = result
        self.export_changed.emit()
        if not attempt.restoring and result is not None:
            self.frame_failure = None
            if attempt.token is not None and attempt.previous is None:
                self.controller._window.show_path_points()
            path = result.path
            scale = " · 模型尺度按 mm 假定" if result.scale_mm is None else ""
            self._status(f"轨迹已显示 · {path.rows} 行 · {len(path.blocks)} 块 · "
                         f"{path.point_count} 点 · {path.length_mm:.2f} mm{scale}")
        elif attempt.restoring:
            if self.frame_failure is not None:
                message, self.frame_failure = self.frame_failure, None
                self._status(f"{message} 已恢复上一版预览。" if result is not None else message)
            elif result is not None:
                self._status("已恢复轨迹预览。")
        if result is not None and not self._trusted(scope, result):
            self._status("预览已恢复，来源仍未确认，请重新生成" if attempt.restoring and before is result
                         else "已恢复原预览，导出前请重新生成")
        self.controller.availability_changed.emit()

    def _history_valid(self, attempt):
        scope, model, source = self._active()
        if (self.presentation is not attempt or self.closed or scope != attempt.scope or model is not attempt.model
                or scope is not None and not self._compatible(scope)):
            return False
        if attempt.token is not None:
            return (attempt.token in self.undo.history.pending
                    and (attempt.previous is None or (self.cache.get(scope) is attempt.previous
                         and source[2].request_id == attempt.projection_request)))
        if attempt.move is not None:
            return (attempt.target.scope == scope and attempt.target.result is attempt.result
                    and self._move_valid(attempt.move, attempt.target))
        return self.cache.get(scope) is attempt.result

    def _compatible(self, scope):
        state = self.controller.state
        mark = scope.geometry
        geometry = self._geometry(mark.block)
        return (not self.closed and (state.project_id, state.generation) == (scope.project, scope.generation)
                and self.versions.get((mark.block, mark.frame)) == mark.version
                and (geometry is None or geometry.frame != mark.frame or geometry == mark))

    def _lookup_for_restore(self, scope):
        if scope is None or not self._compatible(scope):
            return None
        result = self.cache.get(scope)
        if result is None:
            result = self.fallback.pop(scope, None)
            if result is not None:
                self.cache[scope] = result
        return result

    def _snapshot(self, scope):
        result = self._lookup_for_restore(scope)
        fallback = self.fallback.get(scope)
        return _ReplayTarget(scope, result, ref(fallback) if fallback is not None else None)

    def _commit(self, attempt):
        history = self.undo.history
        scope, result = attempt.scope, attempt.result
        if attempt.restoring:
            return
        if attempt.move is not None:
            self._commit_move(attempt.move, attempt.target)
            return
        if attempt.previous is not None:
            if not history.complete(attempt.token, effective=False):
                raise RuntimeError("轨迹历史预留已失效。")
            self._save(scope, result, fallback=attempt.previous)
            return
        old = self._snapshot(scope)
        new = _ReplayTarget(scope, result)
        if not history.complete(attempt.token, effective=True, undo=_Replay(self, old, "undo"),
                                redo=_Replay(self, new, "redo")):
            raise RuntimeError("轨迹历史预留已失效。")
        self._save(scope, result)

    def _save(self, scope, result, *, fallback=None):
        key = scope.geometry.block, scope.geometry.frame
        self.fallback.pop(scope, None)
        if result is None:
            self.cache.pop(scope, None)
            self.current.pop(key, None)
            return
        self.cache[scope] = result
        self.current[key] = result
        if fallback is not None:
            self.fallback[scope] = fallback

    def _pending_move(self, move_id):
        move = self.undo.history._move
        return move is not None and move.move_id == move_id

    def _move_valid(self, move_id, target):
        move = self.undo.history._move
        return (self._pending_move(move_id) and self._compatible(target.scope)
                and move.invalidated.isdisjoint(self._deps(target.scope))
                and isinstance(callback := getattr(move.target, move.direction), _Replay)
                and callback.session is self and callback.direction == move.direction and callback.target is target)

    def _commit_move(self, move_id, target):
        fallback = target.fallback() if target.fallback is not None else None
        if not self._move_valid(move_id, target) or not self.undo.history.resolve_move(move_id, committed=True):
            raise RuntimeError("轨迹历史移动已失效。")
        self._save(target.scope, target.result, fallback=fallback)

    def _replay(self, target, direction):
        move = self.undo._active_move
        if move is None or not self._pending_move(move.move_id):
            return None
        if move.direction != direction or not self._move_valid(move.move_id, target):
            return False
        current, model, _ = self._active()
        if current != target.scope:
            try:
                self._commit_move(move.move_id, target)
            except RuntimeError:
                return False if self._pending_move(move.move_id) else None
            self._invalidate_export(withdraw=False)
        else:
            self._stage(target.scope, model, target.result, move=move.move_id, target=target)
        return None

    def retry(self):
        scope, model, _ = self._active()
        self._stage(scope, model, self._lookup_for_restore(scope), restoring=True)

    def sync(self, *_):
        if self.closed:
            return
        scope, model, source = self._active()
        self._refresh_choices(source)
        request = source[2].request_id if source is not None else None
        if self.run is not None and (self.run.scope, self.run.projection_request) != (scope, request):
            self._abandon_run("工件或贴面输入已变化，已放弃在途规划。", cancel=True)
        observed = scope, model, request
        if self.observed is not None and self.observed[0] == scope and self.observed[1] is model and self.observed[2] == request:
            return
        same_model = self.observed is not None and self.observed[0] == scope and self.observed[1] is model
        self.observed = observed
        if same_model and self.presentation is None:
            self._invalidate_export(withdraw=False)
            return
        self._invalidate_export()
        pending = self._abandon_presentation()
        self._planning_done()
        result = self._lookup_for_restore(scope)
        if self.panel.path is not result:
            # A new input scope clears the prior table. A compatible snapshot
            # is published only with its new native frame.
            self.panel.bind_path(None, [])
        if pending is not None or self.names or result is not None or self.needs_restore:
            self._stage(scope, model, result, restoring=True)

    def close(self):
        self.closed = True
        self._invalidate_export()
        self._abandon_run("轨迹规划已关闭。", cancel=True)
        self._abandon_presentation()
        self._clear_names(self.names)
        self.names.clear()
        self.cache.clear()
        self.fallback.clear()
        self.origins.clear()
        self.current.clear()
        self.actor_result = None
        self.geometry.clear()
        self.versions.clear()
        self.undo.history.invalidate_dependency(self.session_dependency, "轨迹规划会话已关闭")
        self.panel.bind_path(None, [])
        self.viewport.set_path_cover(None)
        if self.dialog is not None:
            self.dialog.close()
