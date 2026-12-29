"""Exercise path provenance and weak history through the native workbench."""
import gc
from weakref import ref

import pytest

from test_defect_projection import wait_for
from test_surface_path_workbench import planning_workbench


@pytest.fixture
def preview(planning_workbench):
    app, controller, import_plane, ready = planning_workbench
    import_plane("csv")
    session = ready()
    session._fields["step_mm"].setValue(.25)
    session._generate.click()
    wait_for(app, lambda: session.panel.path is not None)
    assert session.export_source()[2] is session.panel.path
    return app, session


def generate(app, session):
    session._generate.click()
    assert session.export_source() is None
    wait_for(app, lambda: session.run is None and session.presentation is None)
    return session.panel.path


def move(app, session, direction):
    session.dialog.hide()
    session.undo.move(direction)
    wait_for(app, lambda: session.presentation is None and session.undo.history._move is None)


def replace_unknown(app, session):
    scope = session._active()[0]
    original = session.panel.path
    session.origins.clear()  # Simulate a pre-upgrade history which still owns this object.
    assert session.export_source() is None
    session.panel.show_page(1)
    cursor = session.undo.history.cursor
    confirmed = generate(app, session)
    assert confirmed is not original and confirmed.path == original.path
    assert session.export_source()[2] is confirmed
    assert session.panel.page == 1 and session.undo.history.cursor == cursor
    assert session.fallback[scope] is original
    return scope, original, ref(confirmed)


def test_trusted_repeat_and_weak_fallback_after_edit(preview):
    app, session = preview
    history = session.undo.history
    initial = session.export_source()[0]
    first = session.panel.path
    assert generate(app, session) is first
    assert session.export_source()[0] > initial
    scope, original, confirmed = replace_unknown(app, session)
    session._fields["step_mm"].setValue(.5)
    successor = ref(generate(app, session))
    assert scope not in session.fallback
    move(app, session, "undo")
    assert session.export_source()[2] is confirmed() and session.fallback[scope] is original
    cursor = history.cursor
    dialog = session.projection.dialog
    dialog.table.item(0, 5).setText("279")
    wait_for(app, lambda: session.presentation is None and session.panel.path is None)
    assert history.cursor == cursor + 1 and not history.can_redo
    dialog.project.click()
    wait_for(app, lambda: session.controller._projection_result is not None and dialog.project.isEnabled())
    session.open()
    other = generate(app, session)
    assert session.export_source()[2] is other
    gc.collect()
    assert successor() is None and confirmed() is None
    assert scope not in session.cache and session.fallback[scope] is original
    for cycle in range(2):
        if cycle:
            for _ in range(3):
                move(app, session, "redo")
            assert session.export_source()[2] is other
        for _ in range(3):
            move(app, session, "undo")
        assert history.cursor == cursor
        assert session.panel.path is original and session.actor_result is original
        assert session.viewport.path_frame_actors().keys() == session.names and session.names
        assert session.export_source() is None and scope not in session.fallback
    move(app, session, "undo")
    session.retry()
    wait_for(app, lambda: session.presentation is None)
    assert scope not in session.cache and scope not in session.fallback and session.panel.path is None
    move(app, session, "redo")
    assert session.panel.path is original and session.export_source() is None


@pytest.mark.parametrize("fault", ["frame", "timeout", "bind", "token", "cancel"])
def test_reconfirmation_failure_and_retry(preview, monkeypatch, fault):
    app, session = preview
    original = session.panel.path
    session.origins.clear()
    history = session.undo.history
    cursor = history.cursor
    history.record("redo sentinel", undo=lambda: True, redo=lambda: True)
    move(app, session, "undo")
    redo = history.next_record("redo")
    watch = session.viewport.watch_path_frame
    captured = []

    def hold(key, block, callback):
        if not captured:
            captured.append(key)
            return session.viewport._frame_number
        return watch(key, block, callback)

    monkeypatch.setattr(session.viewport, "watch_path_frame", hold)
    session._generate.click()
    wait_for(app, lambda: bool(captured))
    attempt = session.presentation
    assert attempt.previous is original and attempt.result is not original
    assert session.export_source() is None and attempt.token in history.pending
    if fault == "timeout":
        session._expire_frame()
    elif fault == "cancel":
        session.cancel()
    else:
        if fault == "token":
            history.complete(attempt.token, effective=False)
        if fault == "bind":
            bind = session.panel.bind_path

            def reject(result, *args):
                bind(result, *args)
                assert session.export_source() is None
                if result is attempt.result:
                    raise RuntimeError("injected binding failure")

            monkeypatch.setattr(session.panel, "bind_path", reject)
        session.on_frame(attempt.key, attempt.after_frame + 1, (attempt.model, attempt.actors), fault != "frame")
    wait_for(app, lambda: session.presentation is None)
    assert session.panel.path is original and session.export_source() is None
    assert not session._trusted(attempt.scope, attempt.result) and not history.pending
    assert history.cursor == cursor and history.next_record("redo") is redo
    confirmed = generate(app, session)
    assert session.export_source()[2] is confirmed and confirmed is not original
    assert history.cursor == cursor and history.next_record("redo") is redo


def test_inactive_move_preserves_display_and_restores_weak_target(preview, monkeypatch):
    app, session = preview
    scope, original, confirmed = replace_unknown(app, session)
    session._fields["step_mm"].setValue(.5)
    successor = generate(app, session)
    history = session.undo.history
    cursor = history.cursor
    resolutions = []
    resolve = history.resolve_move

    def track(move_id, *, committed):
        resolutions.append((move_id, committed))
        return resolve(move_id, committed=committed)

    monkeypatch.setattr(history, "resolve_move", track)
    with monkeypatch.context() as failure:
        def refuse(*_args, **_kwargs):
            raise RuntimeError("frame setup refused")

        failure.setattr(session.viewport, "add_path_overlay", refuse)
        move(app, session, "undo")
    assert len(resolutions) == 1 and not resolutions[-1][1]
    assert history.cursor == cursor and scope not in session.fallback and session.cache[scope] is successor
    session.retry()
    wait_for(app, lambda: session.presentation is None)
    session.controller.begin_pose_preview(original.block)
    wait_for(app, lambda: session.presentation is None and session.panel.path is None)
    for direction, expected in (("undo", confirmed()), ("redo", successor), ("undo", confirmed()), ("undo", None)):
        before = len(resolutions)
        move(app, session, direction)
        assert len(resolutions) == before + 1 and resolutions[-1][1]
        assert session.cache.get(scope) is expected
        assert session.fallback.get(scope) is (original if expected is confirmed() else None)
        assert session.panel.path is None and session.export_source() is None
    session.controller.end_pose_preview()
    wait_for(app, lambda: session.presentation is None)
    assert scope not in session.cache and scope not in session.fallback
    move(app, session, "redo")
    assert session.panel.path is original and session.export_source() is None


@pytest.mark.parametrize("invalidate", ["forget", "version", "close"])
def test_inflight_move_cannot_reinstall_invalid_target(preview, monkeypatch, invalidate):
    app, session = preview
    scope, original, confirmed = replace_unknown(app, session)
    session._fields["step_mm"].setValue(.5)
    generate(app, session)
    mark = scope.geometry
    history = session.undo.history
    with monkeypatch.context() as paused:
        paused.setattr(session.viewport, "watch_path_frame", lambda *_: session.viewport._frame_number)
        session.dialog.hide()
        session.undo.move("undo")
        attempt = session.presentation
        assert attempt.result is confirmed() and attempt.target.fallback() is original
        assert scope not in session.fallback and session.cache[scope] is session.panel.path
    if invalidate == "forget":
        session.forget(mark.block, mark.frame)
    elif invalidate == "version":
        session.record_version(mark.block, mark.frame, mark.version + 1)
    else:
        session.close()
    session.on_frame(attempt.key, attempt.after_frame + 1, (attempt.model, attempt.actors), True)
    wait_for(app, lambda: session.presentation is None)
    assert history._move is None and session.export_source() is None
    assert scope not in session.cache and scope not in session.fallback



def test_real_preview_menu_export_keeps_second_page(preview, tmp_path):
    import csv
    from PySide6.QtCore import QSettings
    from interaction.gui.path_csv_preferences import DirectoryPreferences, KEY

    app, session = preview
    session.dialog.hide()
    session.panel.show_page(1)
    result = session.panel.path
    window = session.panel.window()
    export = window._path_csv
    folder = tmp_path / "轨迹输出"
    folder.mkdir()

    def settings():
        return QSettings(str(tmp_path / "path.ini"), QSettings.Format.IniFormat)

    ini = settings()
    ini.setValue(KEY, str(folder))
    ini.sync()
    export.preferences = DirectoryPreferences(settings)
    window._action_registry.actions["export.path_csv"].trigger()
    prompt = export.dialog
    if prompt.unknown:
        prompt.agree.click()
    wait_for(app, lambda: prompt.save.isEnabled())
    prompt.save.click()
    wait_for(app, lambda: export.job is None and any(folder.glob("*.csv")))
    target, = folder.iterdir()
    with target.open(encoding="utf-8-sig", newline="") as stream:
        assert sum(1 for _ in csv.reader(stream)) == result.path.point_count + 1
    assert session.panel.page == 1 and session.panel.path is result
    app.activeModalWidget().accept()
