import hashlib

import pytest

from src.service.execution.one_shot_compute.thickness_session import ThicknessSession


class _Reservation:
    def __init__(self, size): self.size, self.closed = size, False
    def resize(self, size): self.size = size
    def close(self): self.closed = True


class _History:
    def __init__(self, limit=64 << 20): self.limit, self.used = limit, 0
    def reserve_auxiliary_memory(self, size):
        if self.used + size > self.limit: raise MemoryError("auxiliary budget")
        self.used += size
        r = _Reservation(size)
        return r


def _target(session, block, mesh):
    return session.target("session-A", block, "part", "frame-A", 1, mesh)


def _preview(session, target, path):
    return session.build("preview", {"path": str(path)}, target, None, "part", lambda: None)


def test_preview_snapshot_confirm_idempotence_and_stale_token(tmp_path):
    path = tmp_path / "points.csv"
    original = b"x,y,z,thickness\n0,0,0,100\n5,0,0,105\n10,0,0,110\n10,20,0,120\n5,20,0,115\n0,20,0,110\n"
    path.write_bytes(original)
    history = _History()
    session = ThicknessSession(None, history)
    block = type("Block", (), {})()
    target = _target(session, block, None)

    preview = _preview(session, target, path)
    session.publish("preview", preview, target)
    assert preview.batch.digest == hashlib.sha256(original).hexdigest()
    assert len(preview.batch.rows) == 6

    path.write_text("x,y,z,thickness\n99,99,99,1\n", encoding="utf-8")
    check = lambda: None
    measurement = session.build("confirm", {"token": preview.token}, target, None, "part", check)
    session.publish("confirm", measurement, target)
    duplicate = session.build("confirm", {"token": preview.token}, target, None, "part", check)
    assert duplicate is measurement
    assert duplicate.preview.batch.digest == hashlib.sha256(original).hexdigest()
    assert len(duplicate.preview.batch.rows) == 6

    # A new preview invalidates an unconfirmed prior token, while the already
    # confirmed immutable measurement remains available and unchanged.
    stale = _preview(session, target, path)
    session.publish("preview", stale, target)
    refreshed = _preview(session, target, path)
    session.publish("preview", refreshed, target)
    with pytest.raises(ValueError, match="预览已失效"):
        session.build("confirm", {"token": stale.token}, target, None, "part", check)
    with pytest.raises(ValueError, match="预览已失效"):
        session.build("confirm", {"token": preview.token}, target, None, "part", check)
    assert measurement.preview.batch.digest == hashlib.sha256(original).hexdigest()


def test_preview_refuses_low_shared_budget_without_publication(tmp_path):
    path = tmp_path / "points.csv"
    path.write_text("x,y,z,thickness\n0,0,0,100\n", encoding="utf-8")
    history = _History(limit=1024)
    session = ThicknessSession(None, history)
    block = type("Block", (), {})()
    target = _target(session, block, None)
    with pytest.raises(MemoryError, match="auxiliary budget"):
        _preview(session, target, path)
    assert "session-A" not in session._previews
