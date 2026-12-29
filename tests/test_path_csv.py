"""Black-box file contract and publication boundary tests."""
import csv
from dataclasses import replace
import os
from pathlib import Path

import pytest

from core.contracts.surface_path import PathBlock, PathSegment, SurfacePath
from interaction.output import path_csv as output
from interaction.path_points import iter_points

WORK = "W" + "abcd" * 16
EXPORT = output.new_export_id()
NAME = output.filename("工件", WORK, EXPORT)
XYZ = (0.123456789012345, 2e-122, -0.0)
WEIGHTS = (1., 0., 0.)


def path_of(count=3, blocks=1):
    sizes = [count - 2 * (blocks - 1)] + [2] * (blocks - 1)
    result = []
    start = XYZ
    for size in sizes:
        segments = tuple(PathSegment((i + 1., 0., -0.), 1, WEIGHTS, WEIGHTS,
                                     "scan" if i % 2 == 0 else "turn") for i in range(size - 1))
        result.append(PathBlock(start, segments))
        start = segments[-1].end
    return SurfacePath(tuple(result), 1, count, 1., 1., 0.)


def save(target, path=None, *, grant=lambda: True, cancel=lambda: False, checked=None):
    return output.write_csv(path or path_of(), WORK, EXPORT, checked or output.check_target(target),
                            cancel, lambda n: None, grant)


@pytest.mark.parametrize("size", [499, 500, 501, 504, 100000])
def test_bytes_and_sequence(tmp_path, size):
    path = path_of(size, 8192 if size == 100000 else 2)
    target = tmp_path / NAME
    assert save(target, path) == size
    assert_complete_csv(target, path)
    assert list(iter_points(path, 498, 501)) == list(iter_points(path))[498:501]
    assert list(tmp_path.iterdir()) == [target]


def assert_complete_csv(target, path):
    size = path.point_count
    content = target.read_bytes()
    assert content.startswith(b"\xef\xbb\xbf") and content.count(b"\xef\xbb\xbf") == 1
    assert content.endswith(b"\r\n") and content.count(b"\r\n") == size + 1
    assert content.count(b"\n") == content.count(b"\r") == size + 1
    with target.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        assert next(reader) == "点 ID,序号,路径块,X,Y,Z,坐标系,单位,段类型,工件 ID,导出 ID".split(",")
        index = 0
        for number, block in enumerate(path.blocks, 1):
            expected = [(block.start, "起点")]
            expected.extend((s.end, "扫描" if s.kind == "scan" else "换行") for s in block.segments)
            for xyz, kind in expected:
                index += 1
                assert next(reader) == [f"P{index}", str(index), str(number), *map(repr, xyz),
                                        "workpiece", "mm", kind, WORK, EXPORT]
        assert index == size and next(reader, None) is None


def test_name(tmp_path):
    assert output.default_prefix("D:/中文 空格/零.件.stl") == "轨迹点_零_件"
    assert output.default_prefix("") == "轨迹点_工件"
    assert output.workpiece_id(WORK[1:]) == WORK
    assert output.new_export_id() != EXPORT
    for name in ("工件.CSV", NAME):
        assert output.filename(name, WORK, EXPORT) == NAME
    for name in ("", "../x", "a\\b", "LPT1", "con", "a ", ".csv", "b.dat", "c.csv.csv",
                 "x" * 155, NAME.replace(EXPORT, output.new_export_id())):
        with pytest.raises(ValueError):
            output.filename(name, WORK, EXPORT)
    for directory in (Path("relative"), tmp_path / "%TEMP%", tmp_path / "absent"):
        with pytest.raises((ValueError, OSError)):
            output.check_directory(directory)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("path", [
    replace(path_of(), rows=4097), replace(path_of(), point_count=2),
    replace(path_of(), point_count=100001), replace(path_of(), blocks=()),
    replace(path_of(), blocks=(PathBlock(XYZ, ()),)),
    *(replace(path_of(), blocks=(replace(path_of().blocks[0], start=value),))
      for value in ((1, 2), (1, 2, True), (0, 1, float("nan")), (0, 1, float("inf")))),
    replace(path_of(), blocks=(PathBlock(XYZ, (replace(path_of().blocks[0].segments[0], kind="foo"),)),),
            point_count=2),
])
def test_invalid(tmp_path, path):
    with pytest.raises(ValueError):
        save(tmp_path / NAME, path)
    assert not list(tmp_path.iterdir())


def test_race(tmp_path):
    target = tmp_path / NAME

    def grant():
        assert not target.exists()
        target.write_bytes(b"winner")
        return True

    with pytest.raises(FileExistsError):
        save(target, grant=grant)
    with pytest.raises(FileExistsError):
        output.check_target(target)
    assert target.read_bytes() == b"winner"
    assert list(tmp_path.iterdir()) == [target]


def test_directory_identity(tmp_path):
    folder = tmp_path / "路径"
    folder.mkdir()
    target = folder / NAME
    checked = output.check_target(target)
    folder.rename(tmp_path / "旧")
    folder.mkdir()
    with pytest.raises(OSError):
        save(target, checked=checked)
    assert not list(folder.iterdir())


def test_cancel(tmp_path):
    target = tmp_path / NAME
    with pytest.raises(output.ExportCancelled):
        save(target, grant=lambda: False)
    with pytest.raises(output.ExportCancelled):
        save(target, cancel=lambda: any(tmp_path.iterdir()))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("operation", ["fsync", "_publish", "_write_rows"])
def test_io_failure(tmp_path, monkeypatch, operation):
    def fail(*args):
        raise OSError("injected")

    monkeypatch.setattr(os if operation == "fsync" else output, operation, fail)
    with pytest.raises(OSError, match="injected"):
        save(tmp_path / NAME)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("failure", ["close", "short", "flush"])
def test_stream_boundary(tmp_path, monkeypatch, failure):
    open_stream = output._stream

    class Injected:
        def __init__(self, handle):
            self.stream = open_stream(handle)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.stream.close()
            if failure == "close":
                raise OSError("close")

        def write(self, data):
            if failure == "short":
                return self.stream.write(data[:-1])
            return self.stream.write(data)

        def flush(self):
            if failure == "flush":
                raise OSError("flush")
            self.stream.flush()

        def fileno(self):
            return self.stream.fileno()

    monkeypatch.setattr(output, "_stream", Injected)
    with pytest.raises(OSError):
        save(tmp_path / NAME, grant=lambda: pytest.fail("unexpected request"))
    assert not list(tmp_path.iterdir())


def test_report_leftover(tmp_path, monkeypatch):
    def fail(handle, temporary):
        raise OSError("locked")

    monkeypatch.setattr(output, "_discard", fail)
    with pytest.raises(OSError) as error:
        save(tmp_path / NAME, grant=lambda: False)
    residual, = tmp_path.iterdir()
    assert residual.suffix == ".tmp" and str(residual) in str(error.value)
    save(tmp_path / NAME)
    assert residual.exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows handle sharing")
def test_pin_directory_and_temporary(tmp_path):
    folder = tmp_path / "样件"
    folder.mkdir()
    target = folder / NAME

    def grant():
        pending, = folder.iterdir()
        for entry in (pending, folder):
            with pytest.raises(OSError):
                entry.rename(tmp_path / "替换")
        return True

    assert save(target, grant=grant) == 3
    assert list(folder.iterdir()) == [target]


@pytest.mark.parametrize("replace_temp", [False, True])
def test_lost_publish_acknowledgement(tmp_path, monkeypatch, replace_temp):
    path = path_of(501, 2)
    target = tmp_path / NAME
    native_publish = output._publish
    attempts = []

    def lose_reply(handle, temporary, destination):
        attempts.append(destination)
        native_publish(handle, temporary, destination)
        if replace_temp:
            with temporary.open("xb") as stream:
                stream.write(b"other job")
        raise OSError("lost acknowledgement")

    monkeypatch.setattr(output, "_publish", lose_reply)
    with pytest.raises(OSError) as error:
        save(target, path)
    assert attempts == [target]
    assert target.is_file()
    assert "待核实" in str(error.value) and str(target) in str(error.value)
    if replace_temp:
        other, = [file for file in tmp_path.iterdir() if file != target]
        assert other.read_bytes() == b"other job"
    else:
        assert list(tmp_path.iterdir()) == [target]
    assert_complete_csv(target, path)
