"""Read-only destination checks and streaming, create-only path export."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import csv
import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import re
import stat
import time
from uuid import uuid4

from core.contracts.surface_path import PathBlock, SurfacePath
from interaction.path_points import iter_points

_HEADER = "点 ID,序号,路径块,X,Y,Z,坐标系,单位,段类型,工件 ID,导出 ID".split(",")
_DEVICE = re.compile(r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[0-9¹²³]", re.I)
_OTHER_ID = re.compile(r"_[WE][0-9a-f]{32,64}$", re.I)


class ExportCancelled(Exception):
    """The owner cancelled or denied the final publish request."""


@dataclass(frozen=True)
class CheckedTarget:
    target: Path
    identity: tuple[int, int]


def workpiece_id(source_sha256: str) -> str:
    if type(source_sha256) is not str or not re.fullmatch("[0-9a-f]{64}", source_sha256):
        raise ValueError("无法确认当前 STL 来源，请核对工件并重新导入、生成轨迹。")
    return "W" + source_sha256


def new_export_id() -> str:
    return "E" + uuid4().hex


def default_prefix(source: str) -> str:
    stem = re.split(r"[/\\]", source)[-1].rsplit(".", 1)[0]
    name = "".join(c if c.isalpha() or c.isdecimal() or c in "-_" else "_" for c in stem[:32])
    return "轨迹点_" + (name or "工件")


def _units(value: str) -> int:
    return len(value.encode("utf-16-le")) // 2 if os.name == "nt" else len(os.fsencode(value))


def filename(prefix: str, workpiece_id: str, export_id: str) -> str:
    if not (re.fullmatch("W[0-9a-f]{64}", workpiece_id) and re.fullmatch("E[0-9a-f]{32}", export_id)):
        raise ValueError("请重新确认工件和导出编号。")
    suffix = f"_{workpiece_id}_{export_id}.csv"
    if prefix.endswith(suffix):
        prefix = prefix[:-len(suffix)]
    elif prefix.lower().endswith(".csv"):
        prefix = prefix[:-4]
    if (not prefix or prefix.endswith(" ") or _DEVICE.fullmatch(prefix) or _OTHER_ID.search(prefix)
            or re.search(r'[.<>:"/\\|?*\x00-\x1f]', prefix)):
        raise ValueError("请填写有效文件名前缀，去掉扩展名、路径及其他编号。")
    if _units(prefix + suffix) > 255:
        raise ValueError("文件名过长，请缩短前缀。")
    return prefix + suffix


def _local_path(directory: Path):
    if (not directory.is_absolute() or ".." in directory.parts
            or re.search(r"%[^%]+%|\$\{[^}]+\}|\$\w+", str(directory))):
        raise ValueError("请选择已有的本地绝对目录。")
    if os.name == "nt":
        if not re.fullmatch("[A-Za-z]:", directory.drive) or _kernel.GetDriveTypeW(directory.anchor) not in (2, 3, 6):
            raise ValueError("请选择本地磁盘目录。")
        for part in directory.parts[1:]:
            if (part.endswith((" ", ".")) or _DEVICE.fullmatch(part.split(".")[0].rstrip())
                    or re.search(r'[<>:"|?*\x00-\x1f]', part) or _units(part) > 255):
                raise ValueError("目录名称无效，请改选普通目录。")


def _identity(info):
    if not info.st_ino:
        raise OSError("无法确认文件系统标识，请更换目录。")
    return info.st_dev, info.st_ino


@contextmanager
def _directory(directory: Path):
    """Pin each Windows ancestor against rename before inspecting its child."""
    _local_path(directory)
    with ExitStack() as stack:
        folder = None
        for part in (*reversed(directory.parents), directory):
            if os.name == "nt":
                stack.enter_context(_handle(part, directory=True))
            info = part.lstat()
            if not stat.S_ISDIR(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise ValueError("请选择普通目录，路径中不能有链接或重解析点。")
            if os.name != "nt":
                folder = os.open(part.name or part.anchor, os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=folder)
                stack.callback(os.close, folder)
                if not os.path.samestat(info, os.fstat(folder)):
                    raise OSError("目录已变化，请重新选择。")
        yield folder, _identity(info)


def check_directory(directory: Path) -> None:
    with _directory(Path(directory)):
        pass


def check_target(target: Path) -> CheckedTarget:
    target = Path(target)
    if _units(str(target)) >= (32767 if os.name == "nt" else 4096) or _units(target.name) > 255:
        raise ValueError("路径过长，请缩短前缀或更换目录。")
    parts = target.name.removesuffix(".csv").rsplit("_", 2)
    if len(parts) != 3 or filename(*parts) != target.name:
        raise ValueError("请核对目标文件名。")
    with _directory(target.parent) as (_, identity):
        try:
            target.lstat()
        except FileNotFoundError:
            return CheckedTarget(target, identity)
        raise FileExistsError("目标已存在，请重新发起导出。")


if os.name == "nt":
    import _winapi
    import msvcrt
    from ctypes import wintypes

    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel.CreateFileW.restype = wintypes.HANDLE
    _kernel.CreateFileW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                    wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    _kernel.SetFileInformationByHandle.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    _kernel.GetFinalPathNameByHandleW.argtypes = (wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD)
    _kernel.GetFinalPathNameByHandleW.restype = wintypes.DWORD
    _kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    _kernel.GetDriveTypeW.argtypes = (wintypes.LPCWSTR,)

    @contextmanager
    def _handle(path, *, directory=False):
        # No FILE_SHARE_DELETE. Keep the temporary object's DELETE right on a
        # private handle, even after the duplicated text stream has closed.
        access = 0x80 if directory else 0x40000000 | 0x10000
        flags = 0x00200000 | (0x02000000 if directory else 0x80)
        handle = _kernel.CreateFileW(str(path), access, 3 if directory else 0, None,
                                     3 if directory else 1, flags, None)
        if handle == wintypes.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            yield handle
        finally:
            _kernel.CloseHandle(handle)

    def _set_info(handle, kind, data):
        if not _kernel.SetFileInformationByHandle(handle, kind, ctypes.byref(data), ctypes.sizeof(data)):
            raise ctypes.WinError(ctypes.get_last_error())

    def _publish(handle, temporary, target):
        # FILE_RENAME_INFO, ReplaceIfExists = FALSE, absolute destination.
        encoded = str(target).encode("utf-16-le")

        class RenameInfo(ctypes.Structure):
            _fields_ = [("replace", wintypes.DWORD), ("root", wintypes.HANDLE),
                        ("length", wintypes.DWORD), ("name", wintypes.WCHAR * (len(encoded) // 2 + 1))]

        data = RenameInfo()
        data.length = len(encoded)
        data.name = str(target)
        _set_info(handle, 3, data)

    def _verify(handle, temporary):
        # The exclusive handle follows renames. Check its current name while
        # sharing still forbids external rename or replacement.
        buffer = ctypes.create_unicode_buffer(32768)
        size = _kernel.GetFinalPathNameByHandleW(handle, buffer, len(buffer), 0)
        if not size or size >= len(buffer) or Path(buffer.value).name != temporary.name:
            raise OSError("无法确认句柄仍指向本次临时文件。")

    def _discard(handle, temporary):
        _set_info(handle, 4, wintypes.BOOL(True))

    @contextmanager
    def _temporary(folder, temporary):
        with _handle(temporary) as handle:
            yield handle

    def _stream(handle):
        duplicate = _winapi.DuplicateHandle(-1, handle, -1, 0, False, _winapi.DUPLICATE_SAME_ACCESS)
        try:
            fd = msvcrt.open_osfhandle(duplicate, os.O_WRONLY | os.O_BINARY)
        except BaseException:
            _kernel.CloseHandle(duplicate)
            raise
        return os.fdopen(fd, "w", encoding="utf-8-sig", newline="")

else:
    @contextmanager
    def _temporary(folder, temporary):
        fd = os.open(temporary.name, os.O_EXCL | os.O_CREAT | os.O_WRONLY, 0o600, dir_fd=folder)
        try:
            yield folder, fd
        finally:
            os.close(fd)

    def _stream(handle):
        return os.fdopen(os.dup(handle[1]), "w", encoding="utf-8-sig", newline="")

    def _verify(handle, temporary):
        folder, fd = handle
        if not os.path.samestat(os.fstat(fd), os.stat(temporary.name, dir_fd=folder, follow_symlinks=False)):
            raise OSError("临时文件已变化。")

    def _publish(handle, temporary, target):
        _verify(handle, temporary)
        folder, _ = handle
        rename = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
        if rename is None:
            raise OSError("当前平台无法保证无覆盖发布。")
        if rename(folder, os.fsencode(temporary.name), folder, os.fsencode(target.name), 1):
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code))

    def _discard(handle, temporary):
        _verify(handle, temporary)
        os.unlink(temporary.name, dir_fd=handle[0])


def _checkpoint(cancelled):
    if cancelled():
        raise ExportCancelled("已取消导出。")


def _write_rows(stream, path, source_id, export_id, cancelled, progress):
    if (not isinstance(path, SurfacePath) or type(path.rows) is not int or not 1 <= path.rows <= 4096
            or type(path.point_count) is not int or not 2 <= path.point_count <= 100000
            or not isinstance(path.blocks, tuple) or not 1 <= len(path.blocks) <= 8192):
        raise ValueError("轨迹为空或超过规划限制。")
    if any(not isinstance(block, PathBlock) or not isinstance(block.segments, tuple) for block in path.blocks):
        raise ValueError("轨迹块结构无效。")
    if sum(1 + len(block.segments) for block in path.blocks) != path.point_count:
        raise ValueError("轨迹点数与分块不符。")
    writer = csv.writer(stream, lineterminator="\r\n")
    if writer.writerow(_HEADER) != len(",".join(_HEADER)) + 2:
        raise OSError("表头写入不完整。")
    count = 0
    last = time.monotonic()
    for count, number, xyz, label in iter_points(path):
        if count % 256 == 0:
            _checkpoint(cancelled)
            now = time.monotonic()
            if now - last >= 0.1:
                progress(count)
                last = now
        row = (f"P{count}", count, number, *(repr(float(v)) for v in xyz), "workpiece", "mm",
               label, source_id, export_id)
        if writer.writerow(row) != sum(len(str(field)) for field in row) + len(row) + 1:
            raise OSError("临时文件写入不完整。")
    if count != path.point_count:
        raise ValueError("轨迹记录写入不完整。")
    return count


def write_csv(path: SurfacePath, workpiece_id: str, export_id: str, checked: CheckedTarget,
              cancelled, progress, authorize_publish) -> int:
    """Call only after initial GUI approval. The final grant follows stream close."""
    target = checked.target
    if filename(target.name, workpiece_id, export_id) != target.name:
        raise ValueError("文件名与已确认的编号不符。")
    stage = "核对目录"
    temporary = target.with_name(f".ortpss-{uuid4().hex}.tmp")
    try:
        _checkpoint(cancelled)
        with _directory(target.parent) as (folder, identity):
            if identity != checked.identity:
                raise OSError("目录已变化。")
            stage = "创建临时文件"
            _checkpoint(cancelled)
            with _temporary(folder, temporary) as handle:
                publication_started = False
                try:
                    stage = "写入轨迹点"
                    _checkpoint(cancelled)
                    with _stream(handle) as stream:
                        count = _write_rows(stream, path, workpiece_id, export_id, cancelled, progress)
                        _checkpoint(cancelled)
                        stage = "刷新"
                        stream.flush()
                        _checkpoint(cancelled)
                        stage = "同步"
                        os.fsync(stream.fileno())
                        stage = "关闭文件"
                        _checkpoint(cancelled)
                    _checkpoint(cancelled)
                    stage = "发布授权"
                    if not authorize_publish():
                        raise ExportCancelled("已取消导出。")
                    stage = "发布"
                    if _identity(target.parent.lstat()) != identity:
                        raise OSError("目录已变化。")
                    publication_started = True
                    _publish(handle, temporary, target)
                    return count
                except BaseException as error:
                    if publication_started:
                        # A lost acknowledgement may leave the same handle bound
                        # to the completed CSV. Never dispose of it in that case.
                        try:
                            _verify(handle, temporary)
                        except Exception as uncertain:
                            raise OSError(
                                f"发布结果待核实，请检查目标 {target} 和临时路径 {temporary}。"
                                f"{error}（{uncertain}）"
                            ) from error
                    try:
                        _discard(handle, temporary)
                    except Exception as cleanup:
                        raise OSError(f"{stage}异常（{error}），请检查目标和临时文件 {temporary}：{cleanup}") from cleanup
                    raise
    except FileExistsError as exc:
        raise FileExistsError(f"{stage}冲突，请重新发起导出。") from exc
    except OSError as exc:
        raise OSError(f"{stage}失败，请检查目标和目录后再操作。{exc}") from exc
    except (ValueError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f"{stage}失败，请核对轨迹。{exc}") from exc
