"""User-local trajectory directory. QSettings shares unflushed values across windows."""

from dataclasses import dataclass

from PySide6.QtCore import QSettings


KEY = "export/pathCsv/defaultDirectoryV1"
_UNCONFIRMED = "默认目录保存未确认，设置可能稍后生效。请重新选择并保存，或重启后核对。"


@dataclass(frozen=True)
class Preference:
    value: object = None
    error: str = ""
    readable: bool = True


class DirectoryPreferences:
    _uncertain = set()

    def __init__(self, factory):
        self.factory = factory

    def _settings(self):
        settings = self.factory()
        settings.setFallbacksEnabled(False)
        return settings

    @staticmethod
    def _sync(settings):
        settings.sync()
        if settings.status() != QSettings.Status.NoError:
            raise OSError("设置同步失败")

    def read(self):
        try:
            settings = self._settings()
            self._sync(settings)
            present = settings.contains(KEY)
            value = settings.value(KEY) if present else None
            if settings.status() != QSettings.Status.NoError:
                raise OSError()
            if settings.fileName() in self._uncertain:
                return Preference(value, _UNCONFIRMED)
            if present and (not isinstance(value, str) or not value):
                return Preference(value, "设置值无效，请重新选择目录。")
            return Preference(value)
        except Exception:
            return Preference(None, "无法读取默认目录，请检查设置权限。", False)

    def save(self, baseline, directory):
        current = self.read()
        if not current.readable:
            return current.error
        if current != baseline:
            return "其他窗口已更改默认目录，请核对后重选。"
        try:
            settings = self._settings()
            storage = settings.fileName()
        except Exception:
            return "无法打开设置，请检查设置权限。"
        self._uncertain.add(storage)
        try:
            if directory is None:
                settings.remove(KEY)
            else:
                settings.setValue(KEY, directory)
            self._sync(settings)
            check = self._settings()
            self._sync(check)
            if check.contains(KEY) != (directory is not None) or check.value(KEY) != directory:
                return _UNCONFIRMED
            if check.status() != QSettings.Status.NoError:
                return _UNCONFIRMED
        except Exception:
            return _UNCONFIRMED
        self._uncertain.discard(storage)
        return ""
