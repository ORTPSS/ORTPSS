"""Non-blocking trajectory export dialogs. Only explicit button clicks commit changes."""

from PySide6.QtCore import QDir, Qt
from PySide6.QtWidgets import QFileSystemModel
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QDialog, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QTreeView, QVBoxLayout,
)


class Dialog(QDialog):
    def __init__(self, parent, title):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(560)
        self.layout_box = QVBoxLayout(self)
        self.buttons = QHBoxLayout()
        self.layout_box.addLayout(self.buttons)

    def add(self, widget):
        self.layout_box.insertWidget(self.layout_box.count() - 1, widget)
        return widget

    def label(self, text=""):
        label = self.add(QLabel())
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse |
                                      Qt.TextInteractionFlag.TextSelectableByKeyboard)
        label.setWordWrap(True)
        label.setText(text)
        return label

    def button(self, title, callback=None, default=False):
        button = QPushButton(title)
        button.setAutoDefault(False)
        button.setDefault(default)
        if callback is not None:
            button.clicked.connect(callback)
        self.buttons.addWidget(button)
        return button

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Enter, Qt.Key.Key_Return):
            if getattr(self, "unknown", False):
                event.accept()
                return
        super().keyPressEvent(event)


class DirectoryPicker(Dialog):
    def __init__(self, parent, start):
        super().__init__(parent, "选择现有本地目录")
        self.directory = self.add(QLineEdit())
        self.directory.setPlaceholderText("选择目录或粘贴绝对路径")
        model = QFileSystemModel(self)
        model.setReadOnly(True)
        model.setFilter(QDir.Filter.AllDirs | QDir.Filter.NoDotAndDotDot | QDir.Filter.Drives)
        model.setOption(QFileSystemModel.Option.DontUseCustomDirectoryIcons)
        model.setRootPath("")
        tree = self.add(QTreeView())
        tree.setModel(model)
        tree.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        tree.setDragDropMode(QAbstractItemView.DragDropMode.NoDragDrop)
        tree.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
        for column in range(1, model.columnCount()):
            tree.hideColumn(column)
        tree.header().setStretchLastSection(True)
        tree.selectionModel().currentChanged.connect(
            lambda index, _prev: self.directory.setText(model.filePath(index)) if index.isValid() else None
        )
        if start:
            tree.setCurrentIndex(model.index(start))
            self.directory.setText(start)
        self.status = self.label()
        self.choose = self.button("选择目录", self.accept)
        self.button("取消", self.reject, True)
        self.directory.setFocus()


class DirectorySettings(Dialog):
    def __init__(self, parent, preference):
        super().__init__(parent, "轨迹 CSV 默认目录")
        self.label(f"当前默认目录  {preference.value if preference.value is not None else '尚未设置'}")
        self.target = self.label()
        self.status = self.label(preference.error)
        self.browse = self.button("选择目录…")
        self.save = self.button("保存默认目录", self.accept)
        self.save.setEnabled(False)
        self.clear = self.button("清除默认目录", lambda: self.done(2))
        self.clear.setEnabled(preference.readable and (preference.value is not None or bool(preference.error)))
        self.button("取消", self.reject, True)
        self.browse.setFocus()


class ExportPrompt(Dialog):
    def __init__(self, parent, result, source, wid, eid, prefix, mode):
        super().__init__(parent, "导出轨迹点 CSV")
        self.unknown = result.scale_mm is None
        self.mode = mode
        self.label(f"工件 {source} · 轮廓 {result.annotation_id} · {len(result.path.blocks)} 块"
                   f" · {result.path.point_count} 点 · 工件坐标 (mm)")
        self.label(f"工件 ID  {wid}\n导出 ID  {eid}")
        self.question = self.label()
        self.prefix = self.add(QLineEdit(prefix))
        self.prefix.setAccessibleName("文件名前缀")
        self.prefix.setVisible(mode == "once")
        if mode == "once":
            self.question.setText("仅本次保存，不更改默认目录。文件名前缀")
            self.label(f"固定后缀  _{wid}_{eid}.csv")
        self.target = self.label()
        self.status = self.label()
        self.agree = self.add(QCheckBox("我同意本次按毫米导出"))
        self.agree.hide()
        if self.unknown:
            self.label("未确认工件单位，按场景毫米计算。文件单位将标为 mm")
            self.agree.show()
        self.remember = self.add(QCheckBox("同时设为默认目录"))
        self.remember.setVisible(mode == "first")
        self.choose = self.button("选择目录…")
        self.choose.setVisible(mode != "default")
        self.save = self.button("使用默认目录" if mode == "default" else "保存")
        self.save.setEnabled(False)
        self.once = self.button("本次另存为…")
        self.modify = self.button("修改默认目录…")
        self.once.setVisible(mode != "once")
        self.modify.setVisible(mode == "default")
        if mode != "default":
            self.button("返回", lambda: self.done(2))
        self.cancel = self.button("取消", self.reject, self.unknown)
        if self.unknown:
            self.cancel.setFocus()
        elif mode != "default":
            self.choose.setDefault(True)
            self.choose.setFocus()


class Progress(Dialog):
    def __init__(self, parent, total):
        super().__init__(parent, "导出轨迹点 CSV")
        self.status = self.label(f"正在导出 0 / {total}")
        self.cancel = self.button("取消导出")

    def reject(self):
        self.cancel.click()
