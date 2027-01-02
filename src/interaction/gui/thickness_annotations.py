"""Paint the thickness annotations for the VTK viewport."""

from math import ceil, log10

import numpy as np
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QImage, QPainter, QPen


_QUERY_SIZE = (232, 144)
_LEGEND_WIDTH = 140
_LEGEND_BANDS = 8
_INK = "#f1f5fa"
_MUTED = "#a9b9c9"


def _canvas(width, height, scale):
    image = QImage(round(width * scale), round(height * scale), QImage.Format.Format_RGBA8888)
    image.setDevicePixelRatio(scale)
    image.fill(Qt.GlobalColor.transparent)
    return image


def _frame(painter, width, height, border):
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(QColor(border), 1))
    painter.setBrush(QColor(16, 24, 35, 238))
    painter.drawRoundedRect(QRect(1, 1, width - 2, height - 2), 5, 5)


def _text(painter, rect, text, size, *, color=_INK, fixed=False, bold=False,
          horizontal=Qt.AlignmentFlag.AlignLeft):
    font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont) if fixed else QFont()
    font.setBold(bold)
    font.setPixelSize(size)
    painter.setFont(font)
    while painter.fontMetrics().horizontalAdvance(text) > rect.width() and font.pixelSize() > 8:
        font.setPixelSize(font.pixelSize() - 1)
        painter.setFont(font)
    painter.setPen(QColor(color))
    painter.drawText(rect, horizontal | Qt.AlignmentFlag.AlignVCenter, text)


def query_card(title, point, reading, scale):
    width, height = _QUERY_SIZE
    image = _canvas(width, height, scale)
    painter = QPainter(image)
    _frame(painter, width, height, "#dd6c73")
    _text(painter, QRect(12, 5, 208, 22), title, 13, bold=True)
    _text(painter, QRect(12, 27, 46, 23), "膜厚", 11, color=_MUTED)
    _text(painter, QRect(59, 27, 161, 23), reading or "—", 15, fixed=True, bold=True,
          horizontal=Qt.AlignmentFlag.AlignRight)
    painter.fillRect(QRect(12, 54, 208, 1), QColor("#415061"))
    for i, (axis, value, color) in enumerate(zip("XYZ", point, ("#a83b48", "#2f7155", "#395fa3"))):
        y = 62 + 24 * i
        if i % 2 == 0:
            painter.fillRect(QRect(12, y - 1, 208, 21), QColor(118, 146, 174, 22))
        badge = QRect(14, y, 28, 19)
        painter.fillRect(badge, QColor(color))
        _text(painter, badge, axis, 12, bold=True, horizontal=Qt.AlignmentFlag.AlignHCenter)
        coordinate = f"{value:.4f}"
        _text(painter, QRect(51, y, 164, 19), "0.0000" if coordinate == "-0.0000" else coordinate,
              14, fixed=True, horizontal=Qt.AlignmentFlag.AlignRight)
    painter.end()
    return image


def _legend_values(low, high, constant):
    if constant is not None:
        decimals = max(2, ceil(-log10(abs(constant)))) if constant else 2
        return (constant,), (constant,), decimals
    scale_step = (high - low) / _LEGEND_BANDS
    decimals = max(2, ceil(-log10(scale_step)))
    ticks = np.linspace(high, low, _LEGEND_BANDS + 1)
    colors = np.linspace(high, low, _LEGEND_BANDS)
    return ticks, colors, decimals


def legend_card(mapper, constant, scale, background):
    ticks, colors, decimals = _legend_values(*mapper.GetScalarRange(), constant)
    width = _LEGEND_WIDTH
    height = 248 if constant is None else 72
    image = _canvas(width, height, scale)
    painter = QPainter(image)
    red, green, blue = background
    light = .2126 * red + .7152 * green + .0722 * blue > .5
    ink = "#233143" if light else _INK
    rule = QColor("#657486" if light else "#9baab9")
    _text(painter, QRect(13, 8, width - 26, 22), "膜厚 / μm", 13, color=ink, bold=True)
    top = 47
    band_height = 22 if constant is None else 14
    band = QRect(16, top, 21, band_height)
    lut = mapper.GetLookupTable()
    rgb = [0., 0., 0.]
    for i, value in enumerate(colors):
        band.moveTop(top + i * band_height)
        lut.GetColor(float(value), rgb)
        painter.fillRect(band, QColor.fromRgbF(*rgb))
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
    painter.setPen(QPen(rule, 1))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawRect(QRect(15, top - 1, 22, band_height * len(colors) + 1))
    for i, value in enumerate(ticks):
        y = top + i * band_height if constant is None else top + band_height // 2
        painter.drawLine(38, y, 43, y)
        _text(painter, QRect(49, y - 9, width - 64, 18), f"{value:.{decimals}f}", 12, color=ink, fixed=True,
              horizontal=Qt.AlignmentFlag.AlignRight)
        painter.setPen(rule)
    painter.end()
    return image


def add_card(renderer, anchor):
    from vtkmodules.vtkRenderingCore import vtkActor2D, vtkImageMapper

    mapper = vtkImageMapper()
    mapper.SetColorWindow(255)
    mapper.SetColorLevel(127.5)
    actor = vtkActor2D()
    actor.SetMapper(mapper)
    actor.PickableOff()
    actor.UseBoundsOff()
    actor.GetProperty().SetDisplayLocationToForeground()
    position = actor.GetPositionCoordinate()
    position.SetCoordinateSystemToDisplay()
    position.SetReferenceCoordinate(anchor)
    renderer.AddViewProp(actor)
    return actor


def paint_card(actor, image):
    from vtkmodules.util.numpy_support import numpy_to_vtk
    from vtkmodules.vtkCommonDataModel import vtkImageData

    width, height = image.width(), image.height()
    rgba = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(height, width, 4)
    buffer = numpy_to_vtk(np.ascontiguousarray(rgba[::-1]).reshape(-1, 4), deep=True)
    canvas = vtkImageData()
    canvas.SetDimensions(width, height, 1)
    canvas.GetPointData().SetScalars(buffer)
    actor.GetMapper().SetInputData(canvas)
