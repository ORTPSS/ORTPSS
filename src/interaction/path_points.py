"""Shared, page-aware traversal of accepted workpiece coordinates."""
from __future__ import annotations

from math import isfinite

from core.contracts.surface_path import PathBlock, PathSegment, SurfacePath

_LABELS = {"scan": "扫描", "turn": "换行"}


def iter_points(path: SurfacePath, start=0, stop=None):
    """Yield one-based point and block numbers, XYZ and arrival label for [start, stop)."""
    index = 0
    for number, block in enumerate(path.blocks, 1):
        if not isinstance(block, PathBlock) or not isinstance(block.segments, tuple) or not block.segments:
            raise ValueError("轨迹块缺少有效段。")
        size = len(block.segments) + 1
        limit = size if stop is None else min(size, stop - index)
        for offset in range(max(0, start - index), limit):
            point, label = block.start, "起点"
            if offset:
                segment = block.segments[offset - 1]
                if not isinstance(segment, PathSegment) or segment.kind not in _LABELS:
                    raise ValueError("轨迹段类型无效。")
                point, label = segment.end, _LABELS[segment.kind]
            if (not isinstance(point, tuple) or len(point) != 3
                    or any(type(value) not in (int, float) or not isfinite(value) for value in point)):
                raise ValueError("轨迹点须为三个有限数字。")
            yield index + offset + 1, number, point, label
        index += size
        if stop is not None and index >= stop:
            break
