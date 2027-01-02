"""Exact rational edge events used while cutting scan lines.

The rationals are formed from the binary64 inputs, so a recorded event can be
recomputed without depending on GEOS intersection rounding.
"""
from fractions import Fraction


def _f(value):
    return Fraction.from_float(float(value))


def _project_vertex_cached(transform, origin, axes, world):
    w = [_f(v) for v in world]
    t = transform
    camera = [sum((_f(t[i][j]) * w[j] for j in range(3)), _f(t[i][3])) for i in range(2)]
    shifted = [camera[i] - _f(origin[i]) for i in range(2)]
    return tuple(sum((shifted[i] * _f(axes[i][j]) for i in range(2)), Fraction(0))
                 for j in range(2))


def _project_vertex(chart, world):
    cache = getattr(chart, "_exact_vertex_cache", None)
    if cache is None:
        cache = {}
        chart._exact_vertex_cache = cache
    key = tuple(map(float, world))
    if key not in cache:
        cache[key] = _project_vertex_cached(
            tuple(tuple(float(x) for x in row) for row in chart.transform),
            tuple(map(float, chart.origin)),
            tuple(tuple(float(x) for x in row) for row in chart.axes), key)
        if len(cache) > 8192:
            cache.pop(next(iter(cache)))
    return cache[key]


