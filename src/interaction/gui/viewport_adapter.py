"""Connect model and projection controls to the native workbench viewport."""
from __future__ import annotations

from typing import Any


class ViewportAdapter:
    def __init__(self, viewport: Any) -> None:
        self.viewport = viewport
        self._projection_actors: dict[str, str] = {}
        self._projection_kinds: dict[str, str] = {}
        self._projection_opacity = {"point": 1.0, "contour": 1.0}

    def set_model_visible(self, block: str, visible: bool) -> None:
        """Forward live model visibility changes to the native viewport."""
        self.viewport.set_model_visible(block, visible)

    def show_projection(self, result: dict) -> bool:
        """Replace the current point and line overlays, retaining contour gaps."""
        import numpy as np
        import pyvista as pv

        self.clear_projection(render=False)
        if getattr(self.viewport, "plotter", None) is None:
            return False

        def add(annotation_id, kind, geometry, **style):
            name = f"surface_projection_{len(self._projection_actors)}"
            actor = self.viewport.add_overlay(name, geometry, opacity=self._projection_opacity[kind], **style)
            if actor is not None:
                self._projection_actors[name] = annotation_id
                self._projection_kinds[name] = kind

        try:
            for point in result["points"]:
                if point["status"] == "hit":
                    mesh = pv.PolyData(np.asarray(point["workpiece_xyz_mm"], dtype=float).reshape((-1, 3)))
                    add(point["annotation_id"], "point", mesh, color="tomato", render_points_as_spheres=True, point_size=11)
            for contour in result["contours"]:
                points, cells = [], []
                for ring in contour["rings"]:
                    for segment in ring["segments"]:
                        if segment["status"] != "valid":
                            continue
                        xyz = [point["workpiece_xyz_mm"] for point in segment["samples"]]
                        if len(xyz) >= 2:
                            cells.extend([len(xyz), *range(len(points), len(points) + len(xyz))])
                            points.extend(xyz)
                if cells:
                    geometry = pv.PolyData(np.asarray(points, dtype=float))
                    geometry.lines = np.asarray(cells, dtype=np.int64)
                    add(contour["annotation_id"], "contour", geometry, color="gold", line_width=4)
        except (KeyError, TypeError, RuntimeError, ValueError):
            self.clear_projection()
            return False
        self.viewport.render()
        return True

    def clear_projection(self, *, render=True) -> None:
        if not self._projection_actors:
            return
        for name in self._projection_actors:
            self.viewport.remove_overlay(name)
        self._projection_actors.clear()
        self._projection_kinds.clear()
        if render:
            self.viewport.render()

    def projection_annotation(self, actor_name: str) -> str | None:
        return self._projection_actors.get(actor_name)

    def projection_opacity(self, kind: str) -> float | None:
        return self._projection_opacity.get(kind)

    def set_projection_opacity(self, kind: str, opacity: float) -> None:
        opacity = max(0.0, min(1.0, float(opacity)))
        self._projection_opacity[kind] = opacity
        for name, actor in getattr(self.viewport, "_overlays", {}).items():
            if self._projection_kinds.get(name) == kind:
                actor.GetProperty().SetOpacity(opacity)
                if opacity == 0:
                    actor.PickableOff()
                else:
                    actor.PickableOn()
        self.viewport.render()

    def focus(self, entity_id: str) -> bool:
        return self.viewport.focus_model(entity_id)

    def fit(self) -> None:
        self.viewport.reset_camera()

    def reset_camera(self) -> None:
        if self.viewport.plotter is not None:
            self.viewport.plotter.view_isometric()

