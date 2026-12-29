"""Batched actor rendering and depth-aware query mode for thickness layers."""

from dataclasses import dataclass

import numpy as np

from .thickness_annotations import add_card, legend_card, paint_card, query_card


@dataclass
class _Layers:
    raw: object = None
    field: object = None
    raw_indices: object = None
    constant: float | None = None


class ThicknessViewport:
    def __init__(self, viewport, on_raw, on_face):
        self.viewport = viewport
        self.on_raw = on_raw
        self.on_face = on_face
        self._layers = {}
        self._query_target = None
        self._query_marker = None
        self._legend_target = None
        self._legend = None

    @staticmethod
    def _name(block, layer):
        return f"thickness_{layer}_{block}"

    def set_layers(self, block, *, raw_xyz=None, raw_normals=None, raw_indices=None, field_vertices=None, field_triangles=None,
                   field_values=None, raw_visible=True, field_visible=True):
        import pyvista as pv

        self.remove(block)
        layers = self._layers[block] = _Layers()
        try:
            if raw_xyz is not None and len(raw_xyz):
                cloud = pv.PolyData(raw_xyz)
                layers.raw_indices = np.arange(len(raw_xyz)) if raw_indices is None else raw_indices
                layers.raw = self.viewport.add_overlay(
                    self._name(block, "raw"), cloud, color="#ff6b35", point_size=10,
                    render_points_as_spheres=True, lighting=False,
                )
                if layers.raw is None:
                    raise RuntimeError("视口尚未就绪")
                if raw_normals is not None:
                    self._install_raw_visibility_mapper(layers.raw, cloud, raw_normals)
            if field_triangles is not None and len(field_triangles):
                mesh = pv.PolyData.from_regular_faces(field_vertices, field_triangles)
                mesh.point_data["thickness_um"] = field_values
                low, high = float(np.min(field_values)), float(np.max(field_values))
                if np.isclose(low, high, rtol=1e-12, atol=1e-12):
                    layers.constant = low
                layers.field = self.viewport.add_overlay(
                    self._name(block, "field"), mesh, scalars="thickness_um",
                    cmap="viridis", show_scalar_bar=False, lighting=False,
                )
                if layers.field is None:
                    raise RuntimeError("视口尚未就绪")
                # Field faces are aligned to their source STL face before reaching
                # this renderer; cull their back sides while retaining the depth bias.
                layers.field.GetProperty().BackfaceCullingOn()
                # The clipped field lies on the STL surface. Bias only its mapper in depth.
                layers.field.GetMapper().SetRelativeCoincidentTopologyPolygonOffsetParameters(0, -16)
            self.set_visibility(block, raw_visible, field_visible)
        except Exception:
            self.remove(block)
            raise

    @staticmethod
    def _install_raw_visibility_mapper(actor, cloud, raw_normals):
        from vtkmodules.util.numpy_support import numpy_to_vtk
        from vtkmodules.vtkRenderingOpenGL2 import vtkOpenGLPolyDataMapper

        normals = numpy_to_vtk(np.ascontiguousarray(raw_normals, dtype=np.float32), deep=True)
        normals.SetName("thickness_normal")
        cloud.GetPointData().AddArray(normals)
        mapper = vtkOpenGLPolyDataMapper()
        mapper.SetInputData(cloud)
        mapper.ScalarVisibilityOff()
        mapper.SetRelativeCoincidentTopologyPointOffsetParameter(-4)
        actor.SetMapper(mapper)
        mapper.MapDataArrayToVertexAttribute("thicknessNormalMC", "thickness_normal", 0, -1)
        shader = actor.GetShaderProperty()
        shader.AddVertexShaderReplacement(
            "//VTK::PositionVC::Dec", True,
            "//VTK::PositionVC::Dec\nin vec3 thicknessNormalMC;\n", False,
        )
        shader.AddVertexShaderReplacement(
            "//VTK::PositionVC::Impl", True,
            "//VTK::PositionVC::Impl\n"
            "mat4 rows = transpose(MCDCMatrix);\n"
            "vec3 dx = rows[0].xyz * gl_Position.w - rows[3].xyz * gl_Position.x;\n"
            "vec3 dy = rows[1].xyz * gl_Position.w - rows[3].xyz * gl_Position.y;\n"
            "if (dot(cross(dx, dy), thicknessNormalMC) <= 0.0) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);\n",
            False,
        )

    def set_visibility(self, block, raw_visible, field_visible):
        layers = self._layers.get(block)
        changed = False
        if layers is not None:
            for actor, shown in ((layers.raw, raw_visible), (layers.field, field_visible)):
                if actor is not None and bool(actor.GetVisibility()) != shown:
                    actor.SetVisibility(shown)
                    changed = True
        if changed:
            self.viewport.cancel_click_selection()
            if self._query_target == block:
                self._clear_query_marker()
            self._sync_legend()
            self.viewport.render()

    def remove(self, block):
        layers = self._layers.pop(block, None)
        if layers is not None:
            self._sync_legend()
            for layer in ("raw", "field"):
                self.viewport.remove_overlay(self._name(block, layer))
            self.viewport.render()
        if self._query_target == block:
            self._query_target = None
            self._clear_query_marker()

    def set_query_target(self, block):
        if self._query_target != block:
            self._query_target = block
            self.viewport.cancel_click_selection()
            self._clear_query_marker()

    def _clear_query_marker(self):
        if self._query_marker is not None:
            renderer, dot, caption, _ = self._query_marker
            renderer.RemoveActor(dot)
            renderer.RemoveViewProp(caption)
            self._query_marker = None
            self.viewport.render()

    def _show_query_marker(self, renderer, point, reading, title):
        if self._query_marker is None:
            import pyvista as pv
            from vtkmodules.vtkRenderingCore import vtkActor, vtkCoordinate, vtkPolyDataMapper

            mapper = vtkPolyDataMapper()
            mapper.SetInputData(pv.PolyData(np.zeros((1, 3))))
            mapper.SetRelativeCoincidentTopologyPointOffsetParameter(-12)
            dot = vtkActor()
            dot.SetMapper(mapper)
            dot.PickableOff()
            dot.UseBoundsOff()
            style = dot.GetProperty()
            style.SetPointSize(14)
            style.SetColor(1, .18, .24)
            style.SetRenderPointsAsSpheres(True)
            style.LightingOff()
            renderer.AddActor(dot)

            anchor = vtkCoordinate()
            anchor.SetCoordinateSystemToWorld()
            caption = add_card(renderer, anchor)
            caption.SetLayerNumber(1)
            self._query_marker = renderer, dot, caption, anchor
        _, dot, caption, anchor = self._query_marker
        dot.SetPosition(*point)
        anchor.SetValue(*point)
        scale = self.viewport.plotter.devicePixelRatioF()
        card = query_card(title, point, reading, scale)
        paint_card(caption, card)
        x, y, _ = self.viewport._display_of_world(renderer, point)
        left, bottom = renderer.GetOrigin()
        width, height = renderer.GetSize()
        gap = round(14 * scale)
        dx = gap if x + gap + card.width() <= left + width else -gap - card.width()
        dy = gap if y + gap + card.height() <= bottom + height else -gap - card.height()
        caption.GetPositionCoordinate().SetValue(dx, dy)
        self.viewport.render()

    def set_legend_target(self, block):
        self._legend_target = block
        self._sync_legend()

    def _sync_legend(self):
        plotter = self.viewport.plotter
        layers = self._layers.get(self._legend_target)
        actor = layers.field if layers is not None else None
        if actor is not None and not actor.GetVisibility():
            actor = None
        if plotter is None or (self._legend[0] if self._legend is not None else None) is actor:
            return
        renderer = plotter.renderer
        if self._legend is not None:
            renderer.RemoveViewProp(self._legend[1])
            self._legend = None
        if actor is not None:
            from vtkmodules.vtkRenderingCore import vtkCoordinate

            scale = plotter.devicePixelRatioF()
            background = renderer.GetBackground()
            if renderer.GetGradientBackground():
                background = tuple((base + top) / 2 for base, top in zip(background, renderer.GetBackground2()))
            image = legend_card(actor.GetMapper(), layers.constant, scale, background)
            anchor = vtkCoordinate()
            anchor.SetCoordinateSystemToNormalizedViewport()
            anchor.SetValue(1, .5)
            card = add_card(renderer, anchor)
            paint_card(card, image)
            card.GetPositionCoordinate().SetValue(-image.width() - round(16 * scale), -image.height() // 2)
            self._legend = actor, card
        self.viewport.render()

    def pick(self, position, renderer):
        block = self._query_target
        layers = self._layers.get(block)
        if layers is None:
            return False
        hit = self._pick_readout(block, layers, position, renderer)
        if hit is None:
            self._clear_query_marker()
            return False
        self._show_query_marker(renderer, *hit)
        return True

    def _pick_readout(self, block, layers, position, renderer):
        from vtkmodules.vtkRenderingCore import vtkCellPicker, vtkPointPicker

        prop = self.viewport._pick_scene_prop(position, renderer)
        if prop is None or not prop.GetVisibility():
            return None
        if prop == layers.raw:
            picker = vtkPointPicker()
            picker.SetTolerance(.012)
            picker.PickFromListOn()
            picker.AddPickList(layers.raw)
            picker.Pick(*position, 0, renderer)
            index = picker.GetPointId()
            if 0 <= index < len(layers.raw_indices):
                row = int(layers.raw_indices[index])
                return picker.GetPickPosition(), self.on_raw(block, row), f"实测点 #{row + 1}"
            return None

        model = self.viewport._models.get(block, {}).get("actor")
        if model is None or not model.GetVisibility() or prop not in (layers.field, model):
            return None
        picker = vtkCellPicker()
        picker.SetTolerance(.0005)
        picker.PickFromListOn()
        picker.AddPickList(model)
        if not picker.Pick(*position, 0, renderer):
            return None
        face = picker.GetCellId()
        if face < 0:
            return None
        point = picker.GetPickPosition()
        reading = self.on_face(block, face, point)
        return point, reading, f"{'插值' if reading is not None else '缺测'} · 面 #{face + 1}"

