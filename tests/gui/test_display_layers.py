"""Regression checks for projection overlays and native model selection."""
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def app(monkeypatch):
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_defect_group_opacity_is_independent_persistent_and_not_pickable_at_zero(app):
    from PySide6.QtWidgets import QMainWindow
    from interaction.gui.viewport_adapter import ViewportAdapter

    class OverlayViewport:
        def __init__(self):
            self._overlays = {}
            self.plotter = object()

        def render(self):
            pass

        def add_overlay(self, name, _geometry, **style):
            actor = app_vtk.vtkActor()
            actor.GetProperty().SetOpacity(style.get("opacity", 1.0))
            if style.get("opacity", 1.0) <= 0:
                actor.PickableOff()
            self._overlays[name] = actor
            return actor

        def remove_overlay(self, name):
            self._overlays.pop(name, None)

    import vtk as app_vtk
    window = QMainWindow()
    from interaction.gui.panels.workbench_panels import LayerPanel
    panel = LayerPanel(window)
    adapter_view = OverlayViewport()
    adapter = ViewportAdapter(adapter_view)
    point_actor = app_vtk.vtkActor()
    contour_actor = app_vtk.vtkActor()
    adapter_view._overlays.update({"p": point_actor, "c": contour_actor})
    adapter._projection_kinds.update({"p": "point", "c": "contour"})
    seen = []
    panel.defect_opacity_changed.connect(lambda kind, alpha: (seen.append((kind, alpha)), adapter.set_projection_opacity(kind, alpha)))
    entries = [{"id": "p1", "kind": "point"}, {"id": "c1", "kind": "contour"}]
    panel.set_defect_annotations("1 命中", "1 有效", entries)
    point_slider = panel._defect_sliders["point"]
    contour_slider = panel._defect_sliders["contour"]
    point_slider.setValue(0)
    contour_slider.setValue(42)
    assert seen == [("point", 0.0), ("contour", 0.42)]
    assert not point_actor.GetPickable() and contour_actor.GetPickable()
    assert point_actor.GetProperty().GetOpacity() == pytest.approx(0)
    assert contour_actor.GetProperty().GetOpacity() == pytest.approx(0.42)
    point_slider.setValue(100)
    assert point_actor.GetPickable() and point_actor.GetProperty().GetOpacity() == pytest.approx(1)
    assert panel.defects.topLevelItem(0).isExpanded()
    point_slider.setValue(0)
    assert point_slider.value() == 0 and contour_slider.value() == 42

    # Replacing the projection removes the old tree controls but retains both values.
    panel.set_defect_annotations("1 命中", "1 有效", entries)
    assert panel._defect_sliders["point"].value() == 0
    assert panel._defect_sliders["contour"].value() == 42
    adapter_view._overlays.clear()

    # show_projection replaces actors; cached opacity must reach each fresh actor.
    adapter._projection_opacity["point"] = 0.31
    result = {"points": [{"annotation_id": "p1", "status": "hit", "workpiece_xyz_mm": [0, 0, 0]}],
              "contours": []}
    assert adapter.show_projection(result)
    first_name, first_actor = next(iter(adapter_view._overlays.items()))
    assert first_actor.GetProperty().GetOpacity() == pytest.approx(0.31)
    adapter.set_projection_opacity("point", 0)
    assert adapter.show_projection(result)
    replacement = adapter_view._overlays[first_name]
    assert replacement is not first_actor
    assert replacement.GetProperty().GetOpacity() == pytest.approx(0)
    assert not replacement.GetPickable()
    window.close()
    app.processEvents()


def test_model_selection_and_pca_overlay_use_separate_actors(app, monkeypatch):
    import pyvista as pv
    from PySide6.QtWidgets import QWidget
    from vtkmodules.vtkRenderingCore import vtkRenderer
    from vtkmodules.vtkRenderingOpenGL2 import vtkGenericOpenGLRenderWindow

    from interaction.gui.viewport_widget import ViewportWidget

    class Interactor(QWidget):
        def __init__(self, parent, *, auto_update):
            super().__init__(parent)
            self.render_window = vtkGenericOpenGLRenderWindow()
            self.renderer = vtkRenderer()
            self.render_window.AddRenderer(self.renderer)

        def add_mesh(self, mesh, **_kwargs):
            actor = pv.Actor(mapper=pv.DataSetMapper(dataset=mesh))
            self.renderer.AddActor(actor)
            return actor

        def remove_actor(self, actor, **_kwargs):
            self.renderer.RemoveActor(actor)

    monkeypatch.setitem(sys.modules, "pyvistaqt", SimpleNamespace(QtInteractor=Interactor))
    view = ViewportWidget()
    try:
        model = view.add_mesh(pv.Box(), source="model.stl", block="model")
        view.set_selected_model("model")
        outline = view._bbox_actor
        view.draw_pca_ball({
            "center": [0, 0, 0], "axes": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "values": [3, 2, 1],
        })
        plotter = view.plotter
        overlay = view._pca_renderer
        assert plotter.renderer.GetLayer() == 0
        assert plotter.renderer.HasViewProp(model) and plotter.renderer.HasViewProp(outline)
        assert overlay is not None and overlay.GetLayer() == 1
        assert len(view._pca_ball_actors) == 7
        assert all(overlay.HasViewProp(actor) for actor in view._pca_ball_actors)

        view.remove_pca_ball()
        assert not plotter.render_window.GetRenderers().IsItemPresent(overlay)
        assert plotter.renderer.HasViewProp(model) and plotter.renderer.HasViewProp(outline)
        view.set_selected_model(None)
        assert not plotter.renderer.HasViewProp(outline)
        assert plotter.renderer.HasViewProp(model)
    finally:
        view.close()
        app.processEvents()

