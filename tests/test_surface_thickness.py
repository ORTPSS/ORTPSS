import numpy as np
import pytest

from service.execution.one_shot_compute.surface_thickness import generate_field


def plane_mesh(ymax=100):
    # Two large triangles ensure coverage is clipped by the measurement strip,
    # not confused with the source mesh's face edges.
    vertices = np.array([[-20., -10, 0], [60, -10, 0], [60, ymax, 0], [-20, ymax, 0]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    return vertices, faces


def six_point_batch():
    return np.array([[0., 0, 0], [5, 0, 0], [10, 0, 0],
                     [10, 20, 0], [5, 20, 0], [0, 20, 0]]), np.array([100., 105, 110, 120, 115, 110])


def test_analytical_plane_field_is_limited_to_observed_strip():
    vertices, faces = plane_mesh()
    points, values = six_point_batch()
    field = generate_field(vertices, faces, points, values, step_mm=5, row_spacing_mm=20)
    sample = field.sample([2.5, 10, 0])
    assert sample.reason == "interpolated"
    assert sample.value_um == pytest.approx(107.5)
    assert field.sample([12, 10, 0]).reason == "uncovered"


def test_bad_reading_splits_only_its_pass_edges():
    vertices, faces = plane_mesh()
    points = np.array([[0., 0, 0], [5, 0, 0], [10, 0, 0], [15, 0, 0], [20, 0, 0],
                       [20, 20, 0], [15, 20, 0], [10, 20, 0], [5, 20, 0], [0, 20, 0]])
    values = np.full(10, 100.)
    values[7] = np.nan  # late/upstream row invalid at x=10
    field = generate_field(vertices, faces, points, values, step_mm=5, row_spacing_mm=20)
    assert field.sample([5, 10, 0]).value_um == pytest.approx(100)
    assert field.sample([10, 10, 0]).reason == "uncovered"
    assert field.sample([15, 10, 0]).value_um == pytest.approx(100)


def test_skipped_pass_leaves_unsampled_gap():
    vertices, faces = plane_mesh()
    points = np.array([[0., 0, 0], [5, 0, 0], [10, 0, 0],
                       [10, 20, 0], [5, 20, 0], [0, 20, 0],
                       [0, 60, 0], [5, 60, 0], [10, 60, 0],
                       [10, 80, 0], [5, 80, 0], [0, 80, 0]])
    values = np.full(len(points), 100.)
    field = generate_field(vertices, faces, points, values, step_mm=5, row_spacing_mm=20)
    assert field.sample([5, 10, 0]).value_um == pytest.approx(100)
    assert field.sample([5, 40, 0]).reason == "uncovered"
    assert field.sample([5, 70, 0]).value_um == pytest.approx(100)


def test_prescribed_diagonal_gives_120_at_cell_center():
    vertices, faces = plane_mesh()
    points = np.array([[0., 0, 0], [5, 0, 0], [10, 0, 0],
                       [10, 20, 0], [5, 20, 0], [0, 20, 0]])
    values = np.array([100., 100, 100, 140, 140, 100])
    field = generate_field(vertices, faces, points, values, step_mm=5, row_spacing_mm=20)
    assert field.sample([2.5, 10, 0]).value_um == pytest.approx(120)


def test_foldback_candidates_are_masked_as_ambiguous():
    vertices, faces = plane_mesh()
    points = np.array([[0., 0, 0], [5, 0, 0], [10, 0, 0],
                       [10, 20, 0], [5, 20, 0], [0, 20, 0],
                       [0, .5, 0], [5, .5, 0], [10, .5, 0]])
    values = np.array([100., 100, 100, 100, 100, 100, 140, 140, 140])
    lines = np.arange(2, 11)
    field = generate_field(vertices, faces, points, values, source_lines=lines, step_mm=5, row_spacing_mm=20)
    sample = field.sample([5, 10.25, 0])
    assert sample.value_um is None
    assert sample.reason == "ambiguous_coverage"
    assert sample.source_lines == tuple(range(2, 11))
    assert [(source.sweep_pair, source.source_lines) for source in sample.coverage_sources] == [
        ((1, 2), tuple(range(2, 8))), ((2, 3), tuple(range(5, 11))),
    ]
    assert any(all(text in note for text in ("扫线 1–2 · 文件行", "扫线 2–3 · 文件行"))
               for note in field.diagnostics if note.startswith("扫线覆盖歧义"))


def test_tilted_planar_grid_uses_face_aware_sampling():
    # z=.2x+.1y; triangulated surface is exact, as is the linear reading.
    vertices = np.array([[0., 0, 0], [10, 0, 2], [10, 20, 4], [0, 20, 2]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    points = np.array([[0., 0, 0], [5, 0, 1], [10, 0, 2],
                       [10, 20, 4], [5, 20, 3], [0, 20, 2]])
    values = 100 + points[:, 0] + .5 * points[:, 1]
    field = generate_field(vertices, faces, points, values, step_mm=5, row_spacing_mm=20)
    assert field.sample([2.5, 10, 1.5]).value_um == pytest.approx(107.5)


def test_cylindrical_patch_is_clipped_and_sampled_on_faceted_source_surface():
    # Axis along x. Mesh tessellation is finer than the 5 mm pass spacing and
    # the two measured angular rows are exact mesh rows.
    xs = np.arange(0., 10.01, 2.5)
    angles = np.linspace(0., .5, 5)
    vertices = np.array([[x, 10*np.cos(t), 10*np.sin(t)] for t in angles for x in xs])
    faces = []
    nx = len(xs)
    for j in range(len(angles)-1):
        for i in range(nx-1):
            a, b = j*nx+i, j*nx+i+1
            c, d = (j+1)*nx+i, (j+1)*nx+i+1
            faces.extend(([a,b,d],[a,d,c]))
    points = np.array([[x, 10*np.cos(t), 10*np.sin(t)]
                       for t in (0., .5) for x in ([0.,5.,10.] if t == 0 else [10.,5.,0.])])
    values = 100 + points[:, 0]
    field = generate_field(vertices, np.asarray(faces), points, values,
                           step_mm=5, row_spacing_mm=5, tolerance_mm=1e-8)
    # Query a known point on a source triangle, rather than the ideal cylinder.
    face = field.faces[0]
    q = field.vertices_mm[face].mean(axis=0)
    result = field.sample(q, int(field.source_face[0]))
    assert result.reason == "interpolated"
    assert np.isfinite(result.value_um)
    assert len(field.faces) > 0


def test_mesh_hole_is_not_filled_or_rendered():
    # Four independent quadrants leave a central square hole.
    coords = [(x,y) for y in (0.,5.,10.,15.,20.) for x in (0.,5.,10.,15.,20.)]
    vertices = np.array([[x,y,0.] for x,y in coords])
    index = {(x,y): y_index*5+x_index for y_index,y in enumerate((0.,5.,10.,15.,20.))
             for x_index,x in enumerate((0.,5.,10.,15.,20.))}
    faces=[]
    for y0,y1 in ((0.,5.),(15.,20.)):
        for x0,x1 in ((0.,5.),(15.,20.)):
            a,b,c,d=index[x0,y0],index[x1,y0],index[x1,y1],index[x0,y1]
            faces.extend(([a,b,c],[a,c,d]))
    # Add the two middle side strips, retaining only the center cell as a hole.
    for x0,x1 in ((0.,5.),(15.,20.)):
        a,b,c,d=index[x0,5.],index[x1,5.],index[x1,15.],index[x0,15.]
        faces.extend(([a,b,c],[a,c,d]))
    points=np.array([[0.,0,0],[5,0,0],[10,0,0],[15,0,0],[20,0,0],
                     [20,20,0],[15,20,0],[10,20,0],[5,20,0],[0,20,0]])
    values=np.full(len(points),100.)
    field=generate_field(vertices,np.asarray(faces),points,values,step_mm=5,row_spacing_mm=20)
    assert field.sample([10,10,0]).reason == "uncovered"
    # No render triangle may have positive-area interior in the removed square.
    for tri_ids in field.faces:
        tri=field.vertices_mm[tri_ids]
        center=tri.mean(axis=0)
        assert not (5 < center[0] < 15 and 5 < center[1] < 15)


def test_parallel_thin_skins_are_ambiguous_but_shared_edge_is_anchorable():
    vertices=np.array([[0.,0,0],[10,0,0],[0,10,0],
                       [0,0,.1],[10,0,.1],[0,10,.1]])
    faces=np.array([[0,1,2],[3,4,5]])
    field=generate_field(vertices,faces,[[2,3,.05]], [100.],
                         step_mm=5,row_spacing_mm=20,tolerance_mm=.1)
    assert field.anchors.reason[0] == "ambiguous_surface"
    # Two coplanar triangles sharing their indexed edge are one continuous skin.
    v2=np.array([[0.,0,0],[10,0,0],[10,10,0],[0,10,0]])
    f2=np.array([[0,1,2],[0,2,3]])
    from service.execution.one_shot_compute.thickness_anchors import locate_points
    anchor=locate_points(v2,f2,[[5,5,0]],tolerance_mm=0)
    assert anchor.reason[0] == "anchored"
    assert anchor.face_index[0] in (0,1)


def test_partial_edges_and_common_pass_remain_covered_on_a_fine_stl_grid():
    xs = np.arange(-5, 25, 2.5)
    ys = np.arange(-5, 50, 2.5)
    vertices = np.array([(x, y, 0) for y in ys for x in xs])
    columns = len(xs)
    faces = []
    for row in range(len(ys) - 1):
        for col in range(columns - 1):
            a = row * columns + col
            faces.extend(((a, a + 1, a + columns + 1), (a, a + columns + 1, a + columns)))
    faces = np.asarray(faces)
    shortened = np.array([(x, 0, 0) for x in (0, 5, 10, 15)] + [(x, 20, 0) for x in (12.5, 7.5, 2.5)])
    field = generate_field(vertices, faces, shortened, 100 + shortened[:, 0] + shortened[:, 1] / 2,
                           step_mm=5, row_spacing_mm=20)
    assert [field.sample([x, 10, 0]).value_um for x in (3, 6, 8, 11)] == pytest.approx([108, 111, 113, 116])
    assert field.sample([1, 10, 0]).value_um is None and field.sample([13, 10, 0]).value_um is None

    passes = np.array([(x, y, 0) for y, order in ((0, (0, 5, 10)), (20, (10, 5, 0)), (40, (0, 5, 10)))
                       for x in order])
    field = generate_field(vertices, faces, passes, np.repeat([100, 100, 140], 3), step_mm=5, row_spacing_mm=20)
    assert field.sample([2.5, 20, 0]).value_um == pytest.approx(100)
    assert field.sample([2.5, 19.99, 0]).value_um == pytest.approx(100)
    assert field.sample([2.5, 20.01, 0]).value_um == pytest.approx(100.02)
