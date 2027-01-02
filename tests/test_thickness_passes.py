import math

from src.service.execution.one_shot_compute.thickness_passes import detect_passes


def test_two_snake_passes_and_bad_coordinate_break():
    xyz = [(0,0,0),(5,0,0),(10,0,0),(10,20,0),(10,20,0),(5,20,0),(0,20,0)]
    passes, notes = detect_passes(xyz, 5, 20)
    assert passes[0] == (0,1,2) and passes[1][0] == 3 and passes[1][-1] == 6

    passes, notes = detect_passes([(0,0,0),(5,0,0),None,(15,0,0),(20,0,0),(25,0,0)], 5, 20)
    assert (0,1) not in passes
    assert None in passes


def test_rotation_covariance_and_cancellation():
    points = [(0,0,0),(5,0,0),(10,0,0),(10,20,0),(10,20,0),(5,20,0),(0,20,0)]
    rotated = [(-z,y,x) for x,y,z in points]
    a, _ = detect_passes(points, 5, 20)
    b, _ = detect_passes(rotated, 5, 20)
    assert a == b
