import hashlib

import pytest

from src.service.execution.one_shot_compute.thickness_input import (
    ThicknessInputError, read_thickness_csv,
)


def test_order_units_digest_and_physical_lines(tmp_path):
    path = tmp_path / "measure.csv"
    data = b"\xef\xbb\xbfx,y,z,thickness\r\n1,2,3,1000\r\n4,5,6,-1\r\n7,8,9,no\r\n"
    path.write_bytes(data)
    batch = read_thickness_csv(path, coordinate_unit="cm", thickness_unit="nm")
    assert batch.digest == hashlib.sha256(data).hexdigest()
    assert [(r.line, r.ordinal) for r in batch.rows] == [(2, 1), (3, 2), (4, 3)]
    assert batch.rows[0].xyz_mm == (10, 20, 30)
    assert batch.rows[0].thickness_um == 1
    assert batch.rows[1].xyz == (4, 5, 6) and batch.rows[1].thickness is None
    assert "negative thickness" in batch.rows[1].issues
    assert batch.rows[2].xyz == (7, 8, 9)


def test_mapping_distinct_and_limit(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("A,B,C,D\n1,2,3,4\n", encoding="utf-8")
    b = read_thickness_csv(p, mapping={"x":"A", "y":"B", "z":"C", "thickness":"D"})
    assert b.rows[0].thickness_um == 4
    with pytest.raises(ThicknessInputError):
        read_thickness_csv(p, mapping={"x":"A", "y":"A", "z":"C", "thickness":"D"})
    with pytest.raises(ThicknessInputError):
        read_thickness_csv(p, max_bytes=2)
