"""Task-local inputs and immutable outputs for defect surface planning."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
from math import isfinite
from typing import Any

SURFACE_PATH_ACTION = "plan.surface_defect"
SURFACE_PATH_ALGORITHM = "surface-path-v2"
SOURCE_PROJECTION_ALGORITHM = "surface-projection-v1"
MAX_INPUT_BYTES = 8 * 1024 * 1024


def input_digest(snapshot: dict, *, content_only: bool = False) -> str:
    data = {key: value for key, value in snapshot.items() if key != "projection_request"} if content_only else snapshot
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":"),
                         sort_keys=True, allow_nan=False).encode("utf-8")
    if len(encoded) > MAX_INPUT_BYTES:
        raise ValueError("规划输入超过 8 MiB，请拆分标注。")
    return sha256(encoded).hexdigest()


def projection_snapshot(scene, contour, signature, request_id, projection_algorithm=SOURCE_PROJECTION_ALGORITHM):
    """Capture the selected original ring and its correlated face anchors."""
    key = contour["annotation_id"]
    annotation = next((item for item in scene["annotations"] if item["id"] == key), None)
    if annotation is None or contour.get("status") != "valid_closed":
        raise ValueError("选中轮廓有缺段或未闭合，请修正标注后重新贴面。")
    source = {ring["id"]: ring for ring in annotation["rings"]}
    hits = {ring["ring_id"]: ring for ring in contour["rings"]}
    if source.keys() != hits.keys():
        raise ValueError("轮廓环标识与贴面结果不一致。")
    rings = []
    for ring_id, ring in source.items():
        result = hits[ring_id]
        if (result["status"] != "valid_closed" or ring["role"] != result["role"]
                or any(segment["status"] != "valid" for segment in result["segments"])
                or any(point["status"] != "hit" for point in result["points"])):
            raise ValueError(f"环 {ring_id} 存在无效投影段，请查看贴面详情。")
        rings.append({
            "id": ring_id, "role": ring["role"], "pixels": ring["pixels"], "status": result["status"],
            "intervals": [[segment["edge_index"], segment["t_start"], segment["t_end"]]
                          for segment in result["segments"]],
            "anchors": [[point["edge_index"], point["t"], point["face_id"], *point["workpiece_xyz_mm"]]
                        for point in result["points"]],
        })
    return {
        "camera": scene["camera"], "image_size": [scene["image"]["width"], scene["image"]["height"]],
        "length_unit": scene["mesh"]["length_unit"], "rings": rings,
        "annotation_id": key, "projection_request": request_id, "scene_signature": signature,
        "projection_algorithm": projection_algorithm, "algorithm": SURFACE_PATH_ALGORITHM,
    }


class PathBoundaryError(ValueError):
    def __init__(self, message, ring, edge=None, start=0., end=1.):
        super().__init__(message)
        self.location = {"ring": ring, "edge": edge, "start": start, "end": end}


@dataclass(frozen=True)
class PathParameters:
    row_mm: float
    step_mm: float
    margin_mm: float
    angle_deg: float = 0.

    def __post_init__(self):
        values = (self.row_mm, self.step_mm, self.margin_mm, self.angle_deg)
        if any(type(value) not in (int, float) or not isfinite(value) for value in values):
            raise ValueError("轨迹参数必须是有限数字。")
        if self.row_mm <= 0 or self.step_mm <= 0 or self.margin_mm < 0:
            raise ValueError("行距、点距须为正，内缩量不得为负。")


@dataclass(frozen=True)
class PathSegment:
    end: tuple[float, float, float]
    face_id: int
    start_weights: tuple[float, float, float]
    end_weights: tuple[float, float, float]
    kind: str


@dataclass(frozen=True)
class PathBlock:
    start: tuple[float, float, float]
    segments: tuple[PathSegment, ...]


@dataclass(frozen=True)
class SurfacePath:
    blocks: tuple[PathBlock, ...]
    rows: int
    point_count: int
    length_mm: float
    max_step_mm: float
    boundary_allowance_mm: float
    clipped_components: int = 0


@dataclass(frozen=True)
class SurfacePathUpdated:
    request_id: str
    task_id: str
    project_id: str | None
    ui_generation: int
    block: str
    mesh_revision: int
    workpiece_frame_id: str
    block_instance: int
    mesh_instance: int
    scale_mm: float | None
    snapshot_digest: str
    content_digest: str
    annotation_id: str
    params: PathParameters
    path: SurfacePath
    reservation: Any = field(default=None, compare=False, repr=False)
