from __future__ import annotations

import os
from dataclasses import dataclass
from workflow import WorkflowOptions


@dataclass(slots=True)
class Settings:
    workflow: WorkflowOptions | None = None
    match_threshold: float = 0.45
    ambiguity_margin: float = 0.04
    detector_threshold: float = 0.18
    rescue_detector_threshold: float = 0.10
    rescue_max_candidates: int = 80
    recognition_batch_size: int = 64

    min_face_px: int = 45
    max_yaw: float = 45.0
    max_pitch: float = 35.0
    max_roll: float = 35.0
    eye_ratio_min: float = 0.105
    blur_threshold: float = 45.0
    max_clipped_fraction: float = 0.55

    reject_closed_eyes: bool = True
    reject_blur: bool = True
    reject_pose: bool = True
    reject_small_face: bool = True
    reject_exposure: bool = False
    reject_head_clipping: bool = True
    head_top_margin_ratio: float = 0.18
    head_side_margin_ratio: float = 0.07
    chin_margin_ratio: float = 0.03

    # Дополнительная композиционная зона у реальной границы кадра.
    # Она масштабируется по доле кадра, занимаемой bbox лица: маленькому лицу
    # требуется больший относительный отступ, крупному портрету — меньший.
    edge_guard_base_ratio: float = 0.020
    edge_guard_min_ratio: float = 0.008
    edge_guard_max_ratio: float = 0.050
    edge_guard_reference_face_area: float = 0.015
    edge_guard_size_exponent: float = 0.50

    tile_enabled: bool = True
    tile_size: int = 2200
    tile_overlap: float = 0.18
    tile_trigger_px: int = 1800
    nms_iou_threshold: float = 0.35

    decode_workers: int = max(2, min(8, os.cpu_count() or 4))
    inference_workers: int = 2
    recursive: bool = True
    require_gpu: bool = True
    verbose_diagnostics: bool = True

    select_best_series: bool = False
    write_xmp_tags: bool = False
    xmp_mark_best: bool = False
    series_max_gap_seconds: float = 12.0
    series_max_filename_gap: int = 5

    reference_min_det_score: float = 0.45
    reference_consistency_warn: float = 0.55
    preference_path: str = ""
    preference_mode: str = "public"
    cache_max_mib: int = 512
    cache_days: int = 30
    search_depth: str = "standard"
    gpu_memory_safe_mode: bool = True
    gpu_memory_budget_gib: int = 8


class CancelledError(RuntimeError):
    pass
