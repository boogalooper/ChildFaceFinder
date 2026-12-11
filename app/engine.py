from __future__ import annotations

import copy
import gc
from stage_progress import track
import csv
import math
import os
import re
import threading
from time import perf_counter
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np

from image_loader import cleanup_stale_temp_dirs, decode_image, make_system_temp_dir
from candidate_files import iter_candidate_files
from model_setup import INSIGHTFACE_ROOT, MODEL_NAME, MODEL_DIR, ensure_antelopev2
from analysis_cache import AnalysisCache, cache_path, file_stamp, pixel_hash, signature
from metadata_writer import XmpMetadataWriter
from runtime_safety import atomic_path, guarded_run
from workflow import WorkflowOptions
from file_output import export_people
from identity_catalog import assign_identities, recognition_issues, unique_photo_matches, resolve_reference_conflicts
from identity_refinement import refine_reference_matches, missing_face_candidates
from preference_model import PreferenceModel, PreferenceError
from preference_path import resolve_personal_path
from search_profiles import SEARCH_MODES, search_limits, search_candidate_slack
from gpu_memory import GpuBudget, GpuExecutionError, is_cuda_error, is_memory_error
from series_selector import BestFrameCandidate, select_best_series_frames

cv2.setNumThreads(1)

RIGHT_EYE_106 = slice(33, 43)
LEFT_EYE_106 = slice(87, 97)
LEADING_REFERENCE_NUMBER = re.compile(r"^\s*\d+\s+(.+?)\s*$")
LEADING_REFERENCE_LETTER = re.compile(r"^\s*[A-Z]\s+(.+?)\s*$")


# Headers also identify our own obsolete companion reports before removal.
CSV_BEST_HEADER = [
    "Идентификатор цели", "номер фото с этой целью", "Исходный файл",
    "Серия", "Кадров в серии", "Best score", "Cosine distance",
    "Резкость лица", "Открытость глаз", "Pose score", "Источник", "Оценка модели дублей",
]
CSV_UNCONFIRMED_HEADER = ['Идентификатор цели', 'Статус', 'Номер фото', 'Исходный файл', 'Лицо (x1,y1,x2,y2)']
CSV_REJECTED_HEADER = ["Идентификатор цели", "номер фото", "Исходный файл", "Причина", "Cosine distance", "Источник"]
CSV_REVIEW_HEADER = ["номер фото", "Исходный файл", "Лучший кандидат", "Distance", "Второй кандидат", "Distance 2", "Причина", "Источник", "Лицо (x1,y1,x2,y2)", "Статус"]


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


@dataclass(slots=True)
class FaceCandidate:
    bbox: tuple[int, int, int, int]
    raw_bbox: tuple[float, float, float, float]
    kps: np.ndarray
    det_score: float
    source: str = "full"


@dataclass(slots=True)
class FaceRecord:
    embedding: np.ndarray
    bbox: tuple[int, int, int, int]
    raw_bbox: tuple[float, float, float, float]
    det_score: float
    quality_reasons: list[str] = field(default_factory=list)
    blur_score: float | None = None
    eye_left: float | None = None
    eye_right: float | None = None
    pose: tuple[float, float, float] | None = None
    source: str = "full"
    preference_score: float | None = None
    analysis_skipped: bool = False  # geometry retained; no embedding/quality inference


@dataclass(slots=True)
class ImageAnalysis:
    path: Path
    faces: list[FaceRecord]
    error: str | None = None
    full_detected: int = 0
    tile_detected: int = 0
    tiles_used: int = 0
    image_size: tuple[int, int] | None = None
    cacheable: bool = True
    source_stamp: str | None = None  # runtime only, not serialized


@dataclass(slots=True)
class ReferenceSet:
    person_ids: list[str]
    matrix: np.ndarray
    ref_person_indices: np.ndarray
    file_count: int


@dataclass(slots=True)
class RunSummary:
    reference_ids: int
    reference_files: int
    photo_count: int
    matched_pairs: int
    rejected_pairs: int
    review_rows: int
    output_csv: Path | None
    rejected_csv: Path | None
    review_csv: Path | None
    best_csv: Path | None = None
    best_series_count: int = 0
    xmp_written: int = 0
    xmp_unchanged: int = 0
    xmp_failed: int = 0
    xmp_enabled: bool = False
    detected_faces: int = 0
    identified_faces: int = 0
    unidentified_faces: int = 0
    found_people: int = 0
    review_photos: int = 0
    file_copies: int = 0
    completed_photos: int = 0
    no_match_photos: int = 0
    quality_excluded_photos: int = 0
    unreadable_photos: int = 0
    metadata_blocked: int = 0
    transfer_errors: int = 0
    file_moves: int = 0
    file_errors: int = 0
    destination: Path | None = None
    transfer_journal: Path | None = None
    discovery_status: bool = False
    rare_people: int = 0
    unconfirmed_people: int = 0
    provisional_faces: int = 0
    provisional_csv: Path | None = None


class CancelledError(RuntimeError):
    pass


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("пустой embedding")
    return arr / norm


def _eye_openness(points: np.ndarray) -> float | None:
    pts = np.asarray(points, dtype=np.float32)
    if pts.shape != (10, 2) or not np.isfinite(pts).all():
        return None
    centered = pts - pts.mean(axis=0, keepdims=True)
    try:
        _, s, _ = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    if len(s) < 2 or s[0] <= 1e-6:
        return None
    return float(s[1] / s[0])


def _safe_crop(image: np.ndarray, bbox: tuple[int, int, int, int], pad: float = 0.08) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    px, py = int(bw * pad), int(bh * pad)
    x1, y1 = max(0, x1 - px), max(0, y1 - py)
    x2, y2 = min(w, x2 + px), min(h, y2 + py)
    return image[y1:y2, x1:x2]


def _blur_score(face_crop: np.ndarray) -> float | None:
    if face_crop.size == 0:
        return None
    gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    if max(h, w) > 256:
        scale = 256.0 / max(h, w)
        gray = cv2.resize(
            gray,
            (max(8, int(w * scale)), max(8, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _exposure_bad(face_crop: np.ndarray, max_clipped_fraction: float) -> tuple[bool, float, float]:
    gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
    if gray.size == 0:
        return True, 1.0, 0.0
    clipped = float(np.mean((gray <= 5) | (gray >= 250)))
    mean = float(gray.mean())
    bad = clipped > max_clipped_fraction or mean < 22.0 or mean > 238.0
    return bad, clipped, mean


def _normalized_identity_key(name: str) -> str:
    text = unicodedata.normalize("NFKC", name)
    text = " ".join(text.split())
    return text.casefold().replace("ё", "е")


def parse_reference_identifier(path: Path) -> str:
    """
    Возвращает имя из basename, не учитывая каталог и необязательный
    ведущий числовой или односимвольный латинский индекс:

    '712 Котов Никита.jpg' -> 'Котов Никита'
    'A Котов Никита.jpg'   -> 'Котов Никита'
    'Котов Никита.jpg'     -> 'Котов Никита'
    'Smith John.jpg'       -> 'Smith John'
    'портрет/Котов.jpg'    -> 'Котов'

    Латиница в обычной части имени сохраняется полностью. Удаляется только
    отдельная ведущая заглавная латинская буква A-Z, используемая как индекс.
    Подкаталоги никогда не входят в ID цели.
    """
    stem = unicodedata.normalize("NFKC", path.stem).strip()
    match = LEADING_REFERENCE_NUMBER.match(stem)
    if not match:
        match = LEADING_REFERENCE_LETTER.match(stem)
    if match:
        stem = match.group(1).strip()
    return " ".join(stem.split())


def _identity_tokens(name: str) -> tuple[list[str], list[str]]:
    """Отображаемые и нормализованные токены имени, разделённые пробелами."""
    display = " ".join(unicodedata.normalize("NFKC", name).split())
    shown = display.split()
    normalized = [_normalized_identity_key(token) for token in shown]
    return shown, normalized


def _longest_common_token_run(a: str, b: str) -> tuple[int, int, int]:
    """
    Возвращает (длина, start_a, start_b) самой длинной общей непрерывной
    последовательности слов. Сравнение нечувствительно к регистру и е/ё.
    """
    _, ta = _identity_tokens(a)
    _, tb = _identity_tokens(b)
    best_len = best_a = best_b = 0
    for ia in range(len(ta)):
        for ib in range(len(tb)):
            run = 0
            while ia + run < len(ta) and ib + run < len(tb) and ta[ia + run] == tb[ib + run]:
                run += 1
            if run > best_len:
                best_len, best_a, best_b = run, ia, ib
    return best_len, best_a, best_b


def _common_reference_identity(a: str, b: str) -> tuple[str, tuple[int, float]] | None:
    """
    Находит безопасную общую часть двух имён эталонов.

    Разрешаем:
    - точное совпадение нормализованных имён;
    - общую последовательность из двух и более слов;
    - одно общее слово, только если одно из имён целиком состоит из этого слова
      (например, 'Котов' + 'Котов Никита').

    Возвращает отображаемый ID и score для разрешения неоднозначностей.
    """
    if _normalized_identity_key(a) == _normalized_identity_key(b):
        words = a.split()
        return a, (len(words), 1.0)

    shown_a, norm_a = _identity_tokens(a)
    shown_b, norm_b = _identity_tokens(b)
    common_len, start_a, _ = _longest_common_token_run(a, b)
    if common_len <= 0:
        return None
    if common_len == 1 and len(norm_a) != 1 and len(norm_b) != 1:
        return None

    common_display = " ".join(shown_a[start_a:start_a + common_len])
    coverage = common_len / max(1, min(len(norm_a), len(norm_b)))
    return common_display, (common_len, coverage)


def _contains_identity_sequence(name: str, sequence_key: str) -> bool:
    """Проверяет, содержит ли имя заданную нормализованную последовательность слов."""
    _, tokens = _identity_tokens(name)
    sequence = sequence_key.split()
    if not sequence or len(sequence) > len(tokens):
        return False
    for start in range(len(tokens) - len(sequence) + 1):
        if tokens[start:start + len(sequence)] == sequence:
            return True
    return False


def group_reference_paths(paths: list[Path]) -> list[tuple[str, list[Path]]]:
    """
    Группирует любое количество эталонов одного цели.

    1. Все точные нормализованные basename объединяются без ограничения количества.
    2. Различающиеся имена могут объединяться по однозначной общей части из двух
       и более слов (например, «Котов Никита портрет/стоя/улица»).
    3. Однословная общая часть разрешается только для однозначной пары, например
       «Котов» + «Котов Никита». Если «Котов» подходит сразу к нескольким людям,
       программа не угадывает.
    """
    exact: dict[str, list[tuple[Path, str]]] = defaultdict(list)
    for path in paths:
        display = parse_reference_identifier(path)
        if not display:
            raise RuntimeError(f"Не удалось получить ID цели из имени: {path.name}")
        exact[_normalized_identity_key(display)].append((path, display))

    # Каждый точный нормализованный ID становится узлом. Внутри узла уже может
    # быть сколько угодно файлов из разных подпапок.
    nodes: list[tuple[str, list[Path]]] = []
    for items in exact.values():
        display = items[0][1]
        nodes.append((display, [path for path, _ in items]))
    nodes.sort(key=lambda item: item[0].casefold())

    # Собираем возможные общие идентификаторы между РАЗНЫМИ точными именами.
    # Затем расширяем каждый кандидат на все узлы, содержащие эту же
    # непрерывную последовательность слов.
    candidate_display: dict[str, str] = {}
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            common = _common_reference_identity(nodes[i][0], nodes[j][0])
            if common is None:
                continue
            display, _score = common
            key = _normalized_identity_key(display)
            candidate_display.setdefault(key, display)

    candidate_members: dict[str, set[int]] = {}
    invalid_single_word_candidates: set[str] = set()
    for key, display in candidate_display.items():
        members = {idx for idx, (name, _) in enumerate(nodes) if _contains_identity_sequence(name, key)}
        if len(members) < 2:
            continue
        token_count = len(key.split())
        # Одно слово безопасно только для одной пары. Три и более разных имён
        # («Котов», «Котов Никита», «Котов Сергей») уже неоднозначны.
        if token_count == 1 and len(members) > 2:
            invalid_single_word_candidates.add(key)
            continue
        candidate_members[key] = members

    if invalid_single_word_candidates:
        names: set[str] = set()
        for key in invalid_single_word_candidates:
            for idx, (name, _) in enumerate(nodes):
                if _contains_identity_sequence(name, key):
                    names.add(name)
        raise RuntimeError(
            "Неоднозначные имена эталонов: короткая общая часть подходит сразу к нескольким людям. "
            "Уточните имена файлов: " + ", ".join(sorted(names, key=str.casefold))
        )

    # Для каждого узла выбираем только самый длинный общий ID. Если существует
    # несколько разных кандидатов одинаковой максимальной длины — не угадываем.
    choices: dict[int, str] = {}
    ambiguous_names: set[str] = set()
    for idx, (name, _) in enumerate(nodes):
        candidates = [key for key, members in candidate_members.items() if idx in members]
        if not candidates:
            continue
        max_tokens = max(len(key.split()) for key in candidates)
        best = sorted({key for key in candidates if len(key.split()) == max_tokens})
        if len(best) == 1:
            choices[idx] = best[0]
        else:
            ambiguous_names.add(name)

    if ambiguous_names:
        raise RuntimeError(
            "Неоднозначные имена эталонов: найдено несколько одинаково подходящих общих частей. "
            "Уточните имена файлов: " + ", ".join(sorted(ambiguous_names, key=str.casefold))
        )

    final_groups: list[tuple[str, list[Path]]] = []
    used: set[int] = set()
    for key, members in sorted(candidate_members.items(), key=lambda item: (-len(item[0].split()), item[0])):
        # Группа принимается только если каждый её участник сам выбрал именно
        # этот ID как лучший. Это не позволяет широкой общей части поглотить
        # более точную группу.
        selected = {idx for idx in members if choices.get(idx) == key}
        if len(selected) < 2 or selected != members or selected & used:
            continue
        group_paths: list[Path] = []
        for idx in sorted(selected):
            group_paths.extend(nodes[idx][1])
        final_groups.append((candidate_display[key], group_paths))
        used.update(selected)

    # Узлы без безопасного общего кандидата остаются самостоятельными группами.
    for idx, (display, group_paths) in enumerate(nodes):
        if idx not in used:
            final_groups.append((display, group_paths))

    final_groups.sort(key=lambda item: item[0].casefold())
    return final_groups


def _tile_positions(length: int, tile_size: int, overlap: float) -> list[int]:
    if length <= tile_size:
        return [0]
    step = max(1, int(round(tile_size * (1.0 - overlap))))
    last = length - tile_size
    positions = list(range(0, last + 1, step))
    if positions[-1] != last:
        positions.append(last)
    return positions


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, ax2 - ax1) * max(1, ay2 - ay1)
    area_b = max(1, bx2 - bx1) * max(1, by2 - by1)
    return float(inter / (area_a + area_b - inter))


def _nms_records(records: list[FaceRecord | FaceCandidate], threshold: float) -> list[FaceRecord | FaceCandidate]:
    if len(records) <= 1:
        return records
    # Сначала оставляем наиболее уверенный bbox. При равном score отдаём
    # предпочтение более крупному bbox: у него обычно меньше обрезаны края лица.
    ordered = sorted(
        records,
        key=lambda r: (r.det_score, (r.bbox[2] - r.bbox[0]) * (r.bbox[3] - r.bbox[1])),
        reverse=True,
    )
    kept: list[FaceRecord | FaceCandidate] = []
    for record in ordered:
        if all(_bbox_iou(record.bbox, old.bbox) < threshold for old in kept):
            kept.append(record)
    kept.sort(key=lambda r: (r.bbox[1], r.bbox[0]))
    return kept


class FaceEngine:
    def __init__(self, settings: Settings, log: Callable[[str], None] | None = None, check_cancel=None):
        self.settings = settings
        self.discovery_mode = getattr(settings.workflow, "scenario", None) == "discover"
        self.log = log or (lambda _: None)
        self._cancel_callback = check_cancel or (lambda: None)
        self.analyzer = None
        self.detector = None
        self.recognition_model = None
        self.landmark_models: list[object] = []
        self.provider = ""
        self.preference_model = None
        self._thread_state = threading.local()
        self.gpu_budget = None

    def check_cancel(self):
        self._cancel_callback()
        if self.gpu_budget is not None:
            self.gpu_budget.check_failure()

    def initialize(self) -> None:
        self.log("Проверка модели antelopev2...")
        self.check_cancel()
        ensure_antelopev2()
        self.check_cancel()

        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls(directory="")
            except Exception as exc:
                self.log(f"Предзагрузка CUDA DLL: {exc}")

        available = ort.get_available_providers()
        has_cuda = "CUDAExecutionProvider" in available
        if self.settings.require_gpu and not has_cuda:
            raise RuntimeError(
                "CUDAExecutionProvider недоступен. Обновите драйвер NVIDIA и повторно запустите install.bat. "
                f"Доступные провайдеры: {available}"
            )

        self.provider = "CUDAExecutionProvider" if has_cuda else "CPUExecutionProvider"
        self.gpu_budget = (GpuBudget(self.settings.inference_workers, self.settings.gpu_memory_budget_gib,
                                     self.settings.gpu_memory_safe_mode, self.log, self.check_cancel) if has_cuda else None)
        # Classify the model pack on CPU first in safe mode, then initialize each
        # known session on CUDA with its own limit. No second GPU model set.
        if has_cuda:
            self.gpu_budget.current_batch(self.settings.recognition_batch_size)
        protected = has_cuda and self.gpu_budget.enabled
        providers = ["CPUExecutionProvider"] if protected or not has_cuda else self.gpu_budget.providers()
        self.log(f"ONNX Runtime: {self.provider}")

        from insightface.app import FaceAnalysis

        allowed = ["detection", "recognition", "landmark_2d_106", "landmark_3d_68"]
        self.analyzer = FaceAnalysis(
            name=MODEL_NAME,
            root=str(INSIGHTFACE_ROOT),
            allowed_modules=allowed,
            providers=providers,
        )
        if protected:
            for role, model in self.analyzer.models.items():
                session = model.session
                session.set_providers(self.gpu_budget.providers(role))
                if "CUDAExecutionProvider" not in session.get_providers():
                    raise GpuExecutionError(f"Модель {role} не запустилась на CUDA")
                session.disable_fallback()
        # SCRFD запускается с более низким внутренним rescue-порогом. Обычный
        # пользовательский detector_threshold применяется уже к кандидатам.
        # Это позволяет сохранить слабые маленькие лица без второго прохода GPU.
        internal_threshold = min(self.settings.detector_threshold, self.settings.rescue_detector_threshold)
        self.analyzer.prepare(
            ctx_id=0 if has_cuda else -1,
            det_thresh=internal_threshold,
            det_size=(640, 640),
        )

        self.detector = getattr(self.analyzer, "det_model", None)
        models = getattr(self.analyzer, "models", {})
        self.recognition_model = models.get("recognition")
        self.landmark_models = [
            model for name, model in models.items()
            if name in {"landmark_2d_106", "landmark_3d_68"}
        ]
        if self.detector is None or self.recognition_model is None:
            raise RuntimeError("В antelopev2 не найдены обязательные detection/recognition модели")

        if has_cuda:
            bad_sessions: list[str] = []
            for name, model in models.items():
                session = getattr(model, "session", None)
                if session is not None and "CUDAExecutionProvider" not in session.get_providers():
                    bad_sessions.append(name)
            if bad_sessions:
                raise RuntimeError("Часть моделей InsightFace не запустилась на CUDA: " + ", ".join(bad_sessions))

        self.log("Прогрев моделей...")
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        # Один полный вызов при инициализации допустим: он прогревает все сессии.
        # В рабочем цикле FaceAnalysis.get() больше не используется на тайлах.
        self.analyzer.get(dummy)
        self.log("Модели готовы: detection -> NMS -> batch recognition -> landmarks.")

    def worker_count(self):
        return self.gpu_budget.capacity if self.gpu_budget is not None else self.settings.inference_workers

    def run_inference(self, fn):
        return self.gpu_budget.run(fn) if self.gpu_budget is not None else fn()

    def release_models(self):
        # Called only after all inference executors have joined.
        analyzer, self.analyzer = self.analyzer, None
        loaded = analyzer is not None or self.detector is not None or self.recognition_model is not None
        if loaded and self.gpu_budget is not None:
            self.gpu_budget.report('перед освобождением моделей')
        self.detector = self.recognition_model = None
        self.landmark_models.clear()
        self._thread_state = threading.local()
        if analyzer is not None:
            analyzer.det_model = None
            analyzer.models.clear()
        del analyzer
        if loaded:
            gc.collect()
            self.log("Модели InsightFace освобождены.")
            if self.gpu_budget is not None:
                self.gpu_budget.report('после освобождения моделей')

    def close(self):
        self.release_models()
        self.preference_model = None
        self.gpu_budget = None
        gc.collect()

    def _get_thread_detector(self):
        if self.detector is None:
            raise RuntimeError("FaceEngine не инициализирован")
        detector = getattr(self._thread_state, "detector", None)
        if detector is None:
            # SCRFD хранит изменяемый center_cache в Python-wrapper. Делаем
            # отдельный wrapper на inference-поток, но оставляем общую ORT Session.
            detector = copy.copy(self.detector)
            detector.center_cache = dict(getattr(self.detector, "center_cache", {}))
            detector.det_thresh = min(self.settings.detector_threshold, self.settings.rescue_detector_threshold)
            self._thread_state.detector = detector
        return detector

    @staticmethod
    def _clip_bbox(
        raw_bbox: tuple[float, float, float, float], image_w: int, image_h: int
    ) -> tuple[int, int, int, int] | None:
        rx1, ry1, rx2, ry2 = raw_bbox
        if not np.isfinite([rx1, ry1, rx2, ry2]).all() or rx2 <= rx1 or ry2 <= ry1 or rx2 <= 0 or ry2 <= 0 or rx1 >= image_w or ry1 >= image_h:
            return None
        x1 = max(0, min(image_w - 1, int(round(rx1))))
        y1 = max(0, min(image_h - 1, int(round(ry1))))
        x2 = max(x1 + 1, min(image_w, int(round(rx2))))
        y2 = max(y1 + 1, min(image_h, int(round(ry2))))
        return x1, y1, x2, y2

    def _detect_candidates(
        self,
        image: np.ndarray,
        source: str,
        image_w: int,
        image_h: int,
        xoff: int = 0,
        yoff: int = 0,
        reject_internal_tile_edges: bool = False,
    ) -> list[FaceCandidate]:
        detector = self._get_thread_detector()
        bboxes, kpss = detector.detect(image, input_size=(640, 640), max_num=0)
        if bboxes is None or len(bboxes) == 0 or kpss is None:
            return []

        local_h, local_w = image.shape[:2]
        results: list[FaceCandidate] = []
        rescue_threshold = min(self.settings.detector_threshold, self.settings.rescue_detector_threshold)
        for index, row in enumerate(np.asarray(bboxes)):
            if row.size < 5:
                continue
            lx1, ly1, lx2, ly2, score = map(float, row[:5])
            if not np.isfinite(score) or not 0 <= score <= 1 or score < rescue_threshold:
                continue
            fw = max(1.0, lx2 - lx1)
            fh = max(1.0, ly2 - ly1)
            if reject_internal_tile_edges:
                edge_margin = max(6.0, min(28.0, min(fw, fh) * 0.10))
                if xoff > 0 and lx1 <= edge_margin:
                    continue
                if yoff > 0 and ly1 <= edge_margin:
                    continue
                if xoff + local_w < image_w and lx2 >= local_w - edge_margin:
                    continue
                if yoff + local_h < image_h and ly2 >= local_h - edge_margin:
                    continue

            raw_bbox = (lx1 + xoff, ly1 + yoff, lx2 + xoff, ly2 + yoff)
            bbox = self._clip_bbox(raw_bbox, image_w, image_h)
            if bbox is None:
                continue
            kps = np.asarray(kpss[index], dtype=np.float32).copy()
            if kps.shape != (5, 2) or not np.isfinite(kps).all():
                continue
            kps[:, 0] += float(xoff)
            kps[:, 1] += float(yoff)
            actual_source = source if score >= self.settings.detector_threshold else f"rescue-{source}"
            results.append(
                FaceCandidate(
                    bbox=bbox,
                    raw_bbox=raw_bbox,
                    kps=kps,
                    det_score=score,
                    source=actual_source,
                )
            )
        return results

    def _head_clipping_reasons(
        self,
        raw_bbox: tuple[float, float, float, float],
        image_w: int,
        image_h: int,
    ) -> list[str]:
        if not self.settings.reject_head_clipping:
            return []
        x1, y1, x2, y2 = raw_bbox
        fw = max(1.0, x2 - x1)
        fh = max(1.0, y2 - y1)
        reasons: list[str] = []

        # Если сам bbox вышел за реальную границу фото, это сильный сигнал.
        hard_tol_x = max(2.0, fw * 0.015)
        hard_tol_y = max(2.0, fh * 0.015)
        if y1 < -hard_tol_y:
            reasons.append("лицо/голова фактически обрезаны верхним краем кадра")
        if x1 < -hard_tol_x or x2 > image_w + hard_tol_x:
            reasons.append("лицо/голова фактически обрезаны боковым краем кадра")
        if y2 > image_h + hard_tol_y:
            reasons.append("подбородок фактически обрезан нижним краем кадра")

        # SCRFD bbox описывает лицо, а не всю голову. Для макушки и боков нужен
        # дополнительный анатомический запас. Эта проверка ловит кадры, где bbox
        # ещё помещается, но волосы/макушка уже срезаны границей фотографии.
        top_clearance = max(0.0, y1)
        left_clearance = max(0.0, x1)
        right_clearance = max(0.0, image_w - x2)
        bottom_clearance = max(0.0, image_h - y2)
        if top_clearance < fh * self.settings.head_top_margin_ratio:
            reasons.append("слишком мало места над лицом: вероятно обрезана макушка")
        if min(left_clearance, right_clearance) < fw * self.settings.head_side_margin_ratio:
            reasons.append("слишком мало места сбоку от лица: вероятно обрезана голова")
        if bottom_clearance < fh * self.settings.chin_margin_ratio:
            reasons.append("слишком мало места под лицом: вероятно обрезан подбородок")

        # Если уже есть прямой признак физической обрезки головы, дополнительная
        # композиционная причина только засорит rejected.csv.
        if reasons:
            return reasons

        # Отдельная композиционная защита от случайно попавших в край кадра людей.
        # Фиксированный процент здесь работает плохо: для группового кадра лицо может
        # занимать 0.05% площади, а для тесного портрета — 10% и более. Поэтому
        # требуемый отступ плавно увеличивается при уменьшении лица.
        frame_area = max(1.0, float(image_w) * float(image_h))
        face_area_ratio = max(1.0e-8, min(1.0, (fw * fh) / frame_area))
        ref_area = max(1.0e-8, self.settings.edge_guard_reference_face_area)
        size_scale = (ref_area / face_area_ratio) ** self.settings.edge_guard_size_exponent
        # Сам guard ограничен min/max ratio, поэтому экстремально маленький bbox
        # не сможет потребовать половину кадра свободного пространства.
        guard_ratio = self.settings.edge_guard_base_ratio * size_scale
        guard_ratio = max(self.settings.edge_guard_min_ratio, min(self.settings.edge_guard_max_ratio, guard_ratio))

        # Сначала расширяем bbox до минимально ожидаемой области головы, затем
        # требуем ещё композиционный отступ от реальной границы фотографии.
        projected_left = x1 - fw * self.settings.head_side_margin_ratio
        projected_right = x2 + fw * self.settings.head_side_margin_ratio
        projected_top = y1 - fh * self.settings.head_top_margin_ratio
        projected_bottom = y2 + fh * self.settings.chin_margin_ratio

        required_x = float(image_w) * guard_ratio
        required_y = float(image_h) * guard_ratio
        side_gap = min(projected_left, float(image_w) - projected_right)
        top_gap = projected_top
        bottom_gap = float(image_h) - projected_bottom
        face_area_pct = face_area_ratio * 100.0

        if side_gap < required_x:
            reasons.append(
                f"голова слишком близко к боковому краю кадра "
                f"(лицо {face_area_pct:.2f}% кадра, нужен отступ ~{guard_ratio * 100:.1f}%)"
            )
        if top_gap < required_y:
            reasons.append(
                f"голова слишком близко к верхнему краю кадра "
                f"(лицо {face_area_pct:.2f}% кадра, нужен отступ ~{guard_ratio * 100:.1f}%)"
            )
        if bottom_gap < required_y:
            reasons.append(
                f"голова слишком близко к нижнему краю кадра "
                f"(лицо {face_area_pct:.2f}% кадра, нужен отступ ~{guard_ratio * 100:.1f}%)"
            )
        return reasons

    def _record_from_face(
        self,
        quality_image: np.ndarray,
        face,
        candidate: FaceCandidate,
        *,
        apply_head_clipping: bool = True,
    ) -> FaceRecord:
        emb = getattr(face, "normed_embedding", None)
        if emb is None:
            emb = getattr(face, "embedding", None)
        if emb is None:
            raise ValueError("InsightFace не вернул embedding")
        embedding = _l2_normalize(emb)

        reasons: list[str] = []
        x1, y1, x2, y2 = candidate.bbox
        fw, fh = x2 - x1, y2 - y1
        if self.settings.reject_small_face and min(fw, fh) < self.settings.min_face_px:
            reasons.append(f"слишком маленькое лицо ({min(fw, fh)} px)")

        if apply_head_clipping:
            reasons.extend(self._head_clipping_reasons(candidate.raw_bbox, quality_image.shape[1], quality_image.shape[0]))

        crop = _safe_crop(quality_image, candidate.bbox)
        blur = _blur_score(crop)
        if self.settings.reject_blur and blur is not None and blur < self.settings.blur_threshold:
            reasons.append(f"нерезкое лицо ({blur:.1f})")

        if self.settings.reject_exposure and crop.size:
            bad_exp, clipped, mean = _exposure_bad(crop, self.settings.max_clipped_fraction)
            if bad_exp:
                reasons.append(f"плохая экспозиция (clip {clipped:.0%}, mean {mean:.0f})")

        pose_tuple: tuple[float, float, float] | None = None
        pose = getattr(face, "pose", None)
        if pose is not None and len(pose) >= 3 and np.isfinite(pose[:3]).all():
            pitch, yaw, roll = (float(pose[0]), float(pose[1]), float(pose[2]))
            pose_tuple = (pitch, yaw, roll)
            if self.settings.reject_pose:
                if abs(yaw) > self.settings.max_yaw:
                    reasons.append(f"сильный поворот головы yaw={yaw:.0f}°")
                if abs(pitch) > self.settings.max_pitch:
                    reasons.append(f"сильный наклон головы pitch={pitch:.0f}°")
                if abs(roll) > self.settings.max_roll:
                    reasons.append(f"сильный наклон кадра/головы roll={roll:.0f}°")

        left_eye = right_eye = None
        lmk = getattr(face, "landmark_2d_106", None)
        if lmk is not None:
            pts = np.asarray(lmk, dtype=np.float32)
            if pts.shape == (106, 2):
                right_eye = _eye_openness(pts[RIGHT_EYE_106])
                left_eye = _eye_openness(pts[LEFT_EYE_106])
                if self.settings.reject_closed_eyes:
                    vals = [v for v in (left_eye, right_eye) if v is not None]
                    if len(vals) == 2 and min(vals) < self.settings.eye_ratio_min:
                        reasons.append(f"закрыт/сильно прищурен глаз ({left_eye:.3f}/{right_eye:.3f})")

        return FaceRecord(
            embedding=embedding,
            bbox=candidate.bbox,
            raw_bbox=candidate.raw_bbox,
            det_score=candidate.det_score,
            quality_reasons=reasons,
            blur_score=blur,
            eye_left=left_eye,
            eye_right=right_eye,
            pose=pose_tuple,
            source=candidate.source,
        )

    def _analyze_candidates(
        self,
        image: np.ndarray,
        candidates: list[FaceCandidate],
        *,
        reference: bool = False,
    ) -> list[FaceRecord]:
        if not candidates:
            return []
        if self.recognition_model is None:
            raise RuntimeError("Recognition model не инициализирован")

        from insightface.app.common import Face
        from insightface.utils import face_align

        faces = [
            Face(
                bbox=np.asarray(candidate.bbox, dtype=np.float32),
                kps=np.asarray(candidate.kps, dtype=np.float32),
                det_score=float(candidate.det_score),
            )
            for candidate in candidates
        ]

        # Главное ускорение новой архитектуры: после общего NMS каждое лицо
        # проходит ArcFace только один раз; нормализованные crops отправляются
        # в модель батчами вместо recognition для каждого overlap-тайла.
        crops: list[np.ndarray] = []
        input_size = int(getattr(self.recognition_model, "input_size", (112, 112))[0])
        for face in faces:
            self.check_cancel()
            crops.append(face_align.norm_crop(image, landmark=face.kps, image_size=input_size))

        batch_size = max(1, int(self.settings.recognition_batch_size))
        try:
            embeddings: list[np.ndarray] = []
            start = 0
            while start < len(crops):
                self.check_cancel()
                budget = self.gpu_budget
                if budget is not None:
                    batch_size = budget.current_batch(self.settings.recognition_batch_size)
                chunk = crops[start:start + batch_size]
                try:
                    features = np.asarray(self.recognition_model.get_feat(chunk), dtype=np.float32)
                except Exception as exc:
                    if budget is None or not budget.enabled or not is_memory_error(exc) or len(chunk) <= 1:
                        raise
                    batch_size = max(1, min(batch_size, len(chunk)) // 2)
                    budget.reduce_batch(batch_size, exc)
                    continue
                if features.ndim == 1:
                    features = features.reshape(1, -1)
                if len(features) != len(chunk):
                    raise RuntimeError("ArcFace вернул неверное число embeddings в батче")
                embeddings.extend(features)
                start += len(chunk)
            if len(embeddings) != len(faces):
                raise RuntimeError("ArcFace вернул неверное число embeddings")
            for face, embedding in zip(faces, embeddings):
                face.embedding = np.asarray(embedding, dtype=np.float32).reshape(-1)
        except (CancelledError, GpuExecutionError):
            raise
        except Exception as batch_error:
            if self.gpu_budget is not None and is_cuda_error(batch_error):
                raise
            self.log(f"Batch ArcFace недоступен ({batch_error}); fallback на одиночный режим")
            for face in faces:
                self.check_cancel()
                self.recognition_model.get(image, face)

        # Landmarks запускаются только для уже дедуплицированных лиц.
        for face in faces:
            for model in self.landmark_models:
                self.check_cancel()
                model.get(image, face)

        records: list[FaceRecord] = []
        for face, candidate in zip(faces, candidates):
            try:
                records.append(
                    self._record_from_face(
                        image,
                        face,
                        candidate,
                        apply_head_clipping=not reference,
                    )
                )
            except Exception as exc:
                self.log(f"Лицо {candidate.source} пропущено: {exc}")
        return records

    def redetect_face(self, image: np.ndarray, bbox) -> FaceRecord | None:
        """Detect on a local crop; compute all metrics in full-frame coordinates."""
        h, w = image.shape[:2]
        x1, y1, x2, y2 = bbox
        pad_x = max(20, int((x2 - x1) * .85))
        pad_y = max(20, int((y2 - y1) * .85))
        left, top = max(0, x1 - pad_x), max(0, y1 - pad_y)
        right, bottom = min(w, x2 + pad_x), min(h, y2 + pad_y)
        if right <= left or bottom <= top:
            return None
        self.check_cancel()
        found = self._detect_candidates(image[top:bottom, left:right], "local-retry", w, h,
                                        xoff=left, yoff=top, reject_internal_tile_edges=True)
        found = _nms_records(found, self.settings.nms_iou_threshold)
        candidates = [c for c in found if _bbox_iou(c.bbox, bbox) >= .5]
        if len(candidates) != 1 or candidates[0].det_score < max(.40, self.settings.detector_threshold):
            return None
        records = self._analyze_candidates(image, candidates)
        if len(records) != 1:
            raise RuntimeError("Неполный анализ локальной детекции")
        return records[0]

    def analyze_reference(self, image: np.ndarray, path: Path) -> ImageAnalysis:
        h, w = image.shape[:2]
        candidates = self._detect_candidates(image, "reference", w, h)
        strong = [candidate for candidate in candidates if candidate.det_score >= self.settings.reference_min_det_score]
        strong = _nms_records(strong, self.settings.nms_iou_threshold)
        if len(strong) != 1:
            return ImageAnalysis(
                path=path,
                faces=[],
                error=f"на эталоне требуется ровно 1 уверенно найденное лицо; найдено {len(strong)}",
                full_detected=len(candidates),
            )
        records = self._analyze_candidates(image, strong, reference=True)
        if len(records) != 1:
            return ImageAnalysis(path=path, faces=[], error="не удалось проанализировать лицо эталона")
        return ImageAnalysis(path=path, faces=records, full_detected=len(candidates))

    def _tile_candidates(self, image: np.ndarray) -> tuple[list[FaceCandidate], int]:
        if not self.settings.tile_enabled:
            return [], 0
        h, w = image.shape[:2]
        if max(h, w) <= self.settings.tile_trigger_px or (h <= self.settings.tile_size and w <= self.settings.tile_size):
            return [], 0

        tile_size = max(800, int(self.settings.tile_size))
        overlap = min(0.45, max(0.0, float(self.settings.tile_overlap)))
        xs = _tile_positions(w, tile_size, overlap)
        ys = _tile_positions(h, tile_size, overlap)
        candidates: list[FaceCandidate] = []
        tiles_used = 0

        for y0 in ys:
            for x0 in xs:
                self.check_cancel()
                x1 = min(w, x0 + tile_size)
                y1 = min(h, y0 + tile_size)
                if x0 == 0 and y0 == 0 and x1 == w and y1 == h:
                    continue
                tile = image[y0:y1, x0:x1]
                if tile.size == 0:
                    continue
                tiles_used += 1
                candidates.extend(
                    self._detect_candidates(
                        tile,
                        "tile",
                        w,
                        h,
                        xoff=x0,
                        yoff=y0,
                        reject_internal_tile_edges=True,
                    )
                )
        return candidates, tiles_used

    def _prefilter_reason(self, candidate):
        if self.settings.search_depth != 'maximum':
            return None
        x1, y1, x2, y2 = candidate.bbox
        if min(x2-x1, y2-y1) < max(24, self.settings.min_face_px * .5):
            return 'size'
        if self.discovery_mode and candidate.det_score < .25:
            return 'confidence'
        return None

    @staticmethod
    def _geometry_only(candidate):
        return FaceRecord(np.empty(0, dtype=np.float32), candidate.bbox, candidate.raw_bbox,
                          candidate.det_score, source=candidate.source, analysis_skipped=True)

    def analyze(self, image: np.ndarray, path: Path) -> ImageAnalysis:
        h, w = image.shape[:2]
        full_candidates = self._detect_candidates(image, "full", w, h)
        tile_candidates, tiles_used = self._tile_candidates(image)
        all_candidates = _nms_records(full_candidates + tile_candidates, self.settings.nms_iou_threshold)

        # Слабые rescue-кандидаты полезны, но на аномальном кадре не должны
        # породить тысячи ArcFace crops. Сильные кандидаты не ограничиваются.
        strong = [c for c in all_candidates if c.det_score >= self.settings.detector_threshold]
        weak = [c for c in all_candidates if c.det_score < self.settings.detector_threshold]
        weak.sort(
            key=lambda c: (c.det_score, (c.bbox[2] - c.bbox[0]) * (c.bbox[3] - c.bbox[1])),
            reverse=True,
        )
        candidates = strong + weak[: max(0, int(self.settings.rescue_max_candidates))]
        candidates.sort(key=lambda c: (c.bbox[1], c.bbox[0]))
        eligible, geometry = [], []
        for c in candidates:
            if self._prefilter_reason(c):
                geometry.append(self._geometry_only(c))
            else:
                eligible.append(c)
        records = self._analyze_candidates(image, eligible)
        if self.preference_model is not None:
            try:
                self.preference_model.score_records(image, records)
            except Exception as exc:
                raise PreferenceError(f"Ошибка модели оценки на {path.name}: {exc}") from exc
        records.extend(geometry)
        records.sort(key=lambda c: (c.bbox[1], c.bbox[0]))
        return ImageAnalysis(
            path=path,
            faces=records,
            full_detected=len(full_candidates),
            tile_detected=len(tile_candidates),
            tiles_used=tiles_used,
            image_size=(w, h),
            cacheable=len(records) == len(candidates),
        )

class ChildFaceFinder:
    def __init__(
        self,
        settings: Settings,
        log: Callable[[str], None] | None = None,
        progress: Callable[[int, int, str], None] | None = None,
    ):
        self.settings = settings
        self.log = log or (lambda _: None)
        self.progress = progress or (lambda _a, _b, _c: None)
        self.cancel_event = threading.Event()
        self.engine = FaceEngine(settings, self.log, self._check_cancel)

    def cancel(self) -> None:
        self.cancel_event.set()

    def _check_cancel(self):
        if self.cancel_event.is_set():
            raise CancelledError("Обработка отменена; ранее записанные результаты сохранены")

    def _pipeline(self, paths: list[Path], temp_dir: Path, references: bool = False, *, cache_only=False) -> Iterable[ImageAnalysis]:
        if not paths:
            return
        if self.settings.decode_workers < 1 or self.settings.inference_workers < 1:
            raise ValueError("Число рабочих потоков должно быть положительным")
        cache = None
        legacy_key = None
        try:
            key = signature(self.settings, self.engine, references, MODEL_DIR)
            if key:
                if not references and self.settings.search_depth == 'maximum':
                    legacy_key = key
                    key += ':prefilter-v1-' + ('discover' if self.engine.discovery_mode else 'references')
                self.log(f"Кэш анализа ({'эталоны' if references else 'съёмка'}): {cache_path()}; "
                         f"профиль={self.settings.search_depth}; ключ={key[:16]}")
                cache = AnalysisCache(cache_path(), key, self.log, self.settings.cache_max_mib * 1048576, self.settings.cache_days)
                if cache.db is not None:
                    count = cache.db.execute('SELECT count(*) FROM analyses WHERE signature=?', (key,)).fetchone()[0]
                    self.log(f'Кэш анализа: записей с этим ключом={count}')
                    if legacy_key:
                        old_count = cache.db.execute('SELECT count(*) FROM analyses WHERE signature=?', (legacy_key,)).fetchone()[0]
                        self.log(f'Кэш максимального режима: вариант={key.split(":")[-1]}; совместимых полных записей={old_count}')
        except Exception as exc:
            self.log(f"Кэш анализа недоступен: {exc}")
        def get_cached(path, stamp, pixels):
            if cache is None:
                return None
            value = cache.get(path, stamp, pixels, ImageAnalysis, FaceRecord)
            if value is None and legacy_key:
                current = cache.key
                # The reference-search variant contains all observations
                # needed for discovery; the converse is not true.
                compatible = ([legacy_key + ':prefilter-v1-references']
                              if self.engine.discovery_mode else []) + [legacy_key]
                try:
                    for old_key in compatible:
                        cache.key = old_key
                        value = cache.get(path, stamp, pixels, ImageAnalysis, FaceRecord)
                        if value is not None:
                            break
                finally:
                    cache.key = current
            if value is not None and legacy_key:
                # Old full records can be projected to the optimized format
                # without inference. Do not modify the legacy cache entry.
                value.faces = [self.engine._geometry_only(f) if not f.analysis_skipped
                               and self.engine._prefilter_reason(f) else f for f in value.faces]
            return value
        workers = self.engine.worker_count()
        limit = max(2, workers * 2)
        remaining = iter(enumerate(paths))
        pending = {}
        def infer(image, path):
            self._check_cancel()
            return self.engine.run_inference(lambda: self.engine.analyze_reference(image, path)
                                             if references else self.engine.analyze(image, path))
        # Cache access is confined to the consumer thread. No DB connections in workers.
        try:
            with ThreadPoolExecutor(max_workers=self.settings.decode_workers, thread_name_prefix="cff-decode") as decoders, \
                 ThreadPoolExecutor(max_workers=workers, thread_name_prefix="cff-infer") as inference:
                def fill():
                    while len(pending) < limit:
                        self._check_cancel()
                        item = next(remaining, None)
                        if item is None:
                            return
                        index, path = item
                        stamp = file_stamp(path)
                        cached = get_cached(path, stamp, None)
                        if cached is not None and file_stamp(path) == stamp:
                            cached.source_stamp = stamp
                            yield cached
                            continue
                        if cache_only:
                            continue
                        pending[decoders.submit(decode_image, path, temp_dir)] = (index, path, False, stamp, None)
                try:
                    yield from fill()
                    while pending:
                        self._check_cancel()
                        done = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED).done
                        for future in sorted(done, key=lambda f: pending[f][0]):
                            index, path, analyzed, stamp, pixels = pending.pop(future)
                            self._check_cancel()
                            try:
                                try:
                                    value = future.result()
                                except (SystemExit, KeyboardInterrupt) as exc:
                                    raise RuntimeError(f"Рабочий поток аварийно завершился: {type(exc).__name__}: {exc}") from exc
                                if analyzed:
                                    if not isinstance(value, ImageAnalysis):
                                        raise RuntimeError("Модель вернула некорректный результат анализа")
                                    value.source_stamp = stamp
                                    if cache and stamp is not None and file_stamp(path) == stamp:
                                        cache.put(path, stamp, pixels, value)
                                    yield value
                                else:
                                    if not isinstance(value, np.ndarray) or value.ndim != 3 or value.shape[2] != 3 or not value.size:
                                        raise ValueError("Декодер вернул пустое или некорректное изображение")
                                    pixels = pixel_hash(value) if cache and cache.db is not None else None
                                    cached = (get_cached(path, stamp, pixels)
                                              if cache and pixels is not None and stamp is not None and file_stamp(path) == stamp else None)
                                    if cached is not None:
                                        cached.source_stamp = stamp
                                        yield cached
                                    else:
                                        if cache:
                                            cache.misses += 1
                                        pending[inference.submit(infer, value, path)] = (index, path, True, stamp, pixels)
                            except (CancelledError, PreferenceError, GpuExecutionError):
                                raise
                            except Exception as exc:
                                yield ImageAnalysis(path=path, faces=[], error=str(exc))
                            finally:
                                value = None
                        done.clear()
                        future = None
                        yield from fill()
                finally:
                    for future in pending:
                        future.cancel()
        finally:
            if cache:
                cache.close()

    def _build_references(self, folder: Path, temp_dir: Path) -> ReferenceSet:
        # Эталонная папка всегда сканируется рекурсивно: поза/тип кадра может
        # задаваться подкаталогом (например, portrait/ и standing/), но каталог
        # никогда не является частью ID цели.
        paths = iter_candidate_files(folder, recursive=True)
        if not paths:
            raise RuntimeError("В папке эталонов нет файлов")

        reference_groups = group_reference_paths(paths)
        path_meta: dict[Path, tuple[str, str]] = {}
        display_by_key: dict[str, str] = {}
        grouped_paths: dict[str, list[Path]] = {}
        for group_index, (display, group_paths) in enumerate(reference_groups):
            key = f"reference-group-{group_index:06d}"
            display_by_key[key] = display
            grouped_paths[key] = group_paths
            for path in group_paths:
                path_meta[path] = (key, display)
            if len(group_paths) > 1 and self.settings.verbose_diagnostics:
                rels = [str(p.relative_to(folder)) for p in group_paths]
                self.log(f"Эталоны «{display}»: объединено файлов {len(group_paths)}: " + " | ".join(rels))

        embeddings: dict[str, list[tuple[np.ndarray, Path]]] = defaultdict(list)
        done = 0
        for analysis in self._pipeline(paths, temp_dir, references=True):
            done += 1
            self.progress(done, len(paths), f"Эталоны: {analysis.path.name}")
            key, display = path_meta[analysis.path]
            if analysis.error:
                if analysis.error != "отменено":
                    self.log(f"Эталон {analysis.path.name}: {analysis.error} — пропущен")
                continue
            if len(analysis.faces) != 1:
                self.log(f"Эталон {analysis.path.name}: не удалось получить ровно одно лицо — пропущен")
                continue
            face = analysis.faces[0]
            if face.quality_reasons:
                self.log(f"Эталон {analysis.path.name}: низкое качество ({'; '.join(face.quality_reasons)}) — пропущен")
                continue
            embeddings[key].append((face.embedding, analysis.path))

        if self.cancel_event.is_set():
            raise CancelledError("Обработка отменена")
        if not embeddings:
            raise RuntimeError("Не удалось получить ни одного качественного эталонного лица")

        valid_keys = sorted(embeddings.keys(), key=lambda k: display_by_key[k].casefold())
        person_ids = [display_by_key[k] for k in valid_keys]
        person_index_by_key = {key: idx for idx, key in enumerate(valid_keys)}
        vectors: list[np.ndarray] = []
        ref_person_indices: list[int] = []

        for key in valid_keys:
            refs = sorted(embeddings[key], key=lambda pair: (str(pair[1]).casefold(), str(pair[1])))
            if len(refs) > 1:
                ref_vectors = np.stack([vector for vector, _ in refs], axis=0).astype(np.float32, copy=False)
                distances = 1.0 - np.matmul(ref_vectors, ref_vectors.T)
                upper = np.triu_indices(len(refs), k=1)
                pair_distances = distances[upper]
                worst_pos = int(np.argmax(pair_distances))
                worst_distance = float(pair_distances[worst_pos])
                i = int(upper[0][worst_pos])
                j = int(upper[1][worst_pos])
                if worst_distance > self.settings.reference_consistency_warn:
                    self.log(
                        f"ВНИМАНИЕ: эталоны «{display_by_key[key]}» содержат слабо совпадающую пару "
                        f"{refs[i][1].name} ↔ {refs[j][1].name} (distance={worst_distance:.3f}). "
                        "Проверьте имена файлов. Все эталоны оставлены."
                    )
                elif self.settings.verbose_diagnostics:
                    self.log(
                        f"Эталоны «{display_by_key[key]}»: файлов {len(refs)}, "
                        f"максимальная взаимная distance={worst_distance:.3f}"
                    )
            for vector, _path in refs:
                vectors.append(vector)
                ref_person_indices.append(person_index_by_key[key])

        matrix = np.stack(vectors, axis=0).astype(np.float32, copy=False)
        index_array = np.asarray(ref_person_indices, dtype=np.int32)
        self.log(f"Готово эталонов: {len(person_ids)} целей из {len(vectors)} файлов")
        return ReferenceSet(person_ids=person_ids, matrix=matrix, ref_person_indices=index_array, file_count=len(vectors))

    def _match_face(
        self,
        face: FaceRecord,
        references: ReferenceSet,
    ) -> tuple[str | None, str, float, str | None, float | None, str | None]:
        if not references.person_ids or not references.matrix.size:
            return None, "", float("inf"), None, None, "нет образцов для сравнения"
        vector = _l2_normalize(face.embedding)
        if references.matrix.ndim != 2 or references.matrix.shape[1] != len(vector):
            raise ValueError("Несовместимые размеры embeddings лица и эталонов")
        ref_distances = np.clip(1.0 - np.matmul(references.matrix, vector), 0.0, 2.0)
        if not np.isfinite(ref_distances).all():
            raise ValueError("Некорректные embeddings эталонов")
        person_distances = np.full(len(references.person_ids), np.inf, dtype=np.float32)
        np.minimum.at(person_distances, references.ref_person_indices, ref_distances)
        order = np.argsort(person_distances, kind="stable")
        best_idx = int(order[0])
        best_id = references.person_ids[best_idx]
        best_dist = float(person_distances[best_idx])
        second_id: str | None = None
        second_dist: float | None = None
        if len(order) > 1:
            second_idx = int(order[1])
            second_id = references.person_ids[second_idx]
            second_dist = float(person_distances[second_idx])

        if best_dist > self.settings.match_threshold:
            return None, best_id, best_dist, second_id, second_dist, "дистанция выше порога"
        if second_dist is not None and (second_dist - best_dist) < max(1e-6, self.settings.ambiguity_margin):
            return None, best_id, best_dist, second_id, second_dist, "слишком близкая вторая цель"
        return best_id, best_id, best_dist, second_id, second_dist, None

    def _preserve_base_observations(self, deep, baseline, references):
        """Use independent, strict full-frame observations only when the deeper
        pass did not confirm them. Never override a recognized competing ID."""
        if (baseline.error or not baseline.cacheable or not deep.cacheable
                or deep.image_size != baseline.image_size
                or not deep.source_stamp or deep.source_stamp != baseline.source_stamp
                or file_stamp(deep.path) != deep.source_stamp):
            return 0, 0, 0
        threshold = self.settings.match_threshold
        margin = self.settings.ambiguity_margin
        strict = min(.34, max(.0, threshold - max(.06, margin)))
        def observation(face, anchor=False):
            if recognition_issues(face, anchor=anchor, min_face_px=self.settings.min_face_px,
                                  blur_threshold=self.settings.blur_threshold):
                return (None, '', float('inf'), None, None, 'недостаточная уверенность')
            return self._match_face(face, references)
        base = [(f, observation(f, anchor=True)) for f in baseline.faces if f.source == 'full']
        base = [(f, info) for f, info in unique_photo_matches(base, margin)
                if info[0] is not None and info[2] <= strict]
        if not base:
            return 0, 0, 0
        current = [observation(f) for f in deep.faces]
        replaced = added = conflicts = 0
        for f, info in sorted(base, key=lambda row: (row[1][2], row[0].bbox)):
            self._check_cancel()
            if any(row[0] == info[0] for row in current):
                continue
            overlapping = [i for i, other in enumerate(deep.faces) if _bbox_iou(f.bbox, other.bbox) > .15]
            # Never introduce a duplicate, even if a different box has a close
            # unresolved observation of the same target.
            if any(i not in overlapping and row[1] == info[0] and row[2] <= threshold
                   for i, row in enumerate(current)):
                conflicts += 1
                continue
            if overlapping:
                if len(overlapping) != 1:
                    conflicts += 1
                    continue
                index = overlapping[0]
                other = deep.faces[index]
                row = current[index]
                if (other.analysis_skipped or _bbox_iou(f.bbox, other.bbox) < .50 or row[0] is not None
                        or (row[1] not in ('', info[0]) and row[2] <= threshold)):
                    conflicts += 1
                    continue
                # Overlapping, valid but radically different vectors are not
                # interchangeable observations in a crowd.
                if (np.isfinite(other.embedding).all() and np.linalg.norm(other.embedding) > 1e-8
                        and float(1 - np.dot(_l2_normalize(f.embedding), _l2_normalize(other.embedding))) > .60):
                    conflicts += 1
                    continue
                # No weakening of technical quality selection by substitution.
                deep.faces[index] = replace(f, source='base-preserved',
                    quality_reasons=list(dict.fromkeys(other.quality_reasons + f.quality_reasons)))
                current[index] = info
                replaced += 1
            else:
                # Avoid nesting an additional rectangle in an existing one.
                def contains_center(a, b):
                    x, y = (a[0]+a[2])/2, (a[1]+a[3])/2
                    return b[0] <= x <= b[2] and b[1] <= y <= b[3]
                if any(contains_center(f.bbox, other.bbox) or contains_center(other.bbox, f.bbox)
                       for other in deep.faces):
                    conflicts += 1
                    continue
                deep.faces.append(replace(f, source='base-preserved'))
                current.append(info)
                added += 1
        return replaced, added, conflicts

    def _preserve_primary_pass(self, analyses, references, temp_dir):
        # The primary profile is the same as fast/standard. The shared engine
        # sessions survive; only the detector wrappers/selection settings change.
        original = self.settings
        primary = dict(SEARCH_MODES['Стандартный'])
        primary['rescue_detector_threshold'] = min(original.detector_threshold, primary['rescue_detector_threshold'])
        by_path = {a.path: a for a in analyses}
        totals = [0, 0, 0]
        skipped = 0
        self.log('Базовый проход: только готовые наблюдения стандартного режима из кэша.')
        checked = 0
        self.settings = self.engine.settings = replace(original, **primary)
        stream = None
        try:
            stream = iter(self._pipeline(list(by_path), temp_dir, cache_only=True))
            for i, baseline in enumerate(stream, 1):
                self._check_cancel()
                checked += 1
                self.progress(i, len(by_path), f'Проверка базовых наблюдений: {baseline.path.name}')
                if baseline.error:
                    skipped += 1
                    continue
                values = self._preserve_base_observations(by_path[baseline.path], baseline, references)
                totals = [a+b for a,b in zip(totals, values)]
                if any(values) and original.verbose_diagnostics:
                    self.log(f'{baseline.path.name}: базовый проход; заменено={values[0]}; добавлено={values[1]}; конфликты={values[2]}')
        finally:
            try:
                if hasattr(stream, 'close'):
                    stream.close()
            finally:
                self.settings = self.engine.settings = original
        self.log(f'Базовый проход: заменено наблюдений={totals[0]}; добавлено={totals[1]}; '
                 f'конфликтов пропущено={totals[2]}; ошибок базового анализа={skipped}; '
                 f'из кэша={checked}; нет актуальной записи={len(by_path)-checked}')
        return totals

    def _local_observations(self, jobs, temp_dir, rejected, *, score=False, cache_kind=None):
        """Bounded per-photo batches. Only the consumer touches SQLite or
        accepts identities; worker threads produce independent model observations."""
        if not jobs:
            return
        from itertools import islice
        cache = None
        try:
            key = signature(self.settings, self.engine, False, MODEL_DIR)
            if key:
                local_key = key + (cache_kind or (':missing-v1' if score else ':local-v1'))
                cache = AnalysisCache(cache_path(), local_key, self.log,
                                      self.settings.cache_max_mib * 1048576, self.settings.cache_days)
        except Exception as exc:
            self.log(f'Кэш локальной детекции недоступен: {exc}')
        workers = max(1, min(4, self.engine.worker_count()))
        def load(path):
            self._check_cancel()
            image = decode_image(path, temp_dir)
            return image, pixel_hash(image) if cache else None
        def infer(image, group, indices):
            result = []
            for i in indices:
                self._check_cancel()
                try:
                    new = self.engine.run_inference(lambda: self.engine.redetect_face(image, group[i][1]))
                    if score and new is not None and self.engine.preference_model is not None:
                        self.engine.preference_model.score_records(image, [new])
                    result.append((i, new, None))
                except (CancelledError, GpuExecutionError):
                    raise
                except Exception as exc:
                    result.append((i, None, str(exc)))
            return result
        def lookup(path, stamp, bbox, pixels=None):
            if not cache:
                return None
            cache.key = local_key + ':' + ','.join(map(str, bbox))
            return cache.get(path, stamp, pixels, ImageAnalysis, FaceRecord)
        try:
            remaining = iter(jobs.items())
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='cff-local') as executor:
                while batch := list(islice(remaining, workers)):
                    pending = []
                    for path, group in batch:
                        self._check_cancel()
                        a = group[0][0]
                        stamp = file_stamp(path)
                        if a.source_stamp is not None and stamp != a.source_stamp:
                            rejected['файл изменился после анализа'] += len(group)
                            continue
                        cached = [lookup(path, stamp, row[1]) for row in group]
                        future = executor.submit(load, path) if any(v is None for v in cached) else None
                        pending.append((path, group, stamp, cached, future))
                    prepared = []
                    for path, group, stamp, cached, future in pending:
                        self._check_cancel()
                        pixels = None
                        error = None
                        task = None
                        if future is not None:
                            try:
                                image, pixels = future.result()
                                if file_stamp(path) != stamp or group[0][0].image_size != (image.shape[1], image.shape[0]):
                                    rejected['файл изменился при чтении'] += len(group)
                                    continue
                                for i, row in enumerate(group):
                                    if cached[i] is None and pixels is not None:
                                        cached[i] = lookup(path, stamp, row[1], pixels)
                                indices = [i for i, value in enumerate(cached) if value is None]
                                if indices:
                                    task = executor.submit(infer, image, group, indices)
                                    if cache:
                                        cache.misses += len(indices)
                            except CancelledError:
                                raise
                            except Exception as exc:
                                error = 'ошибка чтения'
                                self.log(f'{path.name}: локальная детекция пропущена: {exc}')
                        observations = [(v.faces[0] if v.faces else None, None) if v is not None
                                        else (None, error) for v in cached]
                        prepared.append((path, group, stamp, pixels, observations, task))
                    for path, group, stamp, pixels, observations, task in prepared:
                        self._check_cancel()
                        if task is not None:
                            for i, new, error in task.result():
                                if error is not None:
                                    self.log(f'{path.name}: ошибка локальной детекции: {error}')
                                    observations[i] = (None, 'ошибка детекции')
                                else:
                                    observations[i] = (new, None)
                                    if cache and file_stamp(path) == stamp:
                                        cache.key = local_key + ':' + ','.join(map(str, group[i][1]))
                                        cache.put(path, stamp, pixels, ImageAnalysis(path, [new] if new is not None else [],
                                                                                     image_size=group[0][0].image_size))
                        if file_stamp(path) != stamp:
                            rejected['файл изменился при уточнении'] += len(group)
                            continue
                        yield path, group, stamp, observations
                    # Futures retain their image until released. Never keep more
                    # than this bounded batch of decoded photos.
                    pending.clear()
                    prepared.clear()
                    future = task = image = None
        finally:
            if cache:
                cache.close(report=False)
                self.log(f'Кэш {"локальной детекции без эталонов" if cache_kind else "пропущенных лиц" if score else "локальной детекции"}: по файлу={cache.hits}; '
                         f'по пикселям={cache.pixel_hits}; новый анализ={cache.misses}; сохранено={cache.saved}; ошибок={cache.errors}')

    def _retry_discovery_faces(self, analyses, details, names, galleries, anchor_ids, temp_dir):
        """Bounded recovery using frozen galleries or independent temporal evidence.

        Gallery-only and one-sided context require two other original anchor
        photos. Geometry-only boxes still need two-sided temporal evidence.
        """
        from discovery_context import context_slots, normalized
        from identity_refinement import distances
        if not names or getattr(self.engine, 'detector', None) is None:
            return {}
        started = perf_counter()
        threshold = self.settings.match_threshold
        margin = max(1e-6, self.settings.ambiguity_margin)
        direct_limit = min(.40, threshold)
        slack = search_candidate_slack(self.settings.search_depth)
        frozen = {k:v[0] for k,v in details.items() if v[0] is not None}
        by_name = dict(zip(names, galleries))
        references = ReferenceSet(names, np.concatenate(galleries),
            np.repeat(np.arange(len(names), dtype=np.int32), [len(g) for g in galleries]), 0)
        diagnostics = defaultdict(int)
        # Only original anchors, at most one per identity and photograph.
        # Keep actual photo provenance, not merely two vectors in a gallery.
        support = defaultdict(dict)
        for a in analyses:
            self._check_cancel()
            if getattr(a,'source_stamp',None) and file_stamp(a.path)!=a.source_stamp:
                continue
            for f in a.faces:
                name = frozen.get(id(f))
                if id(f) not in anchor_ids or name not in by_name:
                    continue
                if recognition_issues(f,anchor=True,min_face_px=self.settings.min_face_px,
                                      blur_threshold=self.settings.blur_threshold):
                    continue
                v = normalized(f)
                if v is not None:
                    support[name].setdefault(a.path,v)
        support = {name:(list(rows),np.stack(list(rows.values()))) for name,rows in support.items()}
        def corroborated(name, path, v, limit):
            if name not in support or v is None:
                return False
            paths, matrix = support[name]
            return sum(p!=path and d<=limit+1e-6 for p,d in zip(paths,distances(matrix,v))) >= 2
        def large_enough(f):
            return min(f.bbox[2]-f.bbox[0], f.bbox[3]-f.bbox[1]) >= max(24,self.settings.min_face_px*.5)
        candidates = {}
        def propose(a,f,name,d,v1,v2,mode):
            priority = {'тройка':0,'пара':1,'галерея':2}[mode]
            row = (priority,d,str(a.path).casefold(),f.bbox,a,f,name,v1,v2,mode)
            key = (id(f),name)
            if key not in candidates or row[:4]<candidates[key][:4]:
                candidates[key] = row
        for a,f,name,left,right in context_slots(analyses, frozen, anchor_ids, self._check_cancel,
                max_gap_seconds=self.settings.series_max_gap_seconds,
                max_filename_gap=self.settings.series_max_filename_gap, diagnostics=diagnostics,pairs=True):
            if id(f) in frozen:
                continue
            if not large_enough(f):
                diagnostics['малый размер'] += 1
                continue
            v1,v2 = normalized(left),normalized(right) if right is not None else None
            v = normalized(f)
            if v1 is None or (right is not None and (v2 is None or float(1-v1@v2)>direct_limit)):
                diagnostics['нет согласия соседних образцов'] += 1
                continue
            d = float(distances(by_name[name],v).min()) if v is not None else threshold
            if v is not None:
                old = self._match_face(f,references)
                if (d > threshold + slack or (old[1]!=name and old[2]+margin < d)):
                    diagnostics['исходный embedding противоречит контексту'] += 1
                    continue
            if right is None and (v is None or float(1-v@v1)>threshold+slack
                                  or not corroborated(name,a.path,v,threshold+slack)):
                diagnostics['недостаточно подтверждений пары'] += 1
                continue
            propose(a,f,name,d,v1,v2,'тройка' if right is not None else 'пара')
        # Independent gallery route does not require adjacent files or EXIF.
        for a in analyses:
            self._check_cancel()
            occupied = {frozen[id(f)] for f in a.faces if id(f) in frozen}
            for f in a.faces:
                self._check_cancel()
                if id(f) in frozen or not large_enough(f):
                    continue
                v = normalized(f)
                if v is None:
                    diagnostics['галерея: нет embedding'] += 1
                    continue
                _,name,d,_,second,_ = self._match_face(f,references)
                if not name or d>threshold+slack:
                    diagnostics['галерея: далёкое совпадение'] += 1
                    continue
                if second is not None and second-d<margin:
                    diagnostics['галерея: конкурент'] += 1
                    continue
                if name in occupied:
                    diagnostics['галерея: ID уже в кадре'] += 1
                    continue
                if not corroborated(name,a.path,v,threshold+slack):
                    diagnostics['галерея: мало опорных фотографий'] += 1
                    continue
                propose(a,f,name,d,None,None,'галерея')
        # Multiple routes for the same face and ID are deduplicated; disagreeing
        # routes and multiple candidates for one ID in a photo are rejected.
        face_count, target_count = defaultdict(int), defaultdict(int)
        for _,_,_,_,a,f,name,*_ in candidates.values():
            face_count[id(f)] += 1
            target_count[(a.path,name)] += 1
        max_total,max_per_photo,_,_ = search_limits(self.settings.search_depth,len(analyses))
        jobs = defaultdict(list)
        count = 0
        modes = defaultdict(int)
        for _,d,_,_,a,f,name,v1,v2,mode in sorted(candidates.values(),key=lambda c:c[:4]):
            if face_count[id(f)] != 1 or target_count[(a.path,name)] != 1:
                diagnostics['конфликт областей'] += 1
                continue
            if count >= max_total or len(jobs[a.path]) >= max_per_photo:
                continue
            jobs[a.path].append((a,f.bbox,(f,name,v1,v2,mode,d)))
            modes[mode] += 1
            count += 1
        self.log(f'Локальная детекция без эталонов: перспективных={len(candidates)}; выбрано={count}; '
                 f'галерея={modes["галерея"]}; пара={modes["пара"]}; тройка={modes["тройка"]}; '
                 f'лимит={max_total}/{max_per_photo} на кадр; ' + '; '.join(f'{k}={v}' for k,v in sorted(diagnostics.items())))
        restored = {}
        recovered_modes = defaultdict(int)
        rejected = defaultdict(int)
        attempts = 0
        for path,group,stamp,observations in self._local_observations(jobs,temp_dir,rejected,
                                        score=True,cache_kind=':discover-local-v1'):
            a = group[0][0]
            proposals = []
            for (_,_,(f,name,v1,v2,mode,old_distance)),(new,error) in zip(group,observations):
                self._check_cancel()
                attempts += 1
                self.progress(attempts,count,f'Локальная детекция без эталонов: {path.name}')
                if error or new is None:
                    rejected[error or 'нет уверенной детекции'] += 1
                    continue
                if (new.det_score < max(.40,self.settings.detector_threshold)
                        or _bbox_iou(new.bbox,f.bbox) < .5
                        or any(other is not f and _bbox_iou(new.bbox,other.bbox)>=.35 for other in a.faces)):
                    rejected['нет однозначной детекции'] += 1
                    continue
                if recognition_issues(new,min_face_px=self.settings.min_face_px,blur_threshold=self.settings.blur_threshold):
                    rejected['качество распознавания'] += 1
                    continue
                v = normalized(new)
                info = self._match_face(new,references)
                if (info[0]!=name or v is None
                        or any(float(1-v@w)>direct_limit+1e-6 for w in (v1,v2) if w is not None)
                        or any(details[id(other)][0]==name for other in a.faces)):
                    rejected['нет согласия галереи и соседей'] += 1
                    continue
                if mode != 'тройка' and not corroborated(name,path,v,direct_limit):
                    rejected['нет согласия двух опорных фотографий'] += 1
                    continue
                if old_distance > threshold and info[2] > old_distance-.015:
                    rejected['нет улучшения дистанции'] += 1
                    continue
                if f.det_score < .25 and new.det_score < f.det_score+.10:
                    rejected['нет улучшения детекции'] += 1
                    continue
                proposals.append((f,new,info,mode))
            if file_stamp(path)!=stamp:
                rejected['файл изменился'] += len(proposals)
                continue
            for i,(f,new,info,mode) in enumerate(proposals):
                if any(i!=j and (info[0]==other_info[0] or _bbox_iou(new.bbox,other.bbox)>=.35)
                       for j,(_,other,other_info,_) in enumerate(proposals)):
                    rejected['конфликт повторных назначений'] += 1
                    continue
                new.quality_reasons = list(dict.fromkeys(f.quality_reasons+new.quality_reasons))
                if f.preference_score is not None:
                    new.preference_score = f.preference_score
                new.source = 'discover-local'
                for field_name in FaceRecord.__dataclass_fields__:
                    setattr(f,field_name,getattr(new,field_name))
                details[id(f)] = info
                restored[id(f)] = 'discover-local'
                recovered_modes[mode] += 1
                if self.settings.verbose_diagnostics:
                    self.log(f'{path.name}: локальная детекция без эталонов; ID={info[0]}; distance={info[2]:.4f}; bbox={f.bbox}; основание={mode}')
        self.log(f'Локальная детекция без эталонов: попыток={attempts}; определено={len(restored)}; '
                 f'галерея={recovered_modes["галерея"]}; пара={recovered_modes["пара"]}; тройка={recovered_modes["тройка"]}; '
                 f'время={perf_counter()-started:.3f} с; ' + '; '.join(f'{k}={v}' for k,v in sorted(rejected.items())))
        return restored

    def _retry_reference_faces(self, analyses, details, references, expanded_references, temp_dir):
        """One bounded local retry for existing, plausible unresolved detections.

        The old embedding only proposes work. A new detection and new embedding
        must independently pass the original identity gates. No anchors are added.
        """
        if getattr(self.engine, 'detector', None) is None:
            return {}
        threshold = self.settings.match_threshold
        margin = max(1e-6, self.settings.ambiguity_margin)
        slack = search_candidate_slack(getattr(self.settings, "search_depth", "standard"))
        candidates = []
        reasons = defaultdict(int)
        for a in analyses:
            self._check_cancel()
            occupied = {details[id(f)][0] for f in a.faces if details[id(f)][0] is not None}
            for f in a.faces:
                if details[id(f)][0] is not None:
                    continue
                if min(f.bbox[2]-f.bbox[0], f.bbox[3]-f.bbox[1]) < max(24, self.settings.min_face_px * .5):
                    reasons['малый размер'] += 1
                    continue
                if not np.isfinite(f.embedding).all() or np.linalg.norm(f.embedding) < 1e-8:
                    reasons['embedding'] += 1
                    continue
                _person, name, dist, _second, second_dist, _problem = self._match_face(f, references)
                if not name or not np.isfinite(dist) or dist > min(1., threshold + slack):
                    reasons['далёкое совпадение'] += 1
                    continue
                if second_dist is not None and second_dist - dist < margin:
                    reasons['конкурент'] += 1
                    continue
                if name in occupied:
                    reasons['ID уже в кадре'] += 1
                    continue
                candidates.append((dist, str(a.path).casefold(), f.bbox, a, f, name))
        # Prefer the most promising faces; deterministic ordering and a hard
        # bound prevent a crowd scene from launching thousands of extra calls.
        candidates.sort(key=lambda c: c[:3])
        selected = defaultdict(list)
        max_total, max_per_photo, _, _ = search_limits(getattr(self.settings, "search_depth", "standard"), len(analyses))
        count = 0
        for dist, _, _, a, f, name in candidates:
            if count >= max_total:
                break
            if len(selected[a.path]) >= max_per_photo:
                continue
            selected[a.path].append((a, f, name, dist))
            count += 1
        self.log(f'Локальная детекция: перспективных={len(candidates)}; выбрано={count}; '
                 f'кадров={len(selected)}; лимит={max_total}/{max_per_photo} на кадр; '
                 + '; '.join(f'{k}={v}' for k,v in sorted(reasons.items())))
        restored = {}
        attempts = 0
        rejected = defaultdict(int)
        jobs = {p: [(a, f.bbox, (f, name, dist)) for a, f, name, dist in group]
                for p, group in selected.items()}
        for path, group, stamp, observations in self._local_observations(jobs, temp_dir, rejected):
            a = group[0][0]
            proposals = defaultdict(list)
            for (_, _, (f, name, old_distance)), (new, error) in zip(group, observations):
                self._check_cancel()
                attempts += 1
                self.progress(attempts, count, f'Локальная детекция: {path.name}')
                if error:
                    rejected[error] += 1
                    continue
                if new is None:
                    rejected['нет уверенной детекции'] += 1
                    continue
                if any(other is not f and _bbox_iou(new.bbox, other.bbox) >= .35 for other in a.faces):
                    rejected['перекрытие другого лица'] += 1
                    continue
                if recognition_issues(new, min_face_px=self.settings.min_face_px, blur_threshold=self.settings.blur_threshold):
                    rejected['качество распознавания'] += 1
                    continue
                info = self._match_face(new, references)
                expanded = self._match_face(new, expanded_references)
                if info[0] != name or expanded[0] != name:
                    rejected['нет согласия эталонов'] += 1
                    continue
                if old_distance > threshold and info[2] > old_distance - .015:
                    rejected['нет улучшения дистанции'] += 1
                    continue
                # If only the initial detector was weak, require actual evidence
                # of better detection rather than reusing a weak observation.
                if f.det_score < .25 and new.det_score < f.det_score + .10:
                    rejected['нет улучшения детекции'] += 1
                    continue
                proposals[name].append((f, new, info, old_distance))
            if file_stamp(path) != stamp:
                rejected['файл изменился при уточнении'] += sum(len(rows) for rows in proposals.values())
                continue
            for name, rows in proposals.items():
                if len(rows) != 1:
                    rejected['конфликт повторных назначений'] += len(rows)
                    continue
                f, new, info, old_distance = rows[0]
                if any(_bbox_iou(new.bbox, other[1].bbox) >= .35
                       for other_name, others in proposals.items() if other_name != name for other in others):
                    rejected['перекрытие повторных детекций'] += 1
                    continue
                # Preserve the original technical rejection and preference score:
                # local detection is an identity recovery, not a way to bypass
                # quality selection. Recomputed metrics may add rejection reasons.
                new.quality_reasons = list(dict.fromkeys(f.quality_reasons + new.quality_reasons))
                new.preference_score = f.preference_score
                for field_name in FaceRecord.__dataclass_fields__:
                    setattr(f, field_name, getattr(new, field_name))
                details[id(f)] = info
                restored[id(f)] = 'local-retry'
                if self.settings.verbose_diagnostics:
                    self.log(f'{path.name}: локальная детекция; ID={name}; '
                             f'distance={old_distance:.4f}->{info[2]:.4f}; bbox={f.bbox}; '
                             f'отбор={"нет" if f.quality_reasons else "да"}')
        self.log(f'Локальная детекция: попыток={attempts}; определено={len(restored)}; '
                 + '; '.join(f'{k}={v}' for k,v in sorted(rejected.items())))
        return restored

    def _retry_missing_faces(self, analyses, details, references, expanded_references, anchor_ids, temp_dir, *, support_ids=None):
        if getattr(self.engine, 'detector', None) is None:
            return {}
        def eligible(f, *, anchor=False):
            return not recognition_issues(f, anchor=anchor, min_face_px=self.settings.min_face_px,
                                          blur_threshold=self.settings.blur_threshold)
        selection_stats = {}
        candidates = missing_face_candidates(analyses, details, anchor_ids, eligible, self._check_cancel,
                                             getattr(self.settings, 'series_max_gap_seconds', 12.),
                                             max_filename_gap=getattr(self.settings, 'series_max_filename_gap', 5),
                                             diagnostics=selection_stats, flexible=True, support_ids=support_ids)
        threshold = self.settings.match_threshold
        direct_limit = min(.40, threshold)
        # Require the two adjacent observations to agree independently.
        predicted = len(candidates)
        candidates = [row for row in candidates if float(1 - _l2_normalize(row[3].embedding) @
                      _l2_normalize(row[4].embedding)) <= direct_limit]
        selection_stats['нет сходства соседних наблюдений'] = predicted - len(candidates)
        self.log('Пропущенные лица — отбор областей: ' + '; '.join(
            f'{k}={v}' for k,v in selection_stats.items()))
        _, _, limit, per_photo = search_limits(getattr(self.settings, "search_depth", "standard"), len(analyses))
        jobs = defaultdict(list)
        count = 0
        for a,bbox,name,prev,nxt in candidates:
            if count >= limit:
                break
            if len(jobs[a.path]) < per_photo:
                jobs[a.path].append((a, bbox, (name, prev, nxt)))
                count += 1
        self.log(f'Пропущенные лица: перспективных={len(candidates)}; выбрано={count}; лимит={limit}')
        recovered = {}
        rejected = defaultdict(int)
        index = 0
        if jobs:
            self.progress(0, count, "Поиск пропущенных лиц")
        for path, group, stamp, observations in self._local_observations(jobs, temp_dir, rejected, score=True):
            proposals = []
            for (a, bbox, (name, prev, nxt)), (new, error) in zip(group, observations):
                self._check_cancel()
                index += 1
                self.progress(index, count, f"Поиск пропущенных лиц: {path.name}")
                if error or new is None:
                    rejected[error or 'нет уверенной детекции'] += 1
                    continue
                if (not eligible(new) or new.det_score < max(.40, self.settings.detector_threshold)
                        or _bbox_iou(new.bbox,bbox) < .5):
                    rejected['качество или геометрия'] += 1
                    continue
                if any(_bbox_iou(f.bbox,new.bbox) >= .10 or details[id(f)][0] == name for f in a.faces):
                    rejected['занятая позиция или ID'] += 1
                    continue
                info = self._match_face(new, references)
                expanded = self._match_face(new, expanded_references)
                if info[0] != name or expanded[0] != name or any(
                        float(1 - _l2_normalize(new.embedding) @ _l2_normalize(f.embedding)) > direct_limit
                        for f in (prev,nxt)):
                    rejected['нет согласия эталонов и соседей'] += 1
                    continue
                proposals.append((a, name, new, info))
            if file_stamp(path) != stamp:
                rejected['файл изменился'] += len(proposals)
                continue
            for i, (a, name, new, info) in enumerate(proposals):
                if any(i != j and (name == other_name or _bbox_iou(new.bbox, other.bbox) >= .10)
                       for j, (_, other_name, other, _) in enumerate(proposals)):
                    rejected['конфликт новых детекций'] += 1
                    continue
                new.source = 'series-missing'
                a.faces.append(new)
                details[id(new)] = info
                recovered[id(new)] = 'series-missing'
                if self.settings.verbose_diagnostics:
                    self.log(f'{path.name}: восстановлено пропущенное лицо; ID={name}; distance={info[2]:.4f}; bbox={new.bbox}')
        self.log(f'Пропущенные лица: определено={len(recovered)}; ' + '; '.join(f'{k}={v}' for k,v in sorted(rejected.items())))
        return recovered

    def _refresh_written_cache(self, analyses, written, temp_dir):
        if not written:
            return
        stamps = {a.path: getattr(a, 'source_stamp', None) for a in analyses}
        cache = None
        updated = checked = 0
        try:
            key = signature(self.settings, self.engine, False, MODEL_DIR)
            if not key:
                return
            cache = AnalysisCache(cache_path(), key, self.log, self.settings.cache_max_mib * 1048576, self.settings.cache_days)
            if cache.db is None:
                return
            candidates = []
            for path in sorted(written, key=str):
                self._check_cancel()
                old, new = stamps.get(path), file_stamp(path)
                if not old or not new or old == new:
                    continue
                if cache.db.execute('SELECT 1 FROM analyses WHERE path=? AND stamp=? LIMIT 1',
                                    (cache.path_key(path), old)).fetchone():
                    candidates.append((path, old, new))
            def verify(item):
                path, old, new = item
                self._check_cancel()
                try:
                    if file_stamp(path) != new:
                        return None
                    return pixel_hash(decode_image(path, temp_dir))
                except CancelledError:
                    raise
                except Exception as exc:
                    self.log(f'Кэш после XMP: {path.name}: {exc}')
                    return None
            # A bounded group of parallel decodes, no full images retained.
            workers = max(1, min(8, self.settings.decode_workers))
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='cff-cache-verify') as executor:
                for start in range(0, len(candidates), workers):
                    batch = candidates[start:start+workers]
                    for index, ((path, old, new), pixels) in enumerate(zip(batch, executor.map(verify, batch)), start+1):
                        self._check_cancel()
                        if pixels is not None and file_stamp(path) == new:
                            checked += 1
                            updated += cache.refresh_pixels(path, old, new, pixels)
                        self.progress(index, len(candidates), f'Проверка кэша после XMP: {path.name}')
        except CancelledError:
            raise
        except Exception as exc:
            self.log(f'Кэш после XMP: обновление пропущено ({exc})')
        finally:
            if cache:
                cache.close(report=False)
            self.log(f'Кэш после XMP: проверено файлов={checked}; обновлено записей={updated}')

    def _write_csv_atomic(self, path: Path, header: list[str], rows: list[list[object]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_path(path) as temp:
            with temp.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f, delimiter=";", lineterminator="\n")
                writer.writerow(header)
                for row in track(rows, self.progress, f"Запись CSV — {path.name}"):
                    self._check_cancel()
                    writer.writerow(row)

    def _remove_obsolete_csv(self, output_csv: Path, active: set[Path | None]) -> None:
        # Called only after all requested CSV files have been written successfully.
        for suffix, header in (('_best', CSV_BEST_HEADER), ('_unconfirmed', CSV_UNCONFIRMED_HEADER),
                               ('_rejected', CSV_REJECTED_HEADER), ('_review', CSV_REVIEW_HEADER)):
            path = output_csv.with_name(output_csv.stem + suffix + '.csv')
            if path in active:
                continue
            self._check_cancel()
            try:
                if path.is_symlink() or (path.exists() and not path.is_file()):
                    self.log(f'CSV: оставлен посторонний файл или ссылка: {path}')
                    continue
                with path.open('r', encoding='utf-8-sig', newline='') as stream:
                    actual = next(csv.reader(stream, delimiter=';'), None)
                if actual != header:
                    self.log(f'CSV: оставлен файл с неизвестным форматом: {path}')
                    continue
                path.unlink()
                self.log(f'CSV: удалён неактуальный отчёт: {path}')
            except FileNotFoundError:
                pass
            except (UnicodeError, csv.Error):
                self.log(f'CSV: оставлен файл с неизвестным форматом: {path}')
            except OSError as exc:
                raise RuntimeError(f'Не удалось удалить неактуальный CSV {path}. Закройте файл и повторите обработку: {exc}') from exc

    @guarded_run
    def run(self, references_dir: Path | None, photos_dir: Path, output_csv: Path | None) -> RunSummary:
        try:
            return self._run(references_dir, photos_dir, output_csv)
        finally:
            self.engine.close()

    def _run(self, references_dir: Path | None, photos_dir: Path, output_csv: Path | None) -> RunSummary:
        started = stage_started = perf_counter()
        def stage_done(name):
            nonlocal stage_started
            now = perf_counter()
            self.log(f"Время этапа — {name}: {now - stage_started:.3f} с")
            stage_started = now

        self.log("Алгоритм распознавания: identity-refinement-4.13.1")
        self.log(f"Глубина поиска: {getattr(self.settings, 'search_depth', 'standard')}")
        self._check_cancel()
        workflow = getattr(self.settings, 'workflow', None)
        self.engine.discovery_mode = references_dir is None
        if workflow is not None:
            workflow.validate(references_dir, photos_dir, output_csv)
        elif references_dir is None and not self.settings.write_xmp_tags:
            raise ValueError("Без эталонов необходимо включить запись XMP")
        csv_enabled = workflow is None or workflow.output == 'csv'
        details_enabled = workflow is None or workflow.detailed_csv
        xmp_enabled = self.settings.write_xmp_tags if workflow is None else (workflow.people_enabled or workflow.labels_enabled)
        select_best = self.settings.select_best_series if workflow is None else (workflow.labels_enabled or (csv_enabled and details_enabled))

        removed_temp, failed_temp = cleanup_stale_temp_dirs()
        if removed_temp:
            self.log(f"TEMP: удалено оставшихся каталогов предыдущих запусков: {len(removed_temp)}")
        for path, error in failed_temp:
            self.log(f"TEMP: не удалось удалить {path}: {error}")

        photo_paths = iter_candidate_files(photos_dir, self.settings.recursive)
        if references_dir is not None and references_dir != photos_dir:
            photo_paths = [p for p in photo_paths if references_dir not in p.resolve().parents]
        if not photo_paths:
            raise RuntimeError("В папке фотографий нет файлов съёмки")
        if xmp_enabled:
            import embedded_xmp
            if any(embedded_xmp.supports_embedded(p) for p in photo_paths):
                self.log('Проверка чтения и записи встроенного XMP…')
                embedded_xmp.self_test()
                self._check_cancel()

        self.engine.preference_model = None
        if select_best and self.settings.preference_mode != "off":
            try:
                personal_path = resolve_personal_path(self.settings.preference_mode, self.settings.preference_path)
                self.engine.preference_model = PreferenceModel(self.settings.preference_mode, personal_path, self.log)
            except Exception as exc:
                self.log(f"Модель оценки недоступна, используется технический отбор: {exc}")
        self.engine.initialize()
        self._check_cancel()

        stage_done("Подготовка и прогрев моделей")
        with make_system_temp_dir() as temp_name:
            temp_dir = Path(temp_name)
            self.log(f"Временный каталог ОС: {temp_dir}")
            references = self._build_references(references_dir, temp_dir) if references_dir is not None else None
            stage_done("Эталонные фотографии")

            analyses: list[ImageAnalysis] = []
            failed_analyses = []
            done = 0
            for analysis in self._pipeline(photo_paths, temp_dir, references=False):
                done += 1
                self.progress(done, len(photo_paths), analysis.path.name)
                if analysis.error:
                    if analysis.error != "отменено":
                        self.log(f"{analysis.path.name}: {analysis.error}")
                        failed_analyses.append(analysis)
                    continue
                analyses.append(analysis)
                if self.settings.verbose_diagnostics:
                    rescue_count = sum(face.source.startswith("rescue-") for face in analysis.faces)
                    self.log(
                        f"{analysis.path.name}: full={analysis.full_detected}; "
                        f"tiles=+{analysis.tile_detected} ({analysis.tiles_used} проходов SCRFD); "
                        f"после NMS={len(analysis.faces)}; ArcFace={sum(not f.analysis_skipped for f in analysis.faces)}; rescue={rescue_count}"
                    )

            if self.cancel_event.is_set():
                raise CancelledError("Обработка отменена")

            if not analyses:
                raise RuntimeError("Ни одну фотографию не удалось обработать. Проверьте журнал; предыдущие результаты не изменены.")
            if getattr(self.settings, 'search_depth', 'standard') == 'maximum':
                skipped_size = sum(f.analysis_skipped and self.engine._prefilter_reason(f) == 'size'
                                   for a in analyses for f in a.faces)
                skipped_conf = sum(f.analysis_skipped and self.engine._prefilter_reason(f) == 'confidence'
                                   for a in analyses for f in a.faces)
                self.log(f"Предварительный отбор: без ArcFace/landmarks/FBP={skipped_size+skipped_conf}; "
                         f"малый размер={skipped_size}; низкая уверенность={skipped_conf}; "
                         f"полный анализ={sum(not f.analysis_skipped for a in analyses for f in a.faces)}")
            stage_done("Декодирование и нейросетевой анализ съёмки")
            self.progress(0, 0, "Подготовка результатов анализа…")
            analyses.sort(key=lambda a: (str(a.path).casefold(), str(a.path)))
            discovered = {}
            discovery_details = {}
            discovery_statuses = {}
            discovery_status_reasons = {}
            if references is None:
                def check_cancel():
                    if self.cancel_event.is_set():
                        raise CancelledError("Обработка отменена")
                self.progress(0, 0, "Объединение уникальных лиц и сохранение каталога…")
                galleries = {}
                names, vectors, discovered = assign_identities(
                    analyses, photos_dir, self.settings.match_threshold,
                    self.settings.ambiguity_margin, check_cancel,
                    details=discovery_details,
                    min_face_px=self.settings.min_face_px,
                    blur_threshold=self.settings.blur_threshold,
                    log=self.log,
                    galleries_out=galleries,
                    production_average=True,
                    status_out=discovery_statuses if workflow is not None else None,
                    status_reasons_out=discovery_status_reasons,
                    max_gap_seconds=getattr(self.settings, "series_max_gap_seconds", 12.),
                    max_filename_gap=getattr(self.settings, "series_max_filename_gap", 5),
                    contextual=getattr(self.settings, 'search_depth', 'standard') != 'fast',
                    retry=(lambda aa, dd, nn, gg, anchors: self._retry_discovery_faces(
                        aa, dd, nn, gg, anchors, temp_dir)) if getattr(self.settings, 'search_depth', 'standard') != 'fast' else None,
                )
                references = ReferenceSet(
                    person_ids=names,
                    matrix=np.concatenate([galleries[n] for n in names], axis=0) if names else np.empty((0, 512), dtype=np.float32),
                    ref_person_indices=np.repeat(np.arange(len(names), dtype=np.int32), [len(galleries[n]) for n in names]) if names else np.empty(0, dtype=np.int32), file_count=0,
                )
                self.log(f"Без эталонов: каталог содержит {len(names)} ID; ChildFaceFinder_people.json")
                stage_done("Каталог уникальных лиц")
            if references_dir is not None and getattr(self.settings, 'search_depth', 'standard') in ('deep', 'maximum'):
                self._preserve_primary_pass(analyses, references, temp_dir)
                stage_done("Сохранение уверенных базовых наблюдений")
            metadata_people: dict[Path, set[str]] = defaultdict(set)
            provisional_people: dict[Path, set[str]] = defaultdict(set)
            provisional_rows = []
            identity_review_photos = set()
            provisional_ids = set()
            provisional_faces = 0

            # Первый проход matching: только исходные пользовательские эталоны.
            base_matches: dict[int, list[tuple[FaceRecord, tuple[str | None, str, float, str | None, float | None, str | None]]]] = {}
            anchor_candidates: dict[str, list[tuple[float, np.ndarray]]] = defaultdict(list)
            anchor_limit_distance = min(0.34, max(0.18, self.settings.match_threshold - 0.06))

            for analysis_index, analysis in enumerate(track(analyses, self.progress, "Сопоставление лиц", lambda a: a.path.name)):
                rows = []
                for face in analysis.faces:
                    if self.cancel_event.is_set():
                        raise CancelledError("Обработка отменена")
                    if references_dir is None:
                        info = discovery_details[id(face)]
                    else:
                        issues = recognition_issues(face, min_face_px=self.settings.min_face_px,
                                                    blur_threshold=self.settings.blur_threshold)
                        info = ((None, "", float("inf"), None, None, "; ".join(issues))
                                if issues else self._match_face(face, references))
                    rows.append((face, info))
                rows = unique_photo_matches(rows, self.settings.ambiguity_margin)
                for face, info in rows:
                    person_id, _best_id, dist, _second_id, _second_dist, _problem = info
                    if (
                        references_dir is not None
                        and person_id is not None
                        and not recognition_issues(face, anchor=True, min_face_px=self.settings.min_face_px,
                                                   blur_threshold=self.settings.blur_threshold)
                        and not face.source.startswith("rescue-")
                        and face.source != 'base-preserved'
                        and face.det_score >= max(0.40, self.settings.detector_threshold)
                        and dist <= anchor_limit_distance
                    ):
                        anchor_candidates[person_id].append((dist, face.embedding))
                base_matches[analysis_index] = rows

            stage_done("Первичное сопоставление")

            # Session anchors: до 8 самых уверенных лиц на цель. Они создаются
            # только из первого прохода и никогда из восстановленных совпадений,
            # поэтому второй проход не может сам себя "раскачать".
            extra_vectors: list[np.ndarray] = []
            extra_indices: list[int] = []
            person_index = {person: index for index, person in enumerate(references.person_ids)}
            self.progress(0, 0, "Подготовка дополнительных образцов лиц…")
            for person, values in anchor_candidates.items():
                values.sort(key=lambda item: item[0])
                # Prefer distinct views among already verified session anchors.
                chosen = []
                for _dist, vector in values:
                    if any(float(np.dot(vector, previous)) > 0.96 for previous in chosen):
                        continue
                    chosen.append(vector)
                    if len(chosen) == 8:
                        break
                for vector in chosen:
                    extra_vectors.append(vector)
                    extra_indices.append(person_index[person])

            expanded_references = references
            if extra_vectors:
                expanded_references = ReferenceSet(
                    person_ids=references.person_ids,
                    matrix=np.concatenate(
                        [references.matrix, np.stack(extra_vectors).astype(np.float32, copy=False)], axis=0
                    ),
                    ref_person_indices=np.concatenate(
                        [references.ref_person_indices, np.asarray(extra_indices, dtype=np.int32)], axis=0
                    ),
                    file_count=references.file_count,
                )
                self.log(
                    f"Session anchors: добавлено {len(extra_vectors)} уверенных временных эталонов "
                    f"для {len(anchor_candidates)} целей."
                )

            stage_done("Подготовка временных эталонов")

            matches: dict[tuple[str, str], tuple[float, str]] = {}
            match_details: dict[tuple[str, str], tuple[float, str, FaceRecord, Path]] = {}
            identity_details = {}
            rejects: dict[tuple[str, str], tuple[float, str, str]] = {}
            reviews: list[list[object]] = [
                [a.path.stem, a.path.relative_to(photos_dir).as_posix(), "", "", "", "",
                 a.error, "", "", "ошибка обработки"]
                for a in sorted(failed_analyses, key=lambda a: str(a.path))
            ]
            recovered = 0
            identified_faces = 0
            detected_faces = sum(len(analysis.faces) for analysis in analyses)

            final_details = {}
            recovered_faces = set()
            anchor_ids = set()
            context_support = set()
            original_by_face = {id(f): info for rows in base_matches.values() for f, info in rows}
            for analysis_index, analysis in enumerate(track(analyses, self.progress, "Повторное сопоставление", lambda a: a.path.name)):
                evaluated = []
                for face, base_info in base_matches[analysis_index]:
                    if self.cancel_event.is_set():
                        raise CancelledError("Обработка отменена")
                    person_id, best_id, dist, second_id, second_dist, match_problem = base_info

                    # Только пограничные лица рассматриваются повторно. Требуем,
                    # чтобы исходно лучшей целью оставалась та же цель, а расширенная
                    # галерея дала реальное улучшение и прошла обычный margin.
                    if (
                        person_id is None
                        and extra_vectors
                        and dist <= self.settings.match_threshold + 0.10
                    ):
                        expanded_info = self._match_face(face, expanded_references)
                        expanded_person, expanded_best, expanded_dist, expanded_second, expanded_second_dist, expanded_problem = expanded_info
                        if (
                            expanded_person is not None
                            and expanded_best == best_id
                            and expanded_dist <= dist - 0.015
                        ):
                            person_id = expanded_person
                            best_id = expanded_best
                            dist = expanded_dist
                            second_id = expanded_second
                            second_dist = expanded_second_dist
                            match_problem = expanded_problem
                            recovered_faces.add(id(face))
                    evaluated.append((face, (person_id, best_id, dist, second_id, second_dist, match_problem)))

                if references_dir is not None:
                    evaluated = resolve_reference_conflicts(evaluated, references, self.settings.match_threshold,
                                                            self.settings.ambiguity_margin)
                for face, info in unique_photo_matches(evaluated, self.settings.ambiguity_margin):
                    final_details[id(face)] = info
                    if references_dir is not None and info[0] is not None and face.source != 'base-preserved':
                        base = original_by_face[id(face)]
                        if base[0] == info[0] and base[2] <= anchor_limit_distance and not base[5]:
                            anchor_ids.add(id(face))
                        # Geometry-only support: independently accepted original match.
                        # Never use a recovered or conflicting identity as support.
                        if (base[0] == info[0] and not base[5]
                                and base[2] <= self.settings.match_threshold - max(.04, self.settings.ambiguity_margin)
                                and face.det_score >= max(.40, self.settings.detector_threshold)):
                            context_support.add(id(face))
            stage_done("Временные эталоны и разрешение конфликтов")

            refinement_sources = {}
            if references_dir is not None and getattr(self.settings, "search_depth", "standard") != "fast":
                baseline_ids = sum(info[0] is not None for info in final_details.values())
                baseline_accepted = sum(final_details[id(f)][0] is not None and not f.quality_reasons
                                        for a in analyses for f in a.faces)
                self.log(f"Базовый алгоритм (до новых уточнений): определено={baseline_ids}; "
                         f"пригодно={baseline_accepted}")
                self.progress(0, 0, "Уточнение по галереям эталонов…")
                def eligible(face, *, anchor=False):
                    return not recognition_issues(face, anchor=anchor,
                        min_face_px=self.settings.min_face_px, blur_threshold=self.settings.blur_threshold)
                gallery_recovered, context_recovered = refine_reference_matches(
                    analyses, final_details, references, self.settings.match_threshold,
                    self.settings.ambiguity_margin, eligible, self._check_cancel, self.log,
                    anchor_ids=anchor_ids, max_gap_seconds=getattr(self.settings, "series_max_gap_seconds", 12.),
                    verbose=self.settings.verbose_diagnostics, progress=self.progress)
                refinement_sources.update(gallery_recovered)
                refinement_sources.update(context_recovered)
                self.log(f"Уточнение распознавания: до={sum(info[0] is not None for info in final_details.values())-len(refinement_sources)}; "
                         f"галереи=+{len(gallery_recovered)}; серии=+{len(context_recovered)}; "
                         f"после={sum(info[0] is not None for info in final_details.values())}")
                stage_done("Дополнительное уточнение эталонного режима")
                local_recovered = self._retry_reference_faces(analyses, final_details, references,
                                                              expanded_references, temp_dir)
                refinement_sources.update(local_recovered)
                stage_done("Адресная повторная детекция")
                missing_recovered = self._retry_missing_faces(analyses, final_details, references,
                                                               expanded_references, anchor_ids, temp_dir, support_ids=context_support)
                refinement_sources.update(missing_recovered)
                detected_faces += len(missing_recovered)
                final_ids = sum(info[0] is not None for info in final_details.values())
                final_accepted = sum(final_details[id(f)][0] is not None and not f.quality_reasons
                                     for a in analyses for f in a.faces)
                self.log(f"Сравнение в одном прогоне: определено={baseline_ids}->{final_ids}; "
                         f"пригодно={baseline_accepted}->{final_accepted}; "
                         f"галереи=+{len(gallery_recovered)}; серии=+{len(context_recovered)}; "
                         f"локальная детекция=+{len(local_recovered)}; пропущенные лица=+{len(missing_recovered)}")
                stage_done("Поиск пропущенных лиц по серии")

            if references_dir is not None:
                excluded = 0
                for analysis in analyses:
                    for face in analysis.faces:
                        self._check_cancel()
                        info = final_details[id(face)]
                        if info[0] is None:
                            continue
                        issues = recognition_issues(face, min_face_px=self.settings.min_face_px,
                                                    blur_threshold=self.settings.blur_threshold)
                        direct = self._match_face(face, references) if not issues else (
                            None, info[1], info[2], info[3], info[4], '; '.join(issues))
                        if direct[0] != info[0]:
                            final_details[id(face)] = (None, *direct[1:5],
                                'нет однозначного подтверждения исходным эталоном' +
                                (': ' + direct[5] if direct[5] else ''))
                            excluded += 1
                self.log(f'Финальная проверка исходных эталонов: исключено={excluded}')
                stage_done('Подтверждение исходными эталонами')
            self.engine.release_models()
            stage_done("Освобождение моделей")

            for analysis_index, analysis in enumerate(track(analyses, self.progress, "Уточнение совпадений и отбор", lambda a: a.path.name)):
                try:
                    relative_path = analysis.path.relative_to(photos_dir).as_posix()
                except ValueError:
                    relative_path = analysis.path.name
                photo_id = analysis.path.stem
                per_photo_accept: dict[str, tuple[float, str, FaceRecord]] = {}
                per_photo_reject: dict[str, tuple[float, str, str]] = {}
                review_for_photo: list[list[object]] = []

                for face in analysis.faces:
                    self._check_cancel()
                    info = final_details[id(face)]
                    person_id, best_id, dist, second_id, second_dist, match_problem = info
                    recovered_by_anchor = id(face) in recovered_faces
                    if recovered_by_anchor and person_id is not None and id(face) not in refinement_sources:
                        recovered += 1
                    status = discovery_statuses.get(person_id, 'confirmed')
                    provisional = person_id is not None and status != 'confirmed'
                    status_text = {'rare': 'редкий ID (два опорных кадра)',
                                   'unconfirmed': 'неподтверждённый ID'}.get(status, '')
                    if status == 'unconfirmed' and discovery_status_reasons.get(person_id):
                        status_text += ' (' + discovery_status_reasons[person_id] + ')'
                    if (references_dir is None and workflow is not None and
                            (provisional or (person_id is None and not recognition_issues(
                                face, min_face_px=self.settings.min_face_px, blur_threshold=self.settings.blur_threshold)))):
                        identity_review_photos.add(analysis.path)
                    if person_id is None or match_problem or provisional:
                        review_for_photo.append([
                            photo_id, relative_path, best_id,
                            f"{dist:.4f}" if math.isfinite(dist) else "",
                            second_id or "",
                            "" if second_dist is None else f"{second_dist:.4f}",
                            '; '.join(x for x in (match_problem, status_text) if x) or "неуверенное совпадение", face.source,
                            ",".join(str(v) for v in face.bbox),
                            status_text if provisional else ("определено, проверить" if person_id is not None else "не определено"),
                        ])
                    if person_id is None:
                        continue

                    identified_faces += 1
                    if provisional:
                        prefix = 'Редкое_' if status == 'rare' else 'Неподтверждённое_'
                        provisional_people[analysis.path].add(prefix + person_id)
                        provisional_ids.add(person_id)
                        provisional_faces += 1
                        provisional_rows.append([person_id, status_text, photo_id, relative_path,
                                                 ','.join(str(v) for v in face.bbox)])
                        continue  # never enter selection, regular CSV or transfer
                    metadata_people[analysis.path].add(person_id)
                    match_source = refinement_sources.get(id(face), "session-anchor" if recovered_by_anchor else face.source)
                    identity_details[(person_id, relative_path)] = (dist, refinement_sources.get(id(face), face.source), face, analysis.path)
                    if face.quality_reasons:
                        reason = "; ".join(face.quality_reasons)
                        old = per_photo_reject.get(person_id)
                        if old is None or dist < old[0]:
                            per_photo_reject[person_id] = (dist, reason, match_source)
                    else:
                        old = per_photo_accept.get(person_id)
                        if old is None or dist < old[0]:
                            per_photo_accept[person_id] = (dist, match_source, face)

                for person_id, (dist, source, face) in per_photo_accept.items():
                    key = (person_id, relative_path)
                    old = matches.get(key)
                    if old is None or dist < old[0]:
                        matches[key] = (dist, source)
                        match_details[key] = (dist, source, face, analysis.path)
                    rejects.pop(key, None)

                for person_id, (dist, reason, source) in per_photo_reject.items():
                    key = (person_id, relative_path)
                    if key not in matches:
                        old = rejects.get(key)
                        if old is None or dist < old[0]:
                            rejects[key] = (dist, reason, source)

                reviews.extend(review_for_photo)
                if self.settings.verbose_diagnostics:
                    self.log(
                        f"{analysis.path.name}: результат={len(per_photo_accept)}; "
                        f"отбраковано={len(per_photo_reject)}; review={len(review_for_photo)}"
                    )

            if recovered:
                self.log(f"Session anchors: восстановлено пограничных совпадений: {recovered}")

            stage_done("Формирование результатов и фильтрация качества")
            self._check_cancel()
            match_rows = [
                [person_id, Path(relative_path).stem, relative_path]
                for (person_id, relative_path), (_dist, _source) in sorted(
                    matches.items(), key=lambda item: (item[0][0].casefold(), item[0][1].casefold())
                )
            ]
            rejected_rows = [
                [person_id, Path(relative_path).stem, relative_path, reason, f"{dist:.4f}", source]
                for (person_id, relative_path), (dist, reason, source) in sorted(
                    rejects.items(), key=lambda item: (item[0][0].casefold(), item[0][1].casefold())
                )
            ]

            if workflow is not None and not workflow.filter_quality:
                match_rows = [[person, Path(relative).stem, relative]
                              for person, relative in sorted(identity_details)]
            rejected_csv = None
            review_csv = None
            best_csv: Path | None = None
            best_series_count = 0
            best_photo_paths: set[Path] = set()
            best_pairs = set()
            if select_best:
                self.log("Серии: определение последовательных серий отдельно для каждой цели…")
                best_candidates = [
                    BestFrameCandidate(
                        person_id=person_id,
                        path=path,
                        relative_path=relative_path,
                        photo_id=path.stem,
                        distance=dist,
                        source=source,
                        det_score=face.det_score,
                        blur_score=face.blur_score,
                        eye_left=face.eye_left,
                        eye_right=face.eye_right,
                        pose=face.pose,
                        preference_score=face.preference_score,
                    )
                    for (person_id, relative_path), (dist, source, face, path) in
                    (identity_details if workflow is not None and not workflow.filter_quality else match_details).items()
                ]
                selections = select_best_series_frames(
                    best_candidates,
                    match_threshold=self.settings.match_threshold,
                    eye_open_threshold=self.settings.eye_ratio_min,
                    max_gap_seconds=self.settings.series_max_gap_seconds,
                    max_filename_gap=self.settings.series_max_filename_gap,
                    progress=self.progress,
                    check_cancel=self._check_cancel,
                )
                self._check_cancel()
                best_rows = []
                for selection in selections:
                    candidate = selection.candidate
                    best_photo_paths.add(candidate.path)
                    best_pairs.add((selection.person_id, candidate.relative_path))
                    eye_text = "" if selection.eye_score is None else f"{selection.eye_score:.4f}"
                    blur_text = "" if candidate.blur_score is None else f"{candidate.blur_score:.2f}"
                    best_rows.append([
                        selection.person_id,
                        candidate.photo_id,
                        candidate.relative_path,
                        selection.series_index,
                        selection.series_size,
                        f"{selection.score:.4f}",
                        f"{candidate.distance:.4f}",
                        blur_text,
                        eye_text,
                        f"{selection.pose_score:.4f}",
                        candidate.source,
                        "" if candidate.preference_score is None else f"{candidate.preference_score:.4f}",
                    ])
                if csv_enabled and details_enabled:
                    best_csv = output_csv.with_name(output_csv.stem + "_best.csv")
                    self._write_csv_atomic(
                        best_csv,
                        CSV_BEST_HEADER,
                        best_rows,
                    )
                best_series_count = len(best_rows)
                self.log(
                    f"Серии: выбрано лучших кадров: {best_series_count}" + (f"; CSV: {best_csv}" if best_csv else "")
                )

            stage_done("Выбор лучших кадров и подготовка вывода")
            xmp_written = 0
            xmp_unchanged = 0
            xmp_failed = 0
            self._check_cancel()
            if xmp_enabled:
                people_by_photo = {p: set(metadata_people.get(p, ())) | set(provisional_people.get(p, ()))
                                   for p in set(metadata_people) | set(provisional_people)}
                self.log(f"XMP: подтверждённые ID на {len(metadata_people)} кадрах; "
                         f"редкие и неподтверждённые ID на {len(provisional_people)} кадрах")
                xmp_summary = XmpMetadataWriter(log=self.log).export(
                    people_by_photo,
                    best_photo_paths if (workflow is not None or self.settings.xmp_mark_best) else set(),
                    all_photos=photo_paths,
                    progress=self.progress,
                    preserve_photos={a.path for a in failed_analyses},
                    check_cancel=self._check_cancel,
                    **(dict(sync_people=True, write_people=workflow.people_enabled,
                            sync_labels=workflow.labels_enabled, best_label=workflow.best_label.strip(),
                            legacy_best=False, review_photos=identity_review_photos) if workflow is not None else {}),
                    rename_people={name.replace("Лицо_", "Ребёнок_", 1): name
                                   for name in references.person_ids if name.startswith("Лицо_")}
                                  if references_dir is None and workflow is None else None,
                )
                xmp_written = xmp_summary.written_files
                xmp_unchanged = xmp_summary.unchanged_files
                xmp_failed = xmp_summary.failed_files
                self.log(
                    f"XMP: записано={xmp_written}; без изменений={xmp_unchanged}; "
                    f"ошибок={xmp_failed}. Запись метаданных завершена."
                )

            stage_done("Запись XMP")
            if xmp_enabled and xmp_summary.embedded_written:
                self._refresh_written_cache(analyses, xmp_summary.embedded_written, temp_dir)
                stage_done("Проверка пикселей и актуализация кэша после XMP")
            provisional_csv = None
            if csv_enabled:
                if references_dir is None and workflow is not None:
                    provisional_csv = output_csv.with_name(output_csv.stem + '_unconfirmed.csv')
                    # Always refresh an existing report, even when there are no
                    # tentative observations this time; do not leave stale IDs.
                    if provisional_rows or provisional_csv.exists():
                        self._write_csv_atomic(provisional_csv,
                            CSV_UNCONFIRMED_HEADER,
                            sorted(provisional_rows, key=lambda row: (row[0].casefold(), row[3].casefold())))
                    else:
                        provisional_csv = None
                rows = match_rows
                header = ["Идентификатор цели", "номер фото с этой целью", "Исходный файл"]
                if workflow is not None:
                    header += ["Лучший в серии для этого человека", "Замечания к качеству"]
                    rows = [row + ["да" if (row[0], row[2]) in best_pairs else "",
                            "; ".join(identity_details[(row[0], row[2])][2].quality_reasons)] for row in match_rows]
                self._write_csv_atomic(output_csv, header, rows)
                if details_enabled:
                    rejected_csv = output_csv.with_name(output_csv.stem + "_rejected.csv")
                    review_csv = output_csv.with_name(output_csv.stem + "_review.csv")
                    self._write_csv_atomic(rejected_csv,
                        CSV_REJECTED_HEADER, rejected_rows)
                    self._write_csv_atomic(review_csv,
                        CSV_REVIEW_HEADER, reviews)
                self._remove_obsolete_csv(output_csv, {best_csv, provisional_csv, rejected_csv, review_csv})
            stage_done("Запись CSV")
            transfer_summary = None
            if workflow is not None and workflow.output == 'folders':
                output_people = defaultdict(set)
                for person, _photo_id, relative in match_rows:
                    output_people[photos_dir / relative].add(person)
                blocked = set()
                if xmp_enabled and xmp_failed:
                    # Never move a file whose requested metadata update failed.
                    blocked = xmp_summary.errors
                self.log('Раскладка фотографий и XMP по папкам людей…')
                transfer_summary = export_people(output_people, photos_dir, workflow.destination,
                    move=workflow.transfer == 'move', all_photos=photo_paths,
                    protected_roots=(references_dir,) if references_dir is not None else (),
                    blocked=blocked, cancel=self._check_cancel, log=self.log, progress=self.progress)
            stage_done("Копирование или перемещение")
            if reviews and review_csv is None:
                self.log('Фотографии для проверки (CSV-отчёт выключен):')
                for row in reviews:
                    self.log(f"  {row[1]}: {row[6]}")

        stage_done("Диагностика и завершение")
        self.log(f"Время обработки: {perf_counter()-started:.3f} с")
        found_people = len({person for people in metadata_people.values() for person in people})
        review_photos = len({row[1] for row in reviews})
        self.log(f"Распознавание: людей={found_people}; лиц обнаружено={detected_faces}; "
                 f"определено={identified_faces}; не определено={detected_faces - identified_faces}; "
                 f"фото для проверки={review_photos}." + (f" Отчёт: {review_csv}" if review_csv else " Подробности в журнале."))
        return RunSummary(
            detected_faces=detected_faces,
            identified_faces=identified_faces,
            unidentified_faces=detected_faces - identified_faces,
            found_people=found_people,
            review_photos=review_photos,
            discovery_status=references_dir is None and workflow is not None,
            rare_people=sum(discovery_statuses[n] == 'rare' for n in provisional_ids),
            unconfirmed_people=sum(discovery_statuses[n] == 'unconfirmed' for n in provisional_ids),
            provisional_faces=provisional_faces,
            provisional_csv=provisional_csv,
            reference_ids=len(references.person_ids),
            reference_files=references.file_count,
            photo_count=len(photo_paths),
            matched_pairs=len(match_rows),
            rejected_pairs=len(rejected_rows),
            review_rows=len(reviews),
            output_csv=output_csv if csv_enabled else None,
            rejected_csv=rejected_csv,
            review_csv=review_csv,
            best_csv=best_csv,
            best_series_count=best_series_count,
            xmp_written=xmp_written,
            xmp_unchanged=xmp_unchanged,
            xmp_failed=xmp_failed,
            xmp_enabled=xmp_enabled,
            file_copies=transfer_summary.copies if transfer_summary else 0,
            completed_photos=transfer_summary.completed_photos if transfer_summary else 0,
            no_match_photos=len({a.path for a in analyses} - set(metadata_people)),
            quality_excluded_photos=len({relative for _, relative in identity_details} - {row[2] for row in match_rows}),
            unreadable_photos=len(failed_analyses),
            metadata_blocked=transfer_summary.metadata_blocked if transfer_summary else 0,
            transfer_errors=transfer_summary.transfer_errors if transfer_summary else 0,
            file_moves=transfer_summary.moved if transfer_summary else 0,
            file_errors=transfer_summary.failed if transfer_summary else 0,
            destination=workflow.destination if workflow is not None and workflow.output == 'folders' else None,
            transfer_journal=transfer_summary.journal if transfer_summary else None,
        )
