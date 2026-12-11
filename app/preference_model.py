from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np


PREFERENCE_MODES = {"public", "personal", "combined"}


class PublicPortraitPreferenceScorer:
    MODEL_NAME = "beauty_resnet.caffemodel"
    PROTO_NAME = "beauty_resnet.prototxt"
    SOURCE_NAME = "HowCuteAmI beauty ResNet-18 / SCUT-FBP5500 reference"

    def __init__(self, model_dir: Path, raw_min: float = 1.0, raw_max: float = 5.0):
        self.model_dir = Path(model_dir)
        self.model_path = self.model_dir / self.MODEL_NAME
        self.proto_path = self.model_dir / self.PROTO_NAME
        missing = [path.name for path in (self.model_path, self.proto_path) if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "Portrait preference model is incomplete: missing "
                + ", ".join(missing)
                + ". Run install.bat to restore it."
            )
        self.raw_min = float(raw_min)
        self.raw_max = float(raw_max)
        if self.raw_max <= self.raw_min:
            self.raw_min, self.raw_max = 1.0, 5.0
        try:
            self.net = cv2.dnn.readNetFromCaffe(str(self.proto_path), str(self.model_path))
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load portrait preference model from {self.model_dir}: {exc}"
            ) from exc

    @property
    def backend_name(self) -> str:
        return self.SOURCE_NAME

    def score_face(self, face_rgb: np.ndarray) -> tuple[float, float]:
        bgr = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2BGR)
        interpolation = cv2.INTER_AREA if max(bgr.shape[:2]) >= 224 else cv2.INTER_CUBIC
        face = cv2.resize(bgr, (224, 224), interpolation=interpolation)
        blob = cv2.dnn.blobFromImage(
            face,
            scalefactor=1.0 / 255.0,
            size=(224, 224),
            mean=(104.0, 117.0, 123.0),
            swapRB=False,
            crop=False,
        )
        self.net.setInput(blob)
        output = np.asarray(self.net.forward(), dtype=np.float32).reshape(-1)
        if output.size == 0:
            raise RuntimeError("Portrait preference model returned an empty output")
        raw = float(output[0])
        if not math.isfinite(raw):
            raise RuntimeError(f"Portrait preference model returned a non-finite score: {raw}")
        normalized = (raw - self.raw_min) / (self.raw_max - self.raw_min)
        return max(0.0, min(1.0, normalized)), raw


class PersonalPreferenceScorer:
    """Inference wrapper for the personal ONNX exported by Group Face Picker."""

    MODEL_NAME = "personal_preference.onnx"
    META_NAME = "personal_preference.json"
    SOURCE_NAME = "Group Face Picker personal preference model"

    def __init__(self, model_dir: Path, model_path=None):
        self.model_dir = Path(model_dir)
        self.model_path = Path(model_path) if model_path else self.model_dir / self.MODEL_NAME
        self.meta_path = self.model_dir / self.META_NAME
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Personal preference model not found: {self.model_path}")
        try:
            import onnxruntime as ort

            self.session = ort.InferenceSession(
                str(self.model_path), providers=["CPUExecutionProvider"]
            )
        except Exception as exc:
            raise RuntimeError(f"Could not load personal preference model: {exc}") from exc
        inputs = self.session.get_inputs()
        if len(inputs) != 1:
            raise RuntimeError("Personal preference model must have exactly one input")
        self.input_name = str(inputs[0].name or "image")

        # Reject an incompatible ONNX before a shoot begins. The Group Face
        # Picker exporter uses NCHW RGB float32 224x224 with a dynamic batch.
        try:
            # Batch=2 deliberately verifies the dynamic batch contract used by
            # Group Face Picker exports; otherwise a fixed-batch foreign ONNX
            # would fail only halfway through a real group shoot.
            probe = np.zeros((2, 3, 224, 224), dtype=np.float32)
            output = np.asarray(
                self.session.run(None, {self.input_name: probe})[0], dtype=np.float32
            ).reshape(-1)
            if output.size != 2 or not all(math.isfinite(float(v)) for v in output):
                raise RuntimeError(f"invalid probe output: {output!r}")
        except Exception as exc:
            raise RuntimeError(f"Personal preference model failed startup inference: {exc}") from exc

    @property
    def backend_name(self) -> str:
        return self.SOURCE_NAME

    def score_faces(self, faces_rgb: list[np.ndarray]) -> list[float]:
        if not faces_rgb:
            return []
        rows: list[np.ndarray] = []
        for face_rgb in faces_rgb:
            interpolation = cv2.INTER_AREA if max(face_rgb.shape[:2]) >= 224 else cv2.INTER_CUBIC
            face = cv2.resize(face_rgb, (224, 224), interpolation=interpolation)
            arr = np.asarray(face, dtype=np.float32) / 255.0
            rows.append(np.transpose(arr, (2, 0, 1)))
        batch = np.stack(rows, axis=0)
        output = np.asarray(
            self.session.run(None, {self.input_name: batch})[0], dtype=np.float32
        ).reshape(-1)
        if output.size != len(faces_rgb):
            raise RuntimeError(
                f"Personal preference model returned {output.size} scores for batch of {len(faces_rgb)}"
            )
        result: list[float] = []
        for value in output:
            score = float(value)
            if not math.isfinite(score):
                raise RuntimeError("Personal preference model returned a non-finite score")
            result.append(max(0.0, min(1.0, score)))
        return result


class PortraitPreferenceScorer:
    """Optional portrait-preference ensemble used by Photo Select AI.

    ``public`` preserves the historical FBP behavior. ``personal`` uses the
    personal ONNX from Group Face Picker and falls back to public FBP if that
    optional file is absent/unloadable. ``combined`` evaluates both and gives
    them equal weight; if only one backend is available, it is used alone.

    Public and personal outputs are both mapped to 0..1. Group mode later
    normalizes this effective score within each PersonTrack, so scores of
    different people are still never compared directly.
    """

    def __init__(self, model_dir: Path, config: dict, section: str = "group"):
        self.section_name = str(section or "group").lower()
        self.mode_cfg = config.get(self.section_name, {})
        self.analysis_cfg = config.get("analysis", {})
        self.model_dir = Path(model_dir)
        self.personal_dir = self.model_dir.parent / "personal_preference"
        requested = str(self.analysis_cfg.get("portrait_preference_model", "public") or "public").strip().lower()
        self.requested_mode = requested if requested in PREFERENCE_MODES else "public"
        self.effective_mode = "off"
        self.notice = ""
        self.public: PublicPortraitPreferenceScorer | None = None
        self.personal: PersonalPreferenceScorer | None = None
        self.public_error = ""
        self.personal_error = ""

        self.min_face_px = max(24, int(self.mode_cfg.get("portrait_preference_min_face_px", 48)))
        self.padding = max(
            0.0,
            min(0.30, float(self.mode_cfg.get("portrait_preference_crop_padding", 0.0))),
        )
        raw_min = float(self.mode_cfg.get("portrait_preference_raw_min", 1.0))
        raw_max = float(self.mode_cfg.get("portrait_preference_raw_max", 5.0))

        need_public = self.requested_mode in {"public", "combined"}
        need_personal = self.requested_mode in {"personal", "combined"}

        if need_personal:
            try:
                self.personal = PersonalPreferenceScorer(self.personal_dir, config.get("personal_path"))
            except Exception as exc:
                self.personal_error = str(exc)

        # Personal-only intentionally falls back to the established public FBP
        # when the user's optional model is not present. That keeps an existing
        # workflow functional after moving/renaming the program folder.
        if need_public or (self.requested_mode == "personal" and self.personal is None):
            try:
                self.public = PublicPortraitPreferenceScorer(self.model_dir, raw_min, raw_max)
            except Exception as exc:
                self.public_error = str(exc)

        if self.requested_mode == "public":
            if self.public is not None:
                self.effective_mode = "public"
        elif self.requested_mode == "personal":
            if self.personal is not None:
                self.effective_mode = "personal"
            elif self.public is not None:
                self.effective_mode = "public"
                self.notice = "Личная модель не найдена или не загрузилась — используется публичная FBP."
        else:  # combined
            if self.public is not None and self.personal is not None:
                self.effective_mode = "combined"
            elif self.personal is not None:
                self.effective_mode = "personal"
                self.notice = "Публичная FBP недоступна — используется только личная модель."
            elif self.public is not None:
                self.effective_mode = "public"
                self.notice = "Личная модель не найдена или не загрузилась — используется только публичная FBP."

        if self.effective_mode == "off":
            parts = []
            if self.personal_error:
                parts.append("personal: " + self.personal_error)
            if self.public_error:
                parts.append("public: " + self.public_error)
            raise RuntimeError("No portrait-preference backend is available" + (": " + "; ".join(parts) if parts else ""))

        # Probe the actual requested/effective path once. Caffe may defer some
        # errors until forward(); personal ONNX is already probed in its loader.
        if self.public is not None:
            try:
                probe = np.full((224, 224, 3), 128, dtype=np.uint8)
                normalized, raw = self.public.score_face(probe)
                if not math.isfinite(raw) or not (0.0 <= normalized <= 1.0):
                    raise RuntimeError(
                        f"invalid public probe output: raw={raw!r}, normalized={normalized!r}"
                    )
            except Exception as exc:
                # If combined/personal fallback has a healthy personal model,
                # discard only the broken public backend instead of disabling
                # preference ranking for the entire shoot.
                self.public_error = str(exc)
                self.public = None
                if self.personal is not None:
                    self.effective_mode = "personal"
                    self.notice = "Публичная FBP повреждена или несовместима — используется только личная модель."
                else:
                    raise RuntimeError(f"Portrait preference model failed startup inference: {exc}") from exc

    @property
    def backend_name(self) -> str:
        if self.effective_mode == "combined":
            return "public FBP + personal preference"
        if self.effective_mode == "personal":
            return self.personal.backend_name if self.personal is not None else "personal preference"
        return self.public.backend_name if self.public is not None else "public FBP"

    def _public_crop(self, rgb: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray | None:
        if rgb is None or rgb.ndim != 3 or rgb.shape[2] < 3:
            return None
        x1, y1, x2, y2 = bbox
        if min(x2 - x1, y2 - y1) < self.min_face_px:
            return None
        crop = _square_crop(rgb, bbox, self.padding)
        if crop.size == 0 or min(crop.shape[:2]) < self.min_face_px:
            return None
        return crop

    def _personal_crop(self, rgb: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray | None:
        """Match Group Face Picker's training-preview geometry.

        GFP trains on a 1.55x square around the detector box, shifted very
        slightly upward, with dark padding outside the source image. Keeping
        that framing here matters more than matching its intermediate JPEG.
        """
        if rgb is None or rgb.ndim != 3 or rgb.shape[2] < 3:
            return None
        x1, y1, x2, y2 = bbox
        bw = max(1.0, float(x2 - x1))
        bh = max(1.0, float(y2 - y1))
        if min(bw, bh) < self.min_face_px:
            return None
        side = max(bw, bh) * 1.55
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        left = int(round(cx - side * 0.5))
        top = int(round(cy - side * 0.52))
        right = int(round(cx + side * 0.5))
        bottom = int(round(cy + side * 0.48))
        out_w = max(1, right - left)
        out_h = max(1, bottom - top)
        crop = np.full((out_h, out_w, 3), 25, dtype=rgb.dtype)
        src_left = max(0, left)
        src_top = max(0, top)
        src_right = min(rgb.shape[1], right)
        src_bottom = min(rgb.shape[0], bottom)
        if src_right <= src_left or src_bottom <= src_top:
            return None
        dst_left = src_left - left
        dst_top = src_top - top
        crop[dst_top:dst_top + (src_bottom - src_top), dst_left:dst_left + (src_right - src_left)] = (
            rgb[src_top:src_bottom, src_left:src_right, :3]
        )
        return crop

    def score_many(
        self,
        rgb: np.ndarray,
        bboxes: list[tuple[int, int, int, int]],
    ) -> list[dict[str, Any]]:
        """Score many faces while batching the personal ONNX backend."""
        result = [
            {
                "score": 0.50,
                "raw": 0.0,
                "reliable": False,
                "public_score": 0.50,
                "public_reliable": False,
                "personal_score": 0.50,
                "personal_reliable": False,
                "effective_mode": self.effective_mode,
            }
            for _ in bboxes
        ]
        public_crops: list[np.ndarray | None] = (
            [self._public_crop(rgb, bbox) for bbox in bboxes]
            if self.public is not None else [None] * len(bboxes)
        )
        personal_crops: list[np.ndarray | None] = (
            [self._personal_crop(rgb, bbox) for bbox in bboxes]
            if self.personal is not None else [None] * len(bboxes)
        )

        if self.public is not None:
            for index, crop in enumerate(public_crops):
                if crop is None:
                    continue
                public_score, public_raw = self.public.score_face(crop)
                item = result[index]
                item["public_score"] = public_score
                item["public_raw"] = public_raw
                item["public_reliable"] = True

        if self.personal is not None:
            valid_indices = [index for index, crop in enumerate(personal_crops) if crop is not None]
            if valid_indices:
                personal_scores = self.personal.score_faces(
                    [personal_crops[index] for index in valid_indices if personal_crops[index] is not None]
                )
                for index, score in zip(valid_indices, personal_scores):
                    item = result[index]
                    item["personal_score"] = score
                    item["personal_raw"] = score
                    item["personal_reliable"] = True

        for item in result:
            public_ok = bool(item["public_reliable"])
            personal_ok = bool(item["personal_reliable"])
            if self.effective_mode == "combined" and public_ok and personal_ok:
                item["score"] = 0.5 * (float(item["public_score"]) + float(item["personal_score"]))
                item["raw"] = item["score"]
                item["reliable"] = True
            elif self.effective_mode == "personal" and personal_ok:
                item["score"] = float(item["personal_score"])
                item["raw"] = float(item.get("personal_raw", item["personal_score"]))
                item["reliable"] = True
            elif self.effective_mode == "public" and public_ok:
                item["score"] = float(item["public_score"])
                item["raw"] = float(item.get("public_raw", item["public_score"]))
                item["reliable"] = True
            elif public_ok:
                item["score"] = float(item["public_score"])
                item["raw"] = float(item.get("public_raw", item["public_score"]))
                item["reliable"] = True
                item["effective_mode"] = "public"
            elif personal_ok:
                item["score"] = float(item["personal_score"])
                item["raw"] = float(item.get("personal_raw", item["personal_score"]))
                item["reliable"] = True
                item["effective_mode"] = "personal"
        return result

    def score(
        self,
        rgb: np.ndarray,
        bbox: tuple[int, int, int, int],
    ) -> tuple[float, float, bool]:
        """Backward-compatible single-face API used by self-tests."""
        item = self.score_many(rgb, [bbox])[0]
        return float(item["score"]), float(item["raw"]), bool(item["reliable"])


def _square_crop(
    image: np.ndarray,
    bbox: tuple[int, int, int, int],
    padding: float,
) -> np.ndarray:
    """Square a detector box around its centre and clip it to the image."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    side = max(1.0, float(max(x2 - x1, y2 - y1))) * (1.0 + 2.0 * padding)
    sx1 = max(0, int(math.floor(cx - side * 0.5)))
    sy1 = max(0, int(math.floor(cy - side * 0.5)))
    sx2 = min(w, int(math.ceil(cx + side * 0.5)))
    sy2 = min(h, int(math.ceil(cy + side * 0.5)))
    if sx2 <= sx1 or sy2 <= sy1:
        return image[0:0, 0:0]
    return image[sy1:sy2, sx1:sx2]



class PreferenceError(RuntimeError):
    pass


class PreferenceModel:
    def __init__(self, mode, personal_path, log):
        root = Path(__file__).resolve().parents[1] / "models" / "portrait_preference"
        self.model = PortraitPreferenceScorer(root, {
            "analysis": {"portrait_preference_model": mode}, "personal_path": personal_path,
        })
        self.lock = threading.Lock()
        if self.model.notice:
            log(self.model.notice)
        log("Оценка дублей: " + self.model.backend_name)

    def score_records(self, image, records):
        rgb = image[:, :, ::-1]
        for offset in range(0, len(records), 16):
            chunk = records[offset:offset+16]
            with self.lock:
                scores = self.model.score_many(rgb, [r.bbox for r in chunk])
            for record, item in zip(chunk, scores):
                if item["reliable"]:
                    record.preference_score = item["score"]
