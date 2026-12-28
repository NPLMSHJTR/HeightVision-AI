"""Multi-backend human detector with real latency and CUDA VRAM telemetry.

Supported models:
- yolo11n / yolo11m (Ultralytics YOLO11)
- rtdetr_l (Ultralytics RT-DETR)
- rtdetr_hf (HuggingFace PekingU/rtdetr_r50vd)
- opencv_hog (CPU fallback for lightweight local environments without heavy weights)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from heightvision_core.schemas import BBox


@dataclass
class DetectionBatchResult:
    model_name: str
    backend: str
    device: str
    boxes: List[BBox] = field(default_factory=list)
    latency_ms: float = 0.0
    peak_vram_mb: float = 0.0
    crowd_overlap_ratio: float = 0.0
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "backend": self.backend,
            "device": self.device,
            "num_persons": len(self.boxes),
            "boxes": [b.to_dict() for b in self.boxes],
            "latency_ms": round(self.latency_ms, 2),
            "peak_vram_mb": round(self.peak_vram_mb, 2),
            "crowd_overlap_ratio": round(self.crowd_overlap_ratio, 4),
            "warnings": list(self.warnings),
        }


def compute_iou(a: BBox, b: BBox) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = a.area + b.area - inter
    return float(inter / union) if union > 1e-6 else 0.0


def _compute_crowd_overlap(boxes: List[BBox]) -> float:
    if len(boxes) < 2:
        return 0.0
    max_overlaps = []
    for i, bi in enumerate(boxes):
        best = 0.0
        for j, bj in enumerate(boxes):
            if i != j:
                best = max(best, compute_iou(bi, bj))
        max_overlaps.append(best)
    return float(np.mean(max_overlaps))


def _resolve_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _reset_vram_stats(device: str) -> None:
    if device.startswith("cuda"):
        try:
            import torch
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass


def _read_peak_vram_mb(device: str) -> float:
    if device.startswith("cuda"):
        try:
            import torch
            torch.cuda.synchronize()
            return float(torch.cuda.max_memory_allocated() / (1024 * 1024))
        except Exception:
            pass
    return 0.0


class PersonDetector:
    """Unified multi-architecture human detector (YOLO11, RT-DETR, OpenCV HOG)."""

    MODEL_SPECS: Dict[str, Tuple[str, str]] = {
        "yolo11n": ("ultralytics_yolo", "yolo11n.pt"),
        "yolo11s": ("ultralytics_yolo", "yolo11s.pt"),
        "yolo11m": ("ultralytics_yolo", "yolo11m.pt"),
        "rtdetr_l": ("ultralytics_rtdetr", "rtdetr-l.pt"),
        "rtdetr_x": ("ultralytics_rtdetr", "rtdetr-x.pt"),
        "rtdetr_hf": ("hf_rtdetr", "PekingU/rtdetr_r50vd"),
        "opencv_hog": ("opencv_hog", "HOGDescriptor_DefaultPeopleDetector"),
    }

    def __init__(
        self,
        model_name: str = "yolo11n",
        device: str = "auto",
        conf_threshold: float = 0.30,
        iou_threshold: float = 0.45,
        allow_fallback: bool = True,
    ) -> None:
        self.requested_model = model_name
        self.model_name = model_name
        self.device = _resolve_device(device)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.allow_fallback = allow_fallback
        self.backend = ""
        self._model: Any = None
        self._processor: Any = None
        self._load_warnings: List[str] = []
        self._load_model()

    def _load_model(self) -> None:
        backend, weights = self.MODEL_SPECS.get(self.model_name, ("ultralytics_yolo", self.model_name))
        try:
            if backend == "ultralytics_yolo":
                from ultralytics import YOLO
                self._model = YOLO(weights)
                self.backend = backend
                return
            if backend == "ultralytics_rtdetr":
                from ultralytics import RTDETR
                self._model = RTDETR(weights)
                self.backend = backend
                return
            if backend == "hf_rtdetr":
                import torch
                from transformers import AutoImageProcessor, RTDetrForObjectDetection
                self._processor = AutoImageProcessor.from_pretrained(weights)
                self._model = RTDetrForObjectDetection.from_pretrained(weights).to(self.device)
                self._model.eval()
                self.backend = backend
                return
            if backend == "opencv_hog":
                self._init_hog()
                return
        except Exception as exc:
            if not self.allow_fallback:
                raise RuntimeError(f"Failed to load detector '{self.model_name}': {exc}") from exc
            self._load_warnings.append(
                f"Detector '{self.model_name}' unavailable ({exc}); fell back to opencv_hog."
            )
            self.model_name = "opencv_hog"
            self.device = "cpu"
            self._init_hog()

    def _init_hog(self) -> None:
        if hasattr(cv2, "HOGDescriptor") and hasattr(cv2, "HOGDescriptor_getDefaultPeopleDetector"):
            hog = cv2.HOGDescriptor()
            hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
            self._model = hog
            self.backend = "opencv_hog"
        else:
            # OpenCV 5.x removed legacy HOGDescriptor; use contour-based fallback with clear warning
            self._model = None
            self.backend = "opencv_contour_fallback"
            self._load_warnings.append(
                "cv2.HOGDescriptor unavailable in this OpenCV build (e.g. OpenCV 5.x); using lightweight contour fallback."
            )

    def detect(self, image_bgr: np.ndarray) -> DetectionBatchResult:
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty.")

        h, w = image_bgr.shape[:2]
        _reset_vram_stats(self.device)
        t0 = time.perf_counter()
        boxes: List[BBox] = []
        warnings = list(self._load_warnings)

        if self.backend in ("ultralytics_yolo", "ultralytics_rtdetr"):
            results = self._model.predict(
                source=image_bgr,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                classes=[0],  # COCO class 0 = person
                device=0 if self.device == "cuda" else "cpu",
                verbose=False,
            )
            if results and results[0].boxes is not None:
                xyxy = results[0].boxes.xyxy.detach().cpu().numpy()
                confs = results[0].boxes.conf.detach().cpu().numpy()
                for box, conf in zip(xyxy, confs):
                    boxes.append(
                        BBox(
                            x1=float(np.clip(box[0], 0, w - 1)),
                            y1=float(np.clip(box[1], 0, h - 1)),
                            x2=float(np.clip(box[2], 0, w - 1)),
                            y2=float(np.clip(box[3], 0, h - 1)),
                            confidence=float(conf),
                            label="person",
                            model_name=self.model_name,
                        )
                    )

        elif self.backend == "hf_rtdetr":
            import torch
            from PIL import Image

            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            inputs = self._processor(images=pil_img, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self._model(**inputs)
            target_sizes = torch.tensor([[h, w]], device=self.device)
            post = self._processor.post_process_object_detection(
                outputs, target_sizes=target_sizes, threshold=self.conf_threshold
            )[0]
            id2label = self._model.config.id2label
            for score, label_id, box in zip(post["scores"], post["labels"], post["boxes"]):
                lbl = str(id2label.get(int(label_id), "")).lower()
                if lbl == "person":
                    b = box.detach().cpu().numpy()
                    boxes.append(
                        BBox(
                            x1=float(np.clip(b[0], 0, w - 1)),
                            y1=float(np.clip(b[1], 0, h - 1)),
                            x2=float(np.clip(b[2], 0, w - 1)),
                            y2=float(np.clip(b[3], 0, h - 1)),
                            confidence=float(score),
                            label="person",
                            model_name=self.model_name,
                        )
                    )

        elif self.backend == "opencv_hog":
            scale = 1.0
            proc = image_bgr
            if max(h, w) > 960:
                scale = 960.0 / max(h, w)
                proc = cv2.resize(image_bgr, (int(w * scale), int(h * scale)))
            rects, weights = self._model.detectMultiScale(
                proc, winStride=(6, 6), padding=(8, 8), scale=1.04
            )
            raw_boxes: List[BBox] = []
            for (rx, ry, rw, rh), weight in zip(rects, weights):
                conf = float(1.0 / (1.0 + np.exp(-float(weight))))
                if conf >= max(0.35, self.conf_threshold):
                    raw_boxes.append(
                        BBox(
                            x1=float(np.clip(rx / scale, 0, w - 1)),
                            y1=float(np.clip(ry / scale, 0, h - 1)),
                            x2=float(np.clip((rx + rw) / scale, 0, w - 1)),
                            y2=float(np.clip((ry + rh) / scale, 0, h - 1)),
                            confidence=conf,
                            label="person",
                            model_name="opencv_hog",
                        )
                    )
            boxes = _nms_boxes(raw_boxes, self.iou_threshold)

        elif self.backend == "opencv_contour_fallback":
            # Lightweight non-neural fallback for OpenCV 5.x smoke testing when no neural detector is loaded
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            bg_val = float(np.median(np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])))
            fg = (np.abs(gray.astype(np.float32) - bg_val) > 22.0).astype(np.uint8)
            fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                x, y, bw, bh = cv2.boundingRect(cnt)
                if bh >= 0.25 * h and bw >= 20 and 1.3 <= (bh / max(1, bw)) <= 5.5:
                    boxes.append(BBox(float(x), float(y), float(x + bw), float(y + bh), 0.45, "person", "opencv_contour_fallback"))

        # Sort left-to-right for deterministic person_id assignment
        boxes.sort(key=lambda b: (b.center[0], -b.area))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        peak_vram = _read_peak_vram_mb(self.device)

        return DetectionBatchResult(
            model_name=self.model_name,
            backend=self.backend,
            device=self.device,
            boxes=boxes,
            latency_ms=latency_ms,
            peak_vram_mb=peak_vram,
            crowd_overlap_ratio=_compute_crowd_overlap(boxes),
            warnings=warnings,
        )


def _nms_boxes(boxes: List[BBox], iou_threshold: float) -> List[BBox]:
    if not boxes:
        return []
    ordered = sorted(boxes, key=lambda b: b.confidence, reverse=True)
    kept: List[BBox] = []
    for cand in ordered:
        if all(compute_iou(cand, k) < iou_threshold for k in kept):
            kept.append(cand)
    return kept


def benchmark_detectors(
    images_bgr: List[np.ndarray],
    model_names: Optional[List[str]] = None,
    device: str = "auto",
) -> Dict[str, Any]:
    """Compare multiple detectors (YOLO11, RT-DETR, etc.) on latency, VRAM, and detection counts."""
    models = model_names or ["yolo11n", "yolo11m", "rtdetr_l"]
    report: Dict[str, Any] = {}
    for name in models:
        try:
            det = PersonDetector(model_name=name, device=device, allow_fallback=False)
            latencies, vrams, counts, overlaps = [], [], [], []
            # Warmup on first image
            if images_bgr:
                det.detect(images_bgr[0])
            for img in images_bgr:
                res = det.detect(img)
                latencies.append(res.latency_ms)
                vrams.append(res.peak_vram_mb)
                counts.append(len(res.boxes))
                overlaps.append(res.crowd_overlap_ratio)
            report[name] = {
                "status": "ok",
                "backend": det.backend,
                "device": det.device,
                "images_tested": len(images_bgr),
                "mean_latency_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
                "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
                "max_vram_mb": round(float(np.max(vrams)), 2) if vrams else 0.0,
                "total_persons_detected": int(np.sum(counts)),
                "mean_persons_per_image": round(float(np.mean(counts)), 2) if counts else 0.0,
                "mean_crowd_overlap": round(float(np.mean(overlaps)), 4) if overlaps else 0.0,
            }
        except Exception as exc:
            report[name] = {"status": "unavailable", "error": str(exc)}
    return report
