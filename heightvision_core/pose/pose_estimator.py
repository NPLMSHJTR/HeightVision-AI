"""Multi-model human pose estimation and anatomical posture analysis.

Supports:
- YOLO11-Pose (yolo11n_pose, yolo11m_pose via Ultralytics)
- RTMPose (rtmpose_m via rtmlib Wholebody/Body ONNXRuntime)
- ViTPose (vitpose_base via HuggingFace Transformers usyd-community/vitpose-base-simple)
- Geometric silhouette-based fallback (ONLY when heavy pose backends are unavailable locally;
  explicitly flagged with low confidence and warning)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from heightvision_core.detection.detector import compute_iou, _resolve_device, _reset_vram_stats, _read_peak_vram_mb
from heightvision_core.schemas import BBox, Keypoint2D, PoseAnalysisResult


COCO17_NAMES: List[str] = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

COCO17_SKELETON: List[Tuple[str, str]] = [
    ("nose", "left_eye"),
    ("nose", "right_eye"),
    ("left_eye", "left_ear"),
    ("right_eye", "right_ear"),
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
]

# Wholebody foot indices in COCO-WholeBody 133-keypoint layout (used by RTMPose Wholebody)
# Reference: Jin et al., ECCV 2020 "Whole-Body Human Pose Estimation in the Wild"
#   0-16: COCO-17 body keypoints
#   17-22: 6 foot keypoints (L/R big toe, small toe, heel)
#   23-90: 68 face landmarks (23+8=31 chin, 23+19=42 L-eyebrow-top, 23+24=47 R-eyebrow-top)
#   91-111: 21 left-hand landmarks; 112-132: 21 right-hand landmarks
WHOLEBODY_FOOT_INDICES: Dict[str, int] = {
    "left_big_toe": 17,
    "left_small_toe": 18,
    "left_heel": 19,
    "right_big_toe": 20,
    "right_small_toe": 21,
    "right_heel": 22,
}

WHOLEBODY_FACE_INDICES: Dict[str, int] = {
    "face_chin": 31,          # 68-pt face index 8 (menton / chin bottom) -> 23 + 8 = 31
    "left_eyebrow_top": 42,   # 68-pt face index 19 (left brow arch) -> 23 + 19 = 42
    "right_eyebrow_top": 47,  # 68-pt face index 24 (right brow arch) -> 23 + 24 = 47
}

WHOLEBODY133_SCHEMA: Dict[str, Any] = {
    "format": "COCO-WholeBody-133",
    "total_keypoints": 133,
    "body_range": (0, 16),
    "foot_range": (17, 22),
    "face_range": (23, 90),
    "left_hand_range": (91, 111),
    "right_hand_range": (112, 132),
    "body_indices": {name: idx for idx, name in enumerate(COCO17_NAMES)},
    "foot_indices": dict(WHOLEBODY_FOOT_INDICES),
    "face_indices": dict(WHOLEBODY_FACE_INDICES),
}

WHOLEBODY_KEYPOINT_MAP: Dict[str, int] = {
    **{name: idx for idx, name in enumerate(COCO17_NAMES)},
    **WHOLEBODY_FOOT_INDICES,
    **WHOLEBODY_FACE_INDICES,
}


def validate_wholebody_index_mapping(num_keypoints: int) -> Dict[str, Any]:
    """Explicitly verify that a pose output array matches COCO-WholeBody-133 index layout.

    Never blindly assume COCO-17 and WholeBody indices match without checking array dimensionality.
    """
    n = int(num_keypoints)
    is_wholebody133 = n == 133
    has_foot_kps = n >= 23
    has_face_kps = n >= 91
    body_overlap_ok = all(WHOLEBODY_KEYPOINT_MAP[name] == idx for idx, name in enumerate(COCO17_NAMES))
    foot_disjoint_ok = all(17 <= idx <= 22 for idx in WHOLEBODY_FOOT_INDICES.values())
    face_disjoint_ok = all(23 <= idx <= 90 for idx in WHOLEBODY_FACE_INDICES.values())
    return {
        "num_keypoints": n,
        "schema": "COCO-WholeBody-133" if is_wholebody133 else ("COCO-17" if n == 17 else f"custom_{n}"),
        "is_wholebody133": is_wholebody133,
        "has_foot_keypoints": has_foot_kps,
        "has_face_keypoints": has_face_kps,
        "body_index_aligned": body_overlap_ok,
        "foot_indices_valid": has_foot_kps and foot_disjoint_ok,
        "face_indices_valid": has_face_kps and face_disjoint_ok,
    }


def extract_wholebody_keypoints(
    pts: np.ndarray,
    scores: np.ndarray,
    include_foot: bool = True,
    include_face: bool = True,
    vis_thresh: float = 0.30,
) -> Dict[str, Keypoint2D]:
    """Extract verified COCO-17 + WholeBody foot (17-22) + cranial face anchors (31, 42, 47)."""
    n_kps = len(pts)
    kdict: Dict[str, Keypoint2D] = {}
    for i, name in enumerate(COCO17_NAMES):
        if i < n_kps:
            c = float(np.clip(scores[i], 0.0, 1.0))
            kdict[name] = Keypoint2D(name, float(pts[i][0]), float(pts[i][1]), c, visible=c >= vis_thresh)
    if include_foot and n_kps >= 23:
        for fname, fidx in WHOLEBODY_FOOT_INDICES.items():
            c = float(np.clip(scores[fidx], 0.0, 1.0))
            kdict[fname] = Keypoint2D(fname, float(pts[fidx][0]), float(pts[fidx][1]), c, visible=c >= vis_thresh)
    if include_face and n_kps >= 91:
        for fname, fidx in WHOLEBODY_FACE_INDICES.items():
            c = float(np.clip(scores[fidx], 0.0, 1.0))
            kdict[fname] = Keypoint2D(fname, float(pts[fidx][0]), float(pts[fidx][1]), c, visible=c >= vis_thresh)
    return kdict


@dataclass
class PoseBatchResult:
    model_name: str
    backend: str
    device: str
    poses: List[PoseAnalysisResult] = field(default_factory=list)
    latency_ms: float = 0.0
    peak_vram_mb: float = 0.0
    execution_provider: str = ""
    routing_summary: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


def check_onnxruntime_cuda_ep() -> Tuple[bool, List[str]]:
    """Verify whether ONNX Runtime genuinely has CUDAExecutionProvider available (never guess!).

    Calls `ort.preload_dlls()` when present (for PyTorch/CUDA 12-13 shared libraries on Linux/Colab).
    """
    try:
        try:
            import torch  # noqa: F401 - ensures bundled NVIDIA CUDA/cuDNN libs are loaded first
        except Exception:
            pass
        import onnxruntime as ort
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass
        provs = list(ort.get_available_providers())
        return ("CUDAExecutionProvider" in provs), provs
    except Exception:
        return False, []


def inspect_rtmlib_active_providers(rtm_model: Any) -> List[str]:
    """Read actual active ExecutionProviders directly from rtmlib's inner ONNX InferenceSession(s)."""
    active: List[str] = []
    candidates: List[Any] = [rtm_model]
    for attr in ("pose_model", "det_model", "body", "wholebody", "pose", "det"):
        sub = getattr(rtm_model, attr, None)
        if sub is not None:
            candidates.append(sub)
    if hasattr(rtm_model, "__dict__"):
        for val in rtm_model.__dict__.values():
            if val is not None and val not in candidates:
                candidates.append(val)
    for obj in candidates:
        sess = obj if hasattr(obj, "get_providers") else getattr(obj, "session", None)
        if sess is not None and hasattr(sess, "get_providers"):
            try:
                for p in sess.get_providers():
                    if str(p) not in active:
                        active.append(str(p))
            except Exception:
                pass
    return active


def _angle_between_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_val = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(math.degrees(math.acos(cos_val)))


def _midpoint(kps: Dict[str, Keypoint2D], a: str, b: str, min_conf: float = 0.25) -> Optional[np.ndarray]:
    ka, kb = kps.get(a), kps.get(b)
    pts = []
    if ka and ka.confidence >= min_conf:
        pts.append(np.array([ka.x, ka.y], dtype=np.float64))
    if kb and kb.confidence >= min_conf:
        pts.append(np.array([kb.x, kb.y], dtype=np.float64))
    if not pts:
        return None
    return np.mean(pts, axis=0)


def analyze_posture_and_occlusion(
    keypoints: Dict[str, Keypoint2D],
    model_name: str,
    box: Optional[BBox] = None,
    mask: Optional[np.ndarray] = None,
    conf_thresh: float = 0.30,
) -> PoseAnalysisResult:
    """Analyze body regions, posture state (standing/bending/tiptoe/crouching/sitting), and occlusion."""
    notes: List[str] = []
    core_kps = [keypoints[n] for n in COCO17_NAMES if n in keypoints]
    mean_conf = float(np.mean([k.confidence for k in core_kps])) if core_kps else 0.0

    visible_count = sum(1 for k in core_kps if k.confidence >= conf_thresh)
    occlusion_ratio = float(1.0 - (visible_count / max(1, len(COCO17_NAMES))))
    if occlusion_ratio <= 0.12:
        occlusion_level = "none"
    elif occlusion_ratio <= 0.30:
        occlusion_level = "light"
    elif occlusion_ratio <= 0.55:
        occlusion_level = "moderate"
    else:
        occlusion_level = "heavy"

    head_names = ["nose", "left_eye", "right_eye", "left_ear", "right_ear"]
    head_visible = any(keypoints.get(n) and keypoints[n].confidence >= conf_thresh for n in head_names)
    feet_visible = any(
        keypoints.get(n) and keypoints[n].confidence >= conf_thresh
        for n in ["left_ankle", "right_ankle", "left_heel", "right_heel"]
    )

    sh_mid = _midpoint(keypoints, "left_shoulder", "right_shoulder", conf_thresh)
    hip_mid = _midpoint(keypoints, "left_hip", "right_hip", conf_thresh)
    knee_mid = _midpoint(keypoints, "left_knee", "right_knee", conf_thresh)
    ankle_mid = _midpoint(keypoints, "left_ankle", "right_ankle", conf_thresh)

    torso_angle_deg: Optional[float] = None
    if sh_mid is not None and hip_mid is not None:
        # Vector pointing upward from hip to shoulder vs vertical (0, -1)
        torso_vec = sh_mid - hip_mid
        torso_angle_deg = _angle_between_deg(torso_vec, np.array([0.0, -1.0]))

    # Compute bilateral knee flexion (180 deg = fully straight leg, 90 deg = right-angle bend)
    knee_angles: List[float] = []
    for side in ("left", "right"):
        hk = keypoints.get(f"{side}_hip")
        kk = keypoints.get(f"{side}_knee")
        ak = keypoints.get(f"{side}_ankle")
        if hk and kk and ak and min(hk.confidence, kk.confidence, ak.confidence) >= conf_thresh:
            v_thigh = np.array([hk.x - kk.x, hk.y - kk.y], dtype=np.float64)
            v_shin = np.array([ak.x - kk.x, ak.y - kk.y], dtype=np.float64)
            knee_angles.append(_angle_between_deg(v_thigh, v_shin))
    knee_flexion_deg = float(np.mean(knee_angles)) if knee_angles else None

    # Ratio checks for sitting/crouching/tiptoe
    torso_len = float(np.linalg.norm(sh_mid - hip_mid)) if (sh_mid is not None and hip_mid is not None) else None
    leg_vertical = float(ankle_mid[1] - hip_mid[1]) if (ankle_mid is not None and hip_mid is not None) else None
    thigh_vertical = float(knee_mid[1] - hip_mid[1]) if (knee_mid is not None and hip_mid is not None) else None

    posture = "unknown"
    posture_conf = 0.40
    posture_penalty_cm = 0.0
    suitable = True

    if sh_mid is not None and hip_mid is not None:
        # Check sitting / crouching first
        if knee_flexion_deg is not None and knee_flexion_deg < 125.0:
            if thigh_vertical is not None and torso_len and (thigh_vertical / max(1.0, torso_len)) < 0.35:
                posture = "sitting"
                posture_conf = 0.82
                suitable = False
                notes.append(f"检测到坐姿 (膝角约 {knee_flexion_deg:.1f}°)，无法直接测量站立身高。")
            else:
                posture = "crouching"
                posture_conf = 0.80
                suitable = False
                notes.append(f"检测到蹲姿/屈膝 (膝角约 {knee_flexion_deg:.1f}°)，站立身高会严重低估。")
        elif torso_len and leg_vertical is not None and (leg_vertical / max(1.0, torso_len)) < 0.95:
            posture = "sitting" if (thigh_vertical is not None and thigh_vertical < 0.35 * torso_len) else "crouching"
            posture_conf = 0.72
            suitable = False
            notes.append("下肢垂直跨度显著小于正常站立比例，疑似坐姿或蹲姿。")
        elif torso_angle_deg is not None and torso_angle_deg > 16.0:
            posture = "leaning_bending"
            posture_conf = 0.80
            suitable = False
            # Approximate vertical shortening due to forward/sideways torso lean (~50cm torso)
            posture_penalty_cm = float(52.0 * (1.0 - math.cos(math.radians(min(torso_angle_deg, 60.0)))))
            notes.append(f"检测到躯干倾斜/弯腰 (倾角 {torso_angle_deg:.1f}°)，可能导致身高低估约 {posture_penalty_cm:.1f}cm。")
        else:
            # Check tiptoe when wholebody heel/toe keypoints exist
            tiptoe_detected = False
            for side in ("left", "right"):
                heel = keypoints.get(f"{side}_heel")
                toe = keypoints.get(f"{side}_big_toe")
                if heel and toe and min(heel.confidence, toe.confidence) >= 0.35 and torso_len:
                    # Heel raised significantly above toe in image y
                    if (toe.y - heel.y) > 0.08 * torso_len:
                        tiptoe_detected = True
            if tiptoe_detected:
                posture = "tiptoe"
                posture_conf = 0.72
                suitable = False
                posture_penalty_cm = -4.5
                notes.append("检测到踮脚姿态（脚跟高于脚尖），可能导致站立身高高估。")
            else:
                posture = "standing_straight"
                posture_conf = float(np.clip(0.65 + 0.30 * mean_conf, 0.50, 0.96))
                if knee_flexion_deg is not None and knee_flexion_deg < 155.0:
                    notes.append(f"膝盖轻微弯曲 ({knee_flexion_deg:.1f}°)，存在轻度姿态误差。")
                    posture_penalty_cm = 1.5
    else:
        suitable = False
        notes.append("核心躯干关键点缺失，无法可靠判定站立姿态。")

    if not head_visible:
        notes.append("头部关键点不可见或置信度过低。")
    if not feet_visible:
        notes.append("踝部/足部关键点不可见，存在下肢遮挡或裁切。")

    return PoseAnalysisResult(
        keypoints=keypoints,
        model_name=model_name,
        mean_confidence=mean_conf,
        posture=posture,
        posture_confidence=posture_conf,
        posture_penalty_cm=posture_penalty_cm,
        torso_angle_deg=torso_angle_deg,
        knee_flexion_deg=knee_flexion_deg,
        head_visible=head_visible,
        feet_visible=feet_visible,
        occlusion_ratio=occlusion_ratio,
        occlusion_level=occlusion_level,
        is_suitable_for_standing_height=suitable,
        notes=notes,
    )


class PoseEstimator:
    """Unified pose estimator supporting YOLO11-pose, RTMPose (rtmlib), and ViTPose (HF)."""

    MODEL_SPECS: Dict[str, Tuple[str, str]] = {
        "yolo11n_pose": ("ultralytics_pose", "yolo11n-pose.pt"),
        "yolo11m_pose": ("ultralytics_pose", "yolo11m-pose.pt"),
        "rtmpose_m": ("rtmlib_wholebody", "balanced"),
        "rtmpose_body": ("rtmlib_body", "balanced"),
        "vitpose_base": ("hf_vitpose", "usyd-community/vitpose-base-simple"),
        "silhouette_prior_fallback": ("silhouette_fallback", "anatomical_prior"),
    }

    def __init__(
        self,
        model_name: str = "vitpose_base",
        device: str = "auto",
        allow_fallback: bool = True,
    ) -> None:
        self.requested_model = model_name
        self.model_name = model_name
        self.device = _resolve_device(device)
        self.allow_fallback = allow_fallback
        self.backend = ""
        self.execution_provider = "CUDA" if self.device == "cuda" else "CPU"
        self._model: Any = None
        self._processor: Any = None
        self._load_warnings: List[str] = []
        self._load_model()

    def _load_model(self) -> None:
        backend, weights = self.MODEL_SPECS.get(self.model_name, ("ultralytics_pose", self.model_name))
        try:
            if backend == "ultralytics_pose":
                from ultralytics import YOLO
                self._model = YOLO(weights)
                self.backend = backend
                self.execution_provider = "PyTorch-CUDA" if self.device == "cuda" else "PyTorch-CPU"
                return
            if backend in ("rtmlib_wholebody", "rtmlib_body"):
                from rtmlib import Wholebody, Body
                has_ort_cuda, avail_provs = check_onnxruntime_cuda_ep()
                if self.device == "cuda" and has_ort_cuda:
                    rtm_dev = "cuda"
                    self.execution_provider = "CUDAExecutionProvider"
                else:
                    # STRICT Phase 02 audit rule: NEVER report CUDA when ORT lacks CUDAExecutionProvider!
                    rtm_dev = "cpu"
                    self.device = "cpu"
                    self.execution_provider = "CPUExecutionProvider"
                    if not has_ort_cuda:
                        self._load_warnings.append(
                            f"ONNX Runtime lacks CUDAExecutionProvider (available={avail_provs}); "
                            "RTMPose is running on CPUExecutionProvider, NOT GPU!"
                        )
                rtm_backend = "onnxruntime"
                cls = Wholebody if backend == "rtmlib_wholebody" else Body
                self._model = cls(mode=weights, backend=rtm_backend, device=rtm_dev)
                # Phase 02.2 STRICT PROVIDER AUDIT: verify inner ONNX session.get_providers() directly!
                session_provs = inspect_rtmlib_active_providers(self._model)
                if session_provs:
                    if "CUDAExecutionProvider" in session_provs and rtm_dev == "cuda":
                        self.execution_provider = "CUDAExecutionProvider"
                        self.device = "cuda"
                    else:
                        if rtm_dev == "cuda":
                            self._load_warnings.append(
                                f"Requested CUDAExecutionProvider for RTMPose, but live ONNX session active providers={session_provs}; "
                                "fell back to CPUExecutionProvider!"
                            )
                        self.execution_provider = session_provs[0]
                        self.device = "cpu"
                self.backend = backend
                return
            if backend == "hf_vitpose":
                from transformers import AutoProcessor, VitPoseForPoseEstimation
                self._processor = AutoProcessor.from_pretrained(weights)
                self._model = VitPoseForPoseEstimation.from_pretrained(weights).to(self.device)
                self._model.eval()
                self.backend = backend
                self.execution_provider = "PyTorch-CUDA" if self.device == "cuda" else "PyTorch-CPU"
                return
            if backend == "silhouette_fallback":
                self.backend = backend
                self.device = "cpu"
                self.execution_provider = "OpenCV-CPU"
                return
        except Exception as exc:
            if not self.allow_fallback:
                raise RuntimeError(f"Failed to load pose model '{self.model_name}': {exc}") from exc
            self._load_warnings.append(
                f"Pose model '{self.model_name}' unavailable ({exc}); fell back to silhouette_prior_fallback."
            )
            self.model_name = "silhouette_prior_fallback"
            self.backend = "silhouette_fallback"
            self.device = "cpu"
            self.execution_provider = "OpenCV-CPU"

    def estimate(
        self,
        image_bgr: np.ndarray,
        person_boxes: List[BBox],
        masks: Optional[List[np.ndarray]] = None,
    ) -> PoseBatchResult:
        _reset_vram_stats(self.device)
        t0 = time.perf_counter()
        warnings = list(self._load_warnings)
        poses: List[PoseAnalysisResult] = []

        if not person_boxes:
            return PoseBatchResult(
                model_name=self.model_name,
                backend=self.backend,
                device=self.device,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                warnings=warnings,
            )

        if self.backend == "ultralytics_pose":
            preds = self._model.predict(
                source=image_bgr,
                conf=0.20,
                device=0 if self.device == "cuda" else "cpu",
                verbose=False,
            )
            candidates: List[Tuple[BBox, Dict[str, Keypoint2D]]] = []
            if preds and preds[0].keypoints is not None and preds[0].boxes is not None:
                xyxy = preds[0].boxes.xyxy.detach().cpu().numpy()
                k_xy = preds[0].keypoints.xy.detach().cpu().numpy()
                k_cf = (
                    preds[0].keypoints.conf.detach().cpu().numpy()
                    if preds[0].keypoints.conf is not None
                    else np.ones((len(k_xy), 17), dtype=np.float32) * 0.7
                )
                for b_arr, pts, cf in zip(xyxy, k_xy, k_cf):
                    cb = BBox(float(b_arr[0]), float(b_arr[1]), float(b_arr[2]), float(b_arr[3]))
                    kdict: Dict[str, Keypoint2D] = {}
                    for i, name in enumerate(COCO17_NAMES):
                        if i < len(pts):
                            c = float(cf[i])
                            kdict[name] = Keypoint2D(name, float(pts[i][0]), float(pts[i][1]), c, visible=c >= 0.30)
                    candidates.append((cb, kdict))

            for idx, box in enumerate(person_boxes):
                best_iou, best_kps = 0.0, {}
                for cb, ck in candidates:
                    iou = compute_iou(box, cb)
                    if iou > best_iou:
                        best_iou, best_kps = iou, ck
                mask = masks[idx] if masks and idx < len(masks) else None
                if not best_kps or best_iou < 0.25:
                    best_kps = self._estimate_from_silhouette(box, mask)
                    warnings.append(f"Pose unmatched for person {idx} (IoU={best_iou:.2f}); used low-conf prior.")
                poses.append(analyze_posture_and_occlusion(best_kps, self.model_name, box, mask))

        elif self.backend in ("rtmlib_wholebody", "rtmlib_body"):
            # Phase 03: Feed upstream YOLO11m+RT-DETR boxes directly to inner pose_model when supported
            # to eliminate redundant YOLOX detection overhead and avoid missed occluded detections.
            direct_used = False
            pose_sub = getattr(self._model, "pose_model", None)
            if pose_sub is not None and person_boxes:
                try:
                    bboxes_arr = np.array([[b.x1, b.y1, b.x2, b.y2] for b in person_boxes], dtype=np.float32)
                    kpts_direct, scores_direct = pose_sub(image_bgr, bboxes=bboxes_arr)
                    if len(kpts_direct) == len(person_boxes):
                        direct_used = True
                        for idx, (box, pts, sc) in enumerate(zip(person_boxes, kpts_direct, scores_direct)):
                            mask = masks[idx] if masks and idx < len(masks) else None
                            kdict = extract_wholebody_keypoints(
                                np.asarray(pts),
                                np.asarray(sc),
                                include_foot=(self.backend == "rtmlib_wholebody"),
                                include_face=(self.backend == "rtmlib_wholebody"),
                            )
                            poses.append(analyze_posture_and_occlusion(kdict, self.model_name, box, mask))
                except Exception as exc:
                    warnings.append(f"RTMPose direct bbox pose_model call fell back to full pipeline ({exc}).")

            if not direct_used:
                # Fallback: full rtmlib call (internal detector + pose) matched via IoU
                kpts_all, scores_all = self._model(image_bgr)
                candidates = []
                for pts, sc in zip(kpts_all, scores_all):
                    pts_arr = np.asarray(pts)
                    sc_arr = np.asarray(sc)
                    valid = sc_arr > 0.20
                    if valid.sum() < 3:
                        continue
                    xs, ys = pts_arr[valid, 0], pts_arr[valid, 1]
                    cb = BBox(float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
                    kdict = extract_wholebody_keypoints(
                        pts_arr,
                        sc_arr,
                        include_foot=(self.backend == "rtmlib_wholebody"),
                        include_face=(self.backend == "rtmlib_wholebody"),
                    )
                    candidates.append((cb, kdict))

                for idx, box in enumerate(person_boxes):
                    best_iou, best_kps = 0.0, {}
                    for cb, ck in candidates:
                        iou = compute_iou(box, cb)
                        if iou > best_iou:
                            best_iou, best_kps = iou, ck
                    mask = masks[idx] if masks and idx < len(masks) else None
                    if not best_kps or best_iou < 0.15:
                        best_kps = self._estimate_from_silhouette(box, mask)
                        warnings.append(f"RTMPose unmatched for person {idx}; used low-conf prior.")
                    poses.append(analyze_posture_and_occlusion(best_kps, self.model_name, box, mask))

        elif self.backend == "hf_vitpose":
            import torch
            from PIL import Image

            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            # ViTPose processor expects COCO [x, y, w, h] boxes
            coco_boxes = [[b.x1, b.y1, b.width, b.height] for b in person_boxes]
            inputs = self._processor(pil_img, boxes=[coco_boxes], return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self._model(**inputs)
            pose_results = self._processor.post_process_pose_estimation(outputs, boxes=[coco_boxes])[0]
            for idx, box in enumerate(person_boxes):
                mask = masks[idx] if masks and idx < len(masks) else None
                if idx < len(pose_results):
                    pr = pose_results[idx]
                    pts = pr["keypoints"].detach().cpu().numpy() if hasattr(pr["keypoints"], "detach") else np.asarray(pr["keypoints"])
                    scs = pr["scores"].detach().cpu().numpy() if hasattr(pr["scores"], "detach") else np.asarray(pr["scores"])
                    kdict = {}
                    for i, name in enumerate(COCO17_NAMES):
                        if i < len(pts):
                            c = float(np.clip(scs[i], 0.0, 1.0))
                            kdict[name] = Keypoint2D(name, float(pts[i][0]), float(pts[i][1]), c, visible=c >= 0.30)
                else:
                    kdict = self._estimate_from_silhouette(box, mask)
                poses.append(analyze_posture_and_occlusion(kdict, self.model_name, box, mask))

        else:
            warnings.append("Using silhouette anatomical fallback (no neural pose weights loaded locally).")
            for idx, box in enumerate(person_boxes):
                mask = masks[idx] if masks and idx < len(masks) else None
                kdict = self._estimate_from_silhouette(box, mask)
                poses.append(analyze_posture_and_occlusion(kdict, self.model_name, box, mask))

        return PoseBatchResult(
            model_name=self.model_name,
            backend=self.backend,
            device=self.device,
            poses=poses,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            peak_vram_mb=_read_peak_vram_mb(self.device),
            execution_provider=self.execution_provider,
            warnings=warnings,
        )

    @staticmethod
    def _estimate_from_silhouette(box: BBox, mask: Optional[np.ndarray] = None) -> Dict[str, Keypoint2D]:
        """Anatomical proportions fallback when neural pose weights are absent (low conf 0.38)."""
        if mask is not None and mask.sum() > 20:
            ys, xs = np.where(mask > 0)
            y_top, y_bot = float(ys.min()), float(ys.max())
            h = max(1.0, y_bot - y_top)
            # Use horizontal centroids at key vertical strata
            def _row_cx(frac: float) -> Tuple[float, float]:
                ry = y_top + frac * h
                band = xs[np.abs(ys - ry) <= max(2.0, 0.025 * h)]
                cx = float(np.median(band)) if len(band) > 0 else box.center[0]
                span = float(np.percentile(band, 90) - np.percentile(band, 10)) if len(band) > 5 else box.width * 0.4
                return cx, span
        else:
            y_top, h = box.y1, max(1.0, box.height)
            def _row_cx(frac: float) -> Tuple[float, float]:
                return box.center[0], box.width * 0.45

        conf = 0.38
        cx_head, sp_head = _row_cx(0.065)
        cx_sh, sp_sh = _row_cx(0.185)
        cx_el, sp_el = _row_cx(0.35)
        cx_wr, sp_wr = _row_cx(0.49)
        cx_hip, sp_hip = _row_cx(0.48)
        cx_kn, sp_kn = _row_cx(0.73)
        cx_an, sp_an = _row_cx(0.945)

        coords = {
            "nose": (cx_head, y_top + 0.068 * h),
            "left_eye": (cx_head - 0.16 * sp_head, y_top + 0.055 * h),
            "right_eye": (cx_head + 0.16 * sp_head, y_top + 0.055 * h),
            "left_ear": (cx_head - 0.35 * sp_head, y_top + 0.062 * h),
            "right_ear": (cx_head + 0.35 * sp_head, y_top + 0.062 * h),
            "left_shoulder": (cx_sh - 0.42 * sp_sh, y_top + 0.185 * h),
            "right_shoulder": (cx_sh + 0.42 * sp_sh, y_top + 0.185 * h),
            "left_elbow": (cx_el - 0.46 * sp_el, y_top + 0.350 * h),
            "right_elbow": (cx_el + 0.46 * sp_el, y_top + 0.350 * h),
            "left_wrist": (cx_wr - 0.48 * sp_wr, y_top + 0.490 * h),
            "right_wrist": (cx_wr + 0.48 * sp_wr, y_top + 0.490 * h),
            "left_hip": (cx_hip - 0.28 * sp_hip, y_top + 0.485 * h),
            "right_hip": (cx_hip + 0.28 * sp_hip, y_top + 0.485 * h),
            "left_knee": (cx_kn - 0.22 * sp_kn, y_top + 0.725 * h),
            "right_knee": (cx_kn + 0.22 * sp_kn, y_top + 0.725 * h),
            "left_ankle": (cx_an - 0.20 * sp_an, y_top + 0.945 * h),
            "right_ankle": (cx_an + 0.20 * sp_an, y_top + 0.945 * h),
        }
        return {name: Keypoint2D(name, float(x), float(y), conf, visible=True) for name, (x, y) in coords.items()}


def benchmark_pose_models(
    images_bgr: List[np.ndarray],
    boxes_per_image: List[List[BBox]],
    model_names: Optional[List[str]] = None,
    device: str = "auto",
) -> Dict[str, Any]:
    """Compare YOLO11-pose, RTMPose, and ViTPose on keypoint confidence, latency, and VRAM."""
    models = model_names or ["yolo11n_pose", "yolo11m_pose", "rtmpose_m", "vitpose_base"]
    report: Dict[str, Any] = {}
    for name in models:
        try:
            est = PoseEstimator(model_name=name, device=device, allow_fallback=False)
            latencies, vrams, mean_confs, vis_ratios = [], [], [], []
            if images_bgr and boxes_per_image and boxes_per_image[0]:
                est.estimate(images_bgr[0], boxes_per_image[0])
            for img, boxes in zip(images_bgr, boxes_per_image):
                if not boxes:
                    continue
                res = est.estimate(img, boxes)
                latencies.append(res.latency_ms)
                vrams.append(res.peak_vram_mb)
                for p in res.poses:
                    mean_confs.append(p.mean_confidence)
                    vis_ratios.append(1.0 - p.occlusion_ratio)
            report[name] = {
                "status": "ok",
                "backend": est.backend,
                "device": est.device,
                "execution_provider": est.execution_provider,
                "mean_latency_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
                "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2) if latencies else 0.0,
                "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
                "max_vram_mb": round(float(np.max(vrams)), 2) if vrams else 0.0,
                "mean_keypoint_confidence": round(float(np.mean(mean_confs)), 4) if mean_confs else 0.0,
                "mean_keypoint_visibility": round(float(np.mean(vis_ratios)), 4) if vis_ratios else 0.0,
                "warnings": list(est._load_warnings),
            }
        except Exception as exc:
            report[name] = {"status": "unavailable", "error": str(exc)}
    return report


def check_pose_routing_triggers(
    pose: PoseAnalysisResult,
    min_completeness: float = 0.78,
    min_mean_conf: float = 0.62,
    max_limb_asymmetry: float = 0.35,
) -> List[str]:
    """Evaluate 4 deterministic criteria to decide whether to escalate a person to ViTPose-base."""
    reasons: List[str] = []
    completeness = 1.0 - float(pose.occlusion_ratio)
    if completeness < min_completeness:
        reasons.append(f"low_completeness({completeness:.2f}<{min_completeness})")
    if pose.mean_confidence < min_mean_conf:
        reasons.append(f"low_confidence({pose.mean_confidence:.2f}<{min_mean_conf})")
    if not pose.head_visible:
        reasons.append("head_keypoints_missing")
    if not pose.feet_visible:
        reasons.append("ankle_foot_keypoints_missing")

    # Left/right limb length consistency check (shin and thigh symmetry)
    kps = pose.keypoints
    for seg_name, a_l, b_l, a_r, b_r in [
        ("shin", "left_knee", "left_ankle", "right_knee", "right_ankle"),
        ("thigh", "left_hip", "left_knee", "right_hip", "right_knee"),
    ]:
        if all(k in kps and kps[k].confidence >= 0.30 for k in (a_l, b_l, a_r, b_r)):
            len_l = math.hypot(kps[b_l].x - kps[a_l].x, kps[b_l].y - kps[a_l].y)
            len_r = math.hypot(kps[b_r].x - kps[a_r].x, kps[b_r].y - kps[a_r].y)
            if max(len_l, len_r) > 10.0:
                asym = abs(len_l - len_r) / max(len_l, len_r)
                if asym > max_limb_asymmetry:
                    reasons.append(f"limb_asymmetry_{seg_name}({asym:.2f}>{max_limb_asymmetry})")
    return reasons


class SmartPoseRouter:
    """Phase 02 Intelligent Two-Stage Pose Router (Fast Pose -> ViTPose-base / RTMPose escalation).

    Runs lightweight pose first; inspects completeness, confidence, left/right limb consistency,
    and head/foot presence; escalates ONLY anomalous persons to high-precision ViTPose-base.
    """

    def __init__(
        self,
        fast_model: str = "yolo11n_pose",
        high_precision_model: str = "vitpose_base",
        device: str = "auto",
        allow_fallback: bool = True,
        min_completeness: float = 0.78,
        min_mean_conf: float = 0.62,
    ) -> None:
        self.fast_est = PoseEstimator(model_name=fast_model, device=device, allow_fallback=allow_fallback)
        self.high_est: Optional[PoseEstimator] = None
        self.high_model_name = high_precision_model
        self.min_completeness = min_completeness
        self.min_mean_conf = min_mean_conf
        self.device = self.fast_est.device
        self.execution_provider = self.fast_est.execution_provider
        self.model_name = f"smart_router({self.fast_est.model_name}->{high_precision_model})"
        self.backend = "smart_pose_router"
        try:
            self.high_est = PoseEstimator(model_name=high_precision_model, device=device, allow_fallback=False)
        except Exception:
            self.high_est = None

    def estimate(
        self,
        image_bgr: np.ndarray,
        person_boxes: List[BBox],
        masks: Optional[List[np.ndarray]] = None,
    ) -> PoseBatchResult:
        t0 = time.perf_counter()
        fast_batch = self.fast_est.estimate(image_bgr, person_boxes, masks)
        if not person_boxes or self.high_est is None:
            fast_batch.routing_summary = {"routed_count": 0, "total_persons": len(person_boxes), "escalated_indices": []}
            return fast_batch

        escalate_idxs: List[int] = []
        reasons_map: Dict[int, List[str]] = {}
        for idx, p in enumerate(fast_batch.poses):
            reasons = check_pose_routing_triggers(p, self.min_completeness, self.min_mean_conf)
            if reasons:
                escalate_idxs.append(idx)
                reasons_map[idx] = reasons

        final_poses = list(fast_batch.poses)
        warnings = list(fast_batch.warnings)
        high_latency = 0.0
        high_vram = 0.0

        if escalate_idxs:
            esc_boxes = [person_boxes[i] for i in escalate_idxs]
            esc_masks = [masks[i] for i in escalate_idxs] if masks else None
            high_batch = self.high_est.estimate(image_bgr, esc_boxes, esc_masks)
            high_latency = high_batch.latency_ms
            high_vram = high_batch.peak_vram_mb
            warnings.extend(high_batch.warnings)

            for local_i, orig_idx in enumerate(escalate_idxs):
                cand = high_batch.poses[local_i]
                orig = fast_batch.poses[orig_idx]
                # Accept escalated ViTPose/RTMPose when visibility or confidence improves
                if (1.0 - cand.occlusion_ratio) > (1.0 - orig.occlusion_ratio) or cand.mean_confidence >= orig.mean_confidence:
                    cand.notes.append(f"智能二次路由触发 ({','.join(reasons_map[orig_idx])})，已升级至 {self.high_est.model_name}。")
                    final_poses[orig_idx] = cand
                else:
                    orig.notes.append(f"已尝试二次路由 {self.high_est.model_name}，关键区域仍存在不确定性。")

        return PoseBatchResult(
            model_name=self.model_name,
            backend=self.backend,
            device=self.high_est.device if escalate_idxs else self.fast_est.device,
            poses=final_poses,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            peak_vram_mb=max(fast_batch.peak_vram_mb, high_vram),
            execution_provider=self.high_est.execution_provider if escalate_idxs else self.fast_est.execution_provider,
            routing_summary={
                "total_persons": len(person_boxes),
                "routed_count": len(escalate_idxs),
                "escalated_indices": escalate_idxs,
                "routing_reasons": {str(k): v for k, v in reasons_map.items()},
                "fast_latency_ms": round(fast_batch.latency_ms, 2),
                "high_latency_ms": round(high_latency, 2),
            },
            warnings=warnings,
        )
