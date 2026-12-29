"""End-to-End HeightVision AI Measurement Pipeline.

Orchestrates all 14 core capabilities:
1. Human Detection (single or multi-model WBF fusion)
2. Fine Instance Segmentation
3. Pose Estimation & Posture/Occlusion Analysis
4. Dedicated Head-Crown & Foot-Ground-Contact Localization (with manual override support)
5. Reference Object Detection (auto + user specification)
6. Camera Geometry Analysis & Perspective Rectification
7. Monocular Depth Estimation & Person-vs-Reference Depth Discrepancy Analysis
8. Multi-Mode Height Measurement (Reference Calibrated / Multi-View / AI Visual Estimation)
9. Multi-Model Fusion with Anomaly & Conflict Rejection
10. Algorithmic Measurement Quality Assessment
11. Intelligent Shooting Guidance Wizard
12. Depth-Guarded Multi-Person Comparison
13. Full Runtime Hardware / Latency / Model State Telemetry
14. Interactive Manual Re-Measurement with Auto-vs-Manual Delta Audit
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from heightvision_core.depth.depth_estimator import DepthEstimator, DepthMapBundle
from heightvision_core.detection.detector import PersonDetector
from heightvision_core.evaluation.evaluator import ConformalIntervalCalibrator
from heightvision_core.fusion.landmark_fusion import PrecisionLandmarkFusionEngine
from heightvision_core.fusion.model_fusion import ModelFusionEngine
from heightvision_core.geometry.camera_geometry import CameraGeometryEngine
from heightvision_core.geometry.real_world_geometry import RealWorldGeometryEngine
from heightvision_core.gpu.engine import probe_hardware
from heightvision_core.head_foot.localizer import HeadFootLocalizationEngine
from heightvision_core.measurement.height_engine import HeightMeasurementEngine, build_multi_person_comparison
from heightvision_core.measurement.mode_b_estimator import AllometricModeBEstimator
from heightvision_core.pose.pose_estimator import PoseEstimator, SmartPoseRouter
from heightvision_core.quality.quality_engine import MeasurementQualityEngine, ShootingGuidanceEngine
from heightvision_core.reference.reference_detector import ReferenceCalibrationEngine
from heightvision_core.schemas import (
    BBox,
    CameraGeometryResult,
    DepthAnalysisResult,
    FrameAnalysisResult,
    HeadFootLocalization,
    PersonMeasurementOutput,
    PoseAnalysisResult,
    ReferenceObjectResult,
    SegmentationResult,
)
from heightvision_core.segmentation.segmenter import PersonSegmenter, TwoStagePersonSegmenter


@dataclass
class PipelineArtifacts:
    """In-memory intermediate arrays kept for visualization, manual editing, and inspection."""
    frame_result: FrameAnalysisResult
    boxes: List[BBox] = field(default_factory=list)
    masks: List[np.ndarray] = field(default_factory=list)
    segs: List[SegmentationResult] = field(default_factory=list)
    poses: List[PoseAnalysisResult] = field(default_factory=list)
    head_feet: List[HeadFootLocalization] = field(default_factory=list)
    references: List[ReferenceObjectResult] = field(default_factory=list)
    geometry: Optional[CameraGeometryResult] = None
    rectified_image_bgr: Optional[np.ndarray] = None
    depth_bundle: Optional[DepthMapBundle] = None
    depth_analyses: List[DepthAnalysisResult] = field(default_factory=list)


class HeightVisionPipeline:
    """Full modular AI visual height measurement pipeline."""

    def __init__(
        self,
        detector_model: str = "yolo11m",
        secondary_detector: Optional[str] = None,
        detection_fusion_method: str = "wbf",  # wbf | nms | soft_nms
        segmenter_model: str = "yolo11n_seg",
        use_two_stage_segmentation: bool = False,
        sam2_refiner_model: str = "sam2_t",
        pose_model: str = "vitpose_base",
        secondary_pose_model: Optional[str] = None,
        use_smart_pose_router: bool = False,
        fast_pose_model: str = "yolo11n_pose",
        depth_model: str = "depth_anything_v2_small",
        device: str = "auto",
        allow_fallback: bool = True,
        subtract_shoe_sole: bool = False,
        conformal_calibrator: Optional[ConformalIntervalCalibrator] = None,
        mode_b_estimator: Optional[AllometricModeBEstimator] = None,
        runtime_mode: str = "local_gpu",
    ) -> None:
        self.runtime_mode = runtime_mode
        self.detection_fusion_method = detection_fusion_method
        self.detector = PersonDetector(model_name=detector_model, device=device, allow_fallback=allow_fallback)
        self.secondary_detector = (
            PersonDetector(model_name=secondary_detector, device=device, allow_fallback=False)
            if secondary_detector
            else None
        )
        self.segmenter = (
            TwoStagePersonSegmenter(
                fast_model=segmenter_model,
                refiner_model=sam2_refiner_model,
                device=device,
                allow_fallback=allow_fallback,
            )
            if use_two_stage_segmentation
            else PersonSegmenter(model_name=segmenter_model, device=device, allow_fallback=allow_fallback)
        )
        self.pose_estimator = (
            SmartPoseRouter(
                fast_model=fast_pose_model,
                high_precision_model=pose_model,
                device=device,
                allow_fallback=allow_fallback,
            )
            if use_smart_pose_router
            else PoseEstimator(model_name=pose_model, device=device, allow_fallback=allow_fallback)
        )
        self.secondary_pose_estimator = (
            PoseEstimator(model_name=secondary_pose_model, device=device, allow_fallback=False)
            if secondary_pose_model
            else None
        )
        self.landmark_fusion_engine = PrecisionLandmarkFusionEngine()
        self.head_foot_localizer = HeadFootLocalizationEngine()
        self.reference_detector = ReferenceCalibrationEngine()
        self.geometry_analyzer = CameraGeometryEngine()
        self.real_world_geometry = RealWorldGeometryEngine()
        self.depth_estimator = DepthEstimator(model_name=depth_model, device=device, allow_fallback=allow_fallback)
        self.fusion_engine = ModelFusionEngine()
        self.quality_engine = MeasurementQualityEngine()
        self.guidance_engine = ShootingGuidanceEngine()
        self.height_engine = HeightMeasurementEngine(
            fusion_engine=self.fusion_engine,
            quality_engine=self.quality_engine,
            conformal_calibrator=conformal_calibrator,
            subtract_shoe_sole=subtract_shoe_sole,
            mode_b_estimator=mode_b_estimator,
        )
        self._hw_snapshot = probe_hardware()

    def analyze_with_artifacts(
        self,
        image_bgr: np.ndarray,
        image_id: str = "frame_001",
        user_reference: Optional[Dict[str, Any]] = None,
        camera_intrinsics: Optional[Dict[str, Any]] = None,
        exif_focal_mm: Optional[float] = None,
        requested_mode: str = "auto",
        manual_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
        enable_auto_reference: bool = True,
        enable_door_frame: bool = True,
        checkerboard_square_size_cm: Optional[float] = None,
        known_camera_height_m: Optional[float] = None,
    ) -> PipelineArtifacts:
        t_start = time.perf_counter()
        h, w = image_bgr.shape[:2]

        # 1. Human Detection (single or multi-model NMS / Soft-NMS / WBF fusion)
        det_primary = self.detector.detect(image_bgr)
        det_batches = [det_primary]
        if self.secondary_detector is not None:
            try:
                det_batches.append(self.secondary_detector.detect(image_bgr))
            except Exception:
                pass
        boxes, det_fusion_meta = self.fusion_engine.fuse_detections(
            det_batches, method=self.detection_fusion_method
        )

        # 2. Human Instance Segmentation (single or two-stage YOLO-seg + SAM 2)
        seg_bundle = self.segmenter.segment(image_bgr, boxes)

        # 3. Pose Estimation (+ optional Phase 03 PrecisionLandmarkFusionEngine with RTMPose WholeBody)
        pose_bundle = self.pose_estimator.estimate(image_bgr, boxes, seg_bundle.masks)
        sec_pose_bundle = None
        if self.secondary_pose_estimator is not None and boxes:
            try:
                sec_pose_bundle = self.secondary_pose_estimator.estimate(image_bgr, boxes, seg_bundle.masks)
            except Exception:
                sec_pose_bundle = None

        final_poses: List[PoseAnalysisResult] = []
        fusion_traces_per_person: List[Optional[Dict[str, Any]]] = []
        for idx, box in enumerate(boxes):
            mask_r = seg_bundle.masks[idx] if idx < len(seg_bundle.masks) else None
            if sec_pose_bundle is not None and idx < len(sec_pose_bundle.poses):
                rep = self.landmark_fusion_engine.fuse_person_poses(
                    {
                        self.pose_estimator.model_name: pose_bundle.poses[idx],
                        self.secondary_pose_estimator.model_name: sec_pose_bundle.poses[idx],
                    },
                    box=box,
                    mask=mask_r,
                )
                final_poses.append(rep.fused_pose)
                fusion_traces_per_person.append(rep.to_dict())
            else:
                final_poses.append(pose_bundle.poses[idx])
                fusion_traces_per_person.append(None)

        # 4. Head-Top & Foot-Ground-Contact Localization (+ optional manual corrections)
        head_feet: List[HeadFootLocalization] = []
        for idx, box in enumerate(boxes):
            pid = f"person_{idx+1:03d}"
            seg_r = seg_bundle.results[idx] if idx < len(seg_bundle.results) else None
            mask_r = seg_bundle.masks[idx] if idx < len(seg_bundle.masks) else None
            pose_r = final_poses[idx]
            hf = self.head_foot_localizer.localize(
                image_bgr,
                box,
                pose_r,
                seg_r,
                mask_r,
                landmark_fusion_trace=fusion_traces_per_person[idx],
            )
            if manual_overrides and pid in manual_overrides:
                ov = manual_overrides[pid]
                hf = self.head_foot_localizer.apply_manual_adjustment(
                    hf,
                    head_top_xy=tuple(ov["head_top"]) if ov.get("head_top") else None,
                    left_foot_xy=tuple(ov["left_foot"]) if ov.get("left_foot") else None,
                    right_foot_xy=tuple(ov["right_foot"]) if ov.get("right_foot") else None,
                )
            head_feet.append(hf)

        # Extract camera K/dist matrix if provided for solvePnP 3D reference pose solving
        K_mat = (
            np.asarray(camera_intrinsics["camera_matrix"], dtype=np.float64)
            if (camera_intrinsics and camera_intrinsics.get("camera_matrix"))
            else None
        )
        dist_vec = (
            np.asarray(camera_intrinsics["dist_coeffs"], dtype=np.float64)
            if (camera_intrinsics and camera_intrinsics.get("dist_coeffs"))
            else None
        )

        # 5. Reference Object Detection / User Specification + solvePnP 3D enrichment
        references: List[ReferenceObjectResult] = []
        if user_reference is not None:
            ref_obj = self.reference_detector.from_user_specification(
                object_type=str(user_reference.get("object_type", "custom")),
                corners_xy=user_reference.get("corners_xy"),
                bbox_xyxy=tuple(user_reference["bbox_xyxy"]) if user_reference.get("bbox_xyxy") else None,
                known_height_cm=user_reference.get("known_height_cm"),
                known_width_cm=user_reference.get("known_width_cm"),
                is_grounded_on_floor=user_reference.get("is_grounded_on_floor"),
                ground_contact_confidence=user_reference.get("ground_contact_confidence"),
                reference_bottom_height_cm=user_reference.get("reference_bottom_height_cm"),
                placement_type=user_reference.get("placement_type"),
                scale_confirmed=bool(user_reference.get("scale_confirmed", True)),
            )
            if K_mat is not None:
                self.reference_detector.enrich_with_pnp(
                    ref_obj, K_mat, dist_vec, intrinsics_verified=True
                )
            references.append(ref_obj)
        elif enable_auto_reference:
            references = self.reference_detector.detect_all(
                image_bgr,
                person_masks=seg_bundle.masks,
                enable_door_frame=enable_door_frame,
                checkerboard_square_size_cm=checkerboard_square_size_cm,
                camera_matrix=K_mat,
                dist_coeffs=dist_vec,
                intrinsics_verified=(K_mat is not None),
            )

        best_ref = references[0] if references else None

        # 6. Camera Geometry & Perspective Rectification
        foot_pts = [hf.foot_bottom_xy for hf in head_feet if hf.foot_bottom_xy is not None]
        geometry, rectified_img = self.geometry_analyzer.analyze(
            image_bgr=image_bgr,
            person_masks=seg_bundle.masks,
            foot_points=foot_pts,
            references=references,
            camera_intrinsics=camera_intrinsics,
            exif_focal_mm=exif_focal_mm,
            known_camera_height_m=known_camera_height_m,
            person_boxes=boxes,
        )

        # 7. Depth Estimation & Person-vs-Reference Depth Discrepancy Analysis
        depth_bundle = self.depth_estimator.predict_depth_map(image_bgr, geometry=geometry)
        depth_analyses: List[DepthAnalysisResult] = []
        for idx, box in enumerate(boxes):
            mask_r = seg_bundle.masks[idx] if idx < len(seg_bundle.masks) else None
            d_res = self.depth_estimator.analyze_person_vs_reference(
                bundle=depth_bundle,
                person_box=box,
                person_mask=mask_r,
                head_foot=head_feet[idx],
                reference=best_ref,
                geometry=geometry,
            )
            depth_analyses.append(d_res)

        model_vers = {
            "detector": f"{self.detector.model_name} ({self.detector.backend}/{self.detector.device})",
            "segmenter": f"{self.segmenter.model_name} ({self.segmenter.backend}/{self.segmenter.device})",
            "pose": f"{self.pose_estimator.model_name} ({self.pose_estimator.backend}/{self.pose_estimator.device})",
            "depth": f"{self.depth_estimator.model_name} ({self.depth_estimator.backend}/{self.depth_estimator.device})",
        }

        # 8. Per-Person Height Measurement + Fusion + Quality Assessment + RealWorldGeometry Audit
        person_outputs: List[PersonMeasurementOutput] = []
        for idx, box in enumerate(boxes):
            pid = f"person_{idx+1:03d}"
            seg_r = seg_bundle.results[idx] if idx < len(seg_bundle.results) else None
            p_out = self.height_engine.measure_person(
                person_id=pid,
                box=box,
                seg=seg_r,
                pose=final_poses[idx],
                head_foot=head_feet[idx],
                reference=best_ref,
                geometry=geometry,
                depth=depth_analyses[idx],
                requested_mode=requested_mode,
                model_versions=model_vers,
            )
            p_out.geometry_audit = self.real_world_geometry.evaluate_geometry_audit(
                geometry=geometry,
                reference=best_ref,
                depth=depth_analyses[idx],
            ).to_dict()
            person_outputs.append(p_out)

        # 9. Multi-Person Depth-Guarded Comparison & Shooting Wizard
        multi_comp = build_multi_person_comparison(person_outputs, geometry=geometry)
        guidance = self.guidance_engine.generate(
            num_persons=len(boxes),
            segs=seg_bundle.results,
            poses=final_poses,
            head_feet=head_feet,
            references=references,
            geometry=geometry,
            depths=depth_analyses,
        )

        total_ms = (time.perf_counter() - t_start) * 1000.0
        telemetry = {
            "runtime_mode": self.runtime_mode,
            "gpu_name": self._hw_snapshot.get("gpu_name"),
            "cuda_available": self._hw_snapshot.get("cuda_available"),
            "is_google_colab": self._hw_snapshot.get("is_google_colab"),
            "models_loaded": {
                "detector": f"{self.detector.model_name} ({self.detector.backend}/{self.detector.device})",
                "secondary_detector": (
                    f"{self.secondary_detector.model_name} ({self.secondary_detector.backend})"
                    if self.secondary_detector
                    else None
                ),
                "segmenter": f"{self.segmenter.model_name} ({self.segmenter.backend}/{self.segmenter.device})",
                "pose": f"{self.pose_estimator.model_name} ({self.pose_estimator.backend}/{self.pose_estimator.device})",
                "depth": f"{self.depth_estimator.model_name} ({self.depth_estimator.backend}/{self.depth_estimator.device})",
            },
            "stage_latency_ms": {
                "detection": round(sum(b.latency_ms for b in det_batches), 2),
                "segmentation": round(seg_bundle.latency_ms, 2),
                "pose": round(pose_bundle.latency_ms, 2),
                "depth": round(depth_bundle.latency_ms, 2),
                "total": round(total_ms, 2),
            },
            "peak_vram_mb": {
                "detection": round(max(b.peak_vram_mb for b in det_batches), 2),
                "segmentation": round(seg_bundle.peak_vram_mb, 2),
                "pose": round(pose_bundle.peak_vram_mb, 2),
                "depth": round(depth_bundle.peak_vram_mb, 2),
            },
            "detection_fusion": det_fusion_meta,
        }

        frame_res = FrameAnalysisResult(
            image_id=image_id,
            image_resolution=(w, h),
            persons=person_outputs,
            reference_objects=[r.to_dict() for r in references],
            camera_geometry=geometry.to_dict(),
            multi_person_comparison=multi_comp,
            shooting_guidance=guidance.to_dict(),
            runtime_telemetry=telemetry,
            total_processing_time_ms=total_ms,
        )
        return PipelineArtifacts(
            frame_result=frame_res,
            boxes=boxes,
            masks=seg_bundle.masks,
            segs=seg_bundle.results,
            poses=final_poses,
            head_feet=head_feet,
            references=references,
            geometry=geometry,
            rectified_image_bgr=rectified_img,
            depth_bundle=depth_bundle,
            depth_analyses=depth_analyses,
        )

    def analyze(self, image_bgr: np.ndarray, image_id: str = "frame_001", **kwargs: Any) -> FrameAnalysisResult:
        return self.analyze_with_artifacts(image_bgr=image_bgr, image_id=image_id, **kwargs).frame_result
