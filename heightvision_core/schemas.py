"""Unified data schemas and protocol shared across Local GPU and Cloud GPU engines."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class BBox:
    """Axis-aligned 2D bounding box in pixel coordinates."""
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = 0.0
    label: str = "person"
    model_name: str = ""

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "x1": round(float(self.x1), 2),
            "y1": round(float(self.y1), 2),
            "x2": round(float(self.x2), 2),
            "y2": round(float(self.y2), 2),
            "width": round(float(self.width), 2),
            "height": round(float(self.height), 2),
            "confidence": round(float(self.confidence), 4),
            "label": self.label,
            "model_name": self.model_name,
        }


@dataclass
class Keypoint2D:
    """Single 2D anatomical keypoint (COCO-17 convention)."""
    name: str
    x: float
    y: float
    confidence: float
    visible: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "x": round(float(self.x), 2),
            "y": round(float(self.y), 2),
            "confidence": round(float(self.confidence), 4),
            "visible": bool(self.visible),
        }


@dataclass
class SegmentationResult:
    """Instance segmentation output for a single person."""
    person_index: int
    mask_polygon: List[List[float]] = field(default_factory=list)
    mask_area_px: int = 0
    mask_bbox: Optional[BBox] = None
    mask_confidence: float = 0.0
    model_name: str = ""
    completeness_ratio: float = 0.0
    touches_top_border: bool = False
    touches_bottom_border: bool = False
    touches_side_border: bool = False
    # Runtime binary mask is stored separately in memory, not serialized to JSON
    mask_shape: Optional[Tuple[int, int]] = None
    # Phase 02 fine contour & boundary uncertainty fields
    contour_quality_score: float = 0.0
    occluded_regions: List[str] = field(default_factory=list)
    head_boundary_uncertainty_px: float = 0.0
    foot_boundary_uncertainty_px: float = 0.0
    head_candidate_xy: Optional[Tuple[float, float]] = None
    foot_candidate_xy: Optional[Tuple[float, float]] = None
    two_stage_refined: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "person_index": self.person_index,
            "mask_polygon_points": len(self.mask_polygon),
            "mask_polygon": [[round(p[0], 1), round(p[1], 1)] for p in self.mask_polygon[:120]],
            "mask_area_px": int(self.mask_area_px),
            "mask_bbox": self.mask_bbox.to_dict() if self.mask_bbox else None,
            "mask_confidence": round(float(self.mask_confidence), 4),
            "model_name": self.model_name,
            "completeness_ratio": round(float(self.completeness_ratio), 4),
            "touches_top_border": bool(self.touches_top_border),
            "touches_bottom_border": bool(self.touches_bottom_border),
            "touches_side_border": bool(self.touches_side_border),
            "contour_quality_score": round(float(self.contour_quality_score), 4),
            "occluded_regions": list(self.occluded_regions),
            "head_boundary_uncertainty_px": round(float(self.head_boundary_uncertainty_px), 2),
            "foot_boundary_uncertainty_px": round(float(self.foot_boundary_uncertainty_px), 2),
            "head_candidate_xy": [round(float(self.head_candidate_xy[0]), 2), round(float(self.head_candidate_xy[1]), 2)] if self.head_candidate_xy else None,
            "foot_candidate_xy": [round(float(self.foot_candidate_xy[0]), 2), round(float(self.foot_candidate_xy[1]), 2)] if self.foot_candidate_xy else None,
            "two_stage_refined": bool(self.two_stage_refined),
        }


@dataclass
class PoseAnalysisResult:
    """Skeleton keypoints and posture/attribute classification."""
    keypoints: Dict[str, Keypoint2D] = field(default_factory=dict)
    model_name: str = ""
    mean_confidence: float = 0.0
    posture: str = "unknown"  # standing_straight, leaning_bending, tiptoe, crouching, sitting, unknown
    posture_confidence: float = 0.0
    posture_penalty_cm: float = 0.0
    torso_angle_deg: Optional[float] = None
    knee_flexion_deg: Optional[float] = None
    head_visible: bool = False
    feet_visible: bool = False
    occlusion_ratio: float = 0.0
    occlusion_level: str = "none"  # none, light, moderate, heavy
    is_suitable_for_standing_height: bool = True
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "mean_confidence": round(float(self.mean_confidence), 4),
            "posture": self.posture,
            "posture_confidence": round(float(self.posture_confidence), 4),
            "posture_penalty_cm": round(float(self.posture_penalty_cm), 2),
            "torso_angle_deg": round(float(self.torso_angle_deg), 2) if self.torso_angle_deg is not None else None,
            "knee_flexion_deg": round(float(self.knee_flexion_deg), 2) if self.knee_flexion_deg is not None else None,
            "head_visible": bool(self.head_visible),
            "feet_visible": bool(self.feet_visible),
            "occlusion_ratio": round(float(self.occlusion_ratio), 4),
            "occlusion_level": self.occlusion_level,
            "is_suitable_for_standing_height": bool(self.is_suitable_for_standing_height),
            "keypoints": {k: v.to_dict() for k, v in self.keypoints.items()},
            "notes": list(self.notes),
        }


@dataclass
class HeadFootLocalization:
    """Precision crown (head top) and ground-contact foot localization.

    Explicitly distinguishes skull crown vs hair/hat outer silhouette, and
    anatomical ankle keypoints vs true sole/ground contact points.
    """
    head_top_xy: Optional[Tuple[float, float]] = None          # Estimated true skull crown
    hair_outer_top_xy: Optional[Tuple[float, float]] = None    # Outer mask top (includes hair/hat)
    hair_offset_px: float = 0.0
    head_localization_method: str = "unknown"
    head_quality_score: float = 0.0
    hat_detected: bool = False
    hat_confidence: float = 0.0

    left_foot_xy: Optional[Tuple[float, float]] = None         # Left sole ground contact
    right_foot_xy: Optional[Tuple[float, float]] = None        # Right sole ground contact
    foot_bottom_xy: Optional[Tuple[float, float]] = None       # Effective ground contact midpoint
    foot_localization_method: str = "unknown"
    foot_quality_score: float = 0.0
    shoes_detected: Optional[bool] = None
    estimated_sole_thickness_cm: float = 0.0
    # Phase 02.2 biomechanical stride & cranial scale diagnostics
    stride_detected: bool = False
    weight_bearing_side: str = "both"  # both | left | right | unknown
    foot_vertical_asymmetry_px: float = 0.0
    cranial_scale_source: str = "unknown"
    # Phase 03 fine-grained head/foot semantic & WholeBody landmark diagnostics
    foot_state: str = "unknown"  # together_standing | apart_standing | mid_stride | single_foot_lifted | foot_occluded | trouser_covering_ankle | bottom_border_cropped | elevated_step_or_slope | unknown
    shoe_type: str = "unknown"  # barefoot | sneaker_flat | high_heel | unknown
    foot_orientation_deg: Optional[float] = None
    ground_contact_verifiable: bool = True
    left_heel_xy: Optional[Tuple[float, float]] = None
    right_heel_xy: Optional[Tuple[float, float]] = None
    left_toe_xy: Optional[Tuple[float, float]] = None
    right_toe_xy: Optional[Tuple[float, float]] = None
    head_pose_class: str = "unknown"  # frontal | profile_side | pitch_down | pitch_up | oblique | unknown
    hair_category: str = "unknown"  # short_hair | long_or_curly_hair | hat_or_headgear | unknown
    head_occluded: bool = False
    head_failure_reason: Optional[str] = None
    foot_failure_reason: Optional[str] = None
    landmark_fusion_trace: Optional[Dict[str, Any]] = None
    # Phase 04 scenario-adaptive occlusion, depth & clutter diagnostics
    below_knee_occluded: bool = False
    dual_foot_depth_mismatch: bool = False
    background_clutter_score: float = 0.0
    head_uncertainty_px: float = 4.0
    foot_uncertainty_px: float = 4.0
    invisible_landmarks: List[str] = field(default_factory=list)
    scenario_tags: List[str] = field(default_factory=list)
    # Phase 05 per-landmark structured evidence contract, blur/tilt/shadow & outsole separation
    head_sharpness_score: Optional[float] = None
    head_roll_deg: Optional[float] = None
    left_outsole_edge_xy: Optional[Tuple[float, float]] = None
    right_outsole_edge_xy: Optional[Tuple[float, float]] = None
    ground_shadow_detected: bool = False
    footwear_anatomical_note: Optional[str] = None
    allow_height_calculation: bool = True
    landmark_evidence: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    pixel_height_raw: float = 0.0
    pixel_height_crown_to_sole: float = 0.0
    manually_adjusted: bool = False
    auto_head_top_xy: Optional[Tuple[float, float]] = None
    auto_foot_bottom_xy: Optional[Tuple[float, float]] = None
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        def _pt(p: Optional[Tuple[float, float]]) -> Optional[List[float]]:
            return [round(float(p[0]), 2), round(float(p[1]), 2)] if p is not None else None

        return {
            "head_top": _pt(self.head_top_xy),
            "hair_outer_top": _pt(self.hair_outer_top_xy),
            "hair_offset_px": round(float(self.hair_offset_px), 2),
            "head_localization_method": self.head_localization_method,
            "head_quality_score": round(float(self.head_quality_score), 4),
            "hat_detected": bool(self.hat_detected),
            "hat_confidence": round(float(self.hat_confidence), 4),
            "left_foot": _pt(self.left_foot_xy),
            "right_foot": _pt(self.right_foot_xy),
            "foot_bottom": _pt(self.foot_bottom_xy),
            "foot_localization_method": self.foot_localization_method,
            "foot_quality_score": round(float(self.foot_quality_score), 4),
            "shoes_detected": self.shoes_detected,
            "estimated_sole_thickness_cm": round(float(self.estimated_sole_thickness_cm), 2),
            "stride_detected": bool(self.stride_detected),
            "weight_bearing_side": self.weight_bearing_side,
            "foot_vertical_asymmetry_px": round(float(self.foot_vertical_asymmetry_px), 2),
            "cranial_scale_source": self.cranial_scale_source,
            "foot_state": self.foot_state,
            "shoe_type": self.shoe_type,
            "foot_orientation_deg": round(float(self.foot_orientation_deg), 2) if self.foot_orientation_deg is not None else None,
            "ground_contact_verifiable": bool(self.ground_contact_verifiable),
            "left_heel": _pt(self.left_heel_xy),
            "right_heel": _pt(self.right_heel_xy),
            "left_toe": _pt(self.left_toe_xy),
            "right_toe": _pt(self.right_toe_xy),
            "head_pose_class": self.head_pose_class,
            "hair_category": self.hair_category,
            "head_occluded": bool(self.head_occluded),
            "head_failure_reason": self.head_failure_reason,
            "foot_failure_reason": self.foot_failure_reason,
            "landmark_fusion_trace": self.landmark_fusion_trace,
            "below_knee_occluded": bool(self.below_knee_occluded),
            "dual_foot_depth_mismatch": bool(self.dual_foot_depth_mismatch),
            "background_clutter_score": round(float(self.background_clutter_score), 4),
            "head_uncertainty_px": round(float(self.head_uncertainty_px), 2),
            "foot_uncertainty_px": round(float(self.foot_uncertainty_px), 2),
            "invisible_landmarks": list(self.invisible_landmarks),
            "scenario_tags": list(self.scenario_tags),
            "head_sharpness_score": round(float(self.head_sharpness_score), 2) if self.head_sharpness_score is not None else None,
            "head_roll_deg": round(float(self.head_roll_deg), 2) if self.head_roll_deg is not None else None,
            "left_outsole_edge": _pt(self.left_outsole_edge_xy),
            "right_outsole_edge": _pt(self.right_outsole_edge_xy),
            "ground_shadow_detected": bool(self.ground_shadow_detected),
            "footwear_anatomical_note": self.footwear_anatomical_note,
            "allow_height_calculation": bool(self.allow_height_calculation),
            "landmark_evidence": dict(self.landmark_evidence),
            "pixel_height_raw": round(float(self.pixel_height_raw), 2),
            "pixel_height_crown_to_sole": round(float(self.pixel_height_crown_to_sole), 2),
            "manually_adjusted": bool(self.manually_adjusted),
            "auto_head_top": _pt(self.auto_head_top_xy),
            "auto_foot_bottom": _pt(self.auto_foot_bottom_xy),
            "warnings": list(self.warnings),
        }


@dataclass
class ReferenceObjectResult:
    """Detected or user-annotated physical reference object for metric calibration."""
    object_type: str  # a4_paper, bank_card, door_frame, ruler, checkerboard, aruco, custom
    known_height_cm: Optional[float] = None
    known_width_cm: Optional[float] = None
    bbox: Optional[BBox] = None
    corners_xy: List[List[float]] = field(default_factory=list)  # 4 ordered quad corners [TL, TR, BR, BL]
    pixel_height: float = 0.0
    pixel_width: float = 0.0
    detection_confidence: float = 0.0
    size_reliability: float = 0.0  # e.g., A4/bank_card/checkerboard ~0.95+, door_frame ~0.70
    detection_method: str = "auto"  # auto_contour, auto_aruco, auto_checkerboard, user_specified
    perspective_aspect_error: float = 0.0
    plane_normal_tilt_deg: Optional[float] = None
    homography_matrix: Optional[List[List[float]]] = None
    depth_value: Optional[float] = None
    # Phase 02 / 02.1 solvePnP, grounding & pose validation fields
    pnp_distance_m: Optional[float] = None
    pnp_reprojection_error_px: Optional[float] = None
    pnp_tvec_m: Optional[List[float]] = None
    pnp_rvec: Optional[List[float]] = None
    pnp_intrinsics_verified: bool = False
    reference_pose_valid: bool = False
    scale_confirmed: bool = True
    is_grounded_on_floor: Optional[bool] = None
    ground_contact_confidence: float = 0.0
    reference_bottom_height_cm: Optional[float] = None  # Known height of reference bottom edge above floor (0.0 if grounded)
    placement_type: str = "unknown"  # floor_standing | wall_mounted_elevated | suspended | handheld | unknown
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "object_type": self.object_type,
            "known_height_cm": self.known_height_cm,
            "known_width_cm": self.known_width_cm,
            "bbox": self.bbox.to_dict() if self.bbox else None,
            "corners_xy": [[round(float(c[0]), 2), round(float(c[1]), 2)] for c in self.corners_xy],
            "pixel_height": round(float(self.pixel_height), 2),
            "pixel_width": round(float(self.pixel_width), 2),
            "detection_confidence": round(float(self.detection_confidence), 4),
            "size_reliability": round(float(self.size_reliability), 4),
            "detection_method": self.detection_method,
            "perspective_aspect_error": round(float(self.perspective_aspect_error), 4),
            "plane_normal_tilt_deg": round(float(self.plane_normal_tilt_deg), 2) if self.plane_normal_tilt_deg is not None else None,
            "depth_value": round(float(self.depth_value), 4) if self.depth_value is not None else None,
            "pnp_distance_m": round(float(self.pnp_distance_m), 4) if self.pnp_distance_m is not None else None,
            "pnp_reprojection_error_px": round(float(self.pnp_reprojection_error_px), 3) if self.pnp_reprojection_error_px is not None else None,
            "pnp_tvec_m": [round(float(v), 4) for v in self.pnp_tvec_m] if self.pnp_tvec_m else None,
            "pnp_intrinsics_verified": bool(self.pnp_intrinsics_verified),
            "reference_pose_valid": bool(self.reference_pose_valid),
            "scale_confirmed": bool(self.scale_confirmed),
            "is_grounded_on_floor": self.is_grounded_on_floor,
            "ground_contact_confidence": round(float(self.ground_contact_confidence), 4),
            "reference_bottom_height_cm": round(float(self.reference_bottom_height_cm), 2) if self.reference_bottom_height_cm is not None else None,
            "placement_type": self.placement_type,
            "warnings": list(self.warnings),
        }


@dataclass
class CameraGeometryResult:
    """Camera intrinsics, distortion, vanishing points, ground plane, and perspective analysis."""
    image_width: int
    image_height: int
    has_real_intrinsics: bool = False
    focal_length_px: Optional[float] = None
    principal_point: Optional[Tuple[float, float]] = None
    camera_matrix: Optional[List[List[float]]] = None
    dist_coeffs: Optional[List[float]] = None
    lens_distortion_score: float = 0.0  # 0=minimal, 1=severe barrel/pincushion
    distortion_corrected: bool = False

    vertical_vanishing_point: Optional[Tuple[float, float]] = None
    horizon_line_y: Optional[float] = None
    horizon_slope: float = 0.0
    num_vertical_lines: int = 0
    num_horizontal_lines: int = 0
    vertical_lines_sample: List[List[float]] = field(default_factory=list)
    horizontal_lines_sample: List[List[float]] = field(default_factory=list)

    estimated_pitch_deg: Optional[float] = None
    estimated_roll_deg: Optional[float] = None
    estimated_camera_height_m: Optional[float] = None
    camera_height_source: str = "unknown"  # known_calibrated_input | grounded_reference_horizon | pnp_with_known_ref_elevation | unknown
    camera_height_confidence: float = 0.0
    horizon_confidence: float = 0.0
    estimated_camera_distance_m: Optional[float] = None

    ground_plane_detected: bool = False
    ground_plane_y_bounds: Optional[Tuple[float, float]] = None
    ground_plane_confidence: float = 0.0
    ground_plane_uncertain: bool = True

    perspective_distortion_level: str = "unknown"  # low, moderate, high, severe, unknown
    perspective_rectification_applied: bool = False
    rectification_homography: Optional[List[List[float]]] = None
    perspective_scale_factor: float = 1.0
    calibration_quality_score: float = 0.0
    perspective_quality_score: float = 0.0
    geometry_uncertainty_note: str = ""
    suitable_for_metric_measurement: bool = False
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image_resolution": [self.image_width, self.image_height],
            "has_real_intrinsics": bool(self.has_real_intrinsics),
            "focal_length_px": round(float(self.focal_length_px), 2) if self.focal_length_px is not None else None,
            "principal_point": [round(float(self.principal_point[0]), 2), round(float(self.principal_point[1]), 2)] if self.principal_point else None,
            "lens_distortion_score": round(float(self.lens_distortion_score), 4),
            "distortion_corrected": bool(self.distortion_corrected),
            "vertical_vanishing_point": [round(float(self.vertical_vanishing_point[0]), 2), round(float(self.vertical_vanishing_point[1]), 2)] if self.vertical_vanishing_point else None,
            "horizon_line_y": round(float(self.horizon_line_y), 2) if self.horizon_line_y is not None else None,
            "horizon_slope": round(float(self.horizon_slope), 5),
            "num_vertical_lines": int(self.num_vertical_lines),
            "num_horizontal_lines": int(self.num_horizontal_lines),
            "estimated_pitch_deg": round(float(self.estimated_pitch_deg), 2) if self.estimated_pitch_deg is not None else None,
            "estimated_roll_deg": round(float(self.estimated_roll_deg), 2) if self.estimated_roll_deg is not None else None,
            "estimated_camera_height_m": round(float(self.estimated_camera_height_m), 3) if self.estimated_camera_height_m is not None else None,
            "camera_height_source": self.camera_height_source,
            "camera_height_confidence": round(float(self.camera_height_confidence), 4),
            "horizon_confidence": round(float(self.horizon_confidence), 4),
            "estimated_camera_distance_m": round(float(self.estimated_camera_distance_m), 3) if self.estimated_camera_distance_m is not None else None,
            "ground_plane_detected": bool(self.ground_plane_detected),
            "ground_plane_confidence": round(float(self.ground_plane_confidence), 4),
            "ground_plane_uncertain": bool(self.ground_plane_uncertain),
            "perspective_distortion_level": self.perspective_distortion_level,
            "perspective_rectification_applied": bool(self.perspective_rectification_applied),
            "perspective_scale_factor": round(float(self.perspective_scale_factor), 4),
            "calibration_quality_score": round(float(self.calibration_quality_score), 4),
            "perspective_quality_score": round(float(self.perspective_quality_score), 4),
            "geometry_uncertainty_note": self.geometry_uncertainty_note,
            "suitable_for_metric_measurement": bool(self.suitable_for_metric_measurement),
            "warnings": list(self.warnings),
        }


@dataclass
class DepthAnalysisResult:
    """Monocular or metric depth analysis for a person vs scene & reference object."""
    model_name: str = ""
    is_metric_depth: bool = False
    person_median_depth: Optional[float] = None
    person_depth_std: Optional[float] = None
    head_depth: Optional[float] = None
    foot_depth: Optional[float] = None
    reference_median_depth: Optional[float] = None
    depth_ratio_person_to_ref: Optional[float] = None
    depth_discrepancy_ratio: float = 0.0  # |Z_p - Z_r| / max(Z_p, Z_r)
    same_depth_plane: Optional[bool] = None
    depth_confidence: float = 0.0
    # Phase 02 / 02.2 strict depth type, raw monocular preservation & 3-way cross-validation
    depth_type: str = "relative_affine_inverse"  # metric_meters | relative_affine_inverse | geometric_ground_proxy | solvepnp_3d
    suspended_reference_anomaly: bool = False
    raw_monocular_depth_ratio: Optional[float] = None  # NEVER overwritten by pnp_depth_ratio
    effective_monocular_depth_ratio: Optional[float] = None  # Base-floor fallback if thin ruler blended with wall
    pnp_depth_ratio: Optional[float] = None
    foot_floor_depth_jump: Optional[float] = None  # (floor_behind_foot - person_depth) / max(...)
    pnp_vs_monocular_discrepancy: Optional[float] = None
    cross_validation_status: str = "not_applicable"  # consistent | moderate_conflict | severe_conflict | not_applicable
    floating_feet_suspected: bool = False
    cross_validation_notes: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "is_metric_depth": bool(self.is_metric_depth),
            "depth_type": self.depth_type,
            "person_median_depth": round(float(self.person_median_depth), 4) if self.person_median_depth is not None else None,
            "person_depth_std": round(float(self.person_depth_std), 4) if self.person_depth_std is not None else None,
            "head_depth": round(float(self.head_depth), 4) if self.head_depth is not None else None,
            "foot_depth": round(float(self.foot_depth), 4) if self.foot_depth is not None else None,
            "reference_median_depth": round(float(self.reference_median_depth), 4) if self.reference_median_depth is not None else None,
            "depth_ratio_person_to_ref": round(float(self.depth_ratio_person_to_ref), 4) if self.depth_ratio_person_to_ref is not None else None,
            "raw_monocular_depth_ratio": round(float(self.raw_monocular_depth_ratio), 4) if self.raw_monocular_depth_ratio is not None else None,
            "effective_monocular_depth_ratio": round(float(self.effective_monocular_depth_ratio), 4) if self.effective_monocular_depth_ratio is not None else None,
            "pnp_depth_ratio": round(float(self.pnp_depth_ratio), 4) if self.pnp_depth_ratio is not None else None,
            "foot_floor_depth_jump": round(float(self.foot_floor_depth_jump), 4) if self.foot_floor_depth_jump is not None else None,
            "pnp_vs_monocular_discrepancy": round(float(self.pnp_vs_monocular_discrepancy), 4) if self.pnp_vs_monocular_discrepancy is not None else None,
            "cross_validation_status": self.cross_validation_status,
            "floating_feet_suspected": bool(self.floating_feet_suspected),
            "cross_validation_notes": list(self.cross_validation_notes),
            "depth_discrepancy_ratio": round(float(self.depth_discrepancy_ratio), 4),
            "same_depth_plane": self.same_depth_plane,
            "suspended_reference_anomaly": bool(self.suspended_reference_anomaly),
            "depth_confidence": round(float(self.depth_confidence), 4),
            "warnings": list(self.warnings),
        }


@dataclass
class ModelPredictionRecord:
    """Single estimator prediction kept for full auditability in model fusion."""
    estimator_name: str
    mode: str
    height_cm: Optional[float]
    uncertainty_cm: float
    weight: float
    accepted: bool = True
    rejection_reason: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "estimator_name": self.estimator_name,
            "mode": self.mode,
            "height_cm": round(float(self.height_cm), 2) if self.height_cm is not None else None,
            "uncertainty_cm": round(float(self.uncertainty_cm), 2),
            "weight": round(float(self.weight), 4),
            "accepted": bool(self.accepted),
            "rejection_reason": self.rejection_reason,
            "details": self.details,
        }


@dataclass
class FusionTrace:
    """Full provenance trace of multi-model fusion and conflict handling."""
    raw_predictions: List[ModelPredictionRecord] = field(default_factory=list)
    fused_height_cm: Optional[float] = None
    fused_uncertainty_cm: Optional[float] = None
    agreement_score: float = 0.0  # 0..1 across accepted models
    conflict_detected: bool = False
    conflict_details: List[str] = field(default_factory=list)
    fusion_strategy: str = "robust_weighted_consensus"
    outliers_rejected: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw_predictions": [r.to_dict() for r in self.raw_predictions],
            "fused_height_cm": round(float(self.fused_height_cm), 2) if self.fused_height_cm is not None else None,
            "fused_uncertainty_cm": round(float(self.fused_uncertainty_cm), 2) if self.fused_uncertainty_cm is not None else None,
            "agreement_score": round(float(self.agreement_score), 4),
            "conflict_detected": bool(self.conflict_detected),
            "conflict_details": list(self.conflict_details),
            "fusion_strategy": self.fusion_strategy,
            "outliers_rejected": list(self.outliers_rejected),
        }


@dataclass
class QualityAssessment:
    """Algorithmic Measurement Quality Engine output (zero random numbers)."""
    overall_score: float  # 0.0 to 1.0
    grade: str            # high_confidence, medium_confidence, low_confidence, unreliable
    grade_zh: str         # 高可信度, 中可信度, 低可信度, 无法可靠测量
    component_scores: Dict[str, float] = field(default_factory=dict)
    reasons: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_score": round(float(self.overall_score), 4),
            "grade": self.grade,
            "grade_zh": self.grade_zh,
            "component_scores": {k: round(float(v), 4) for k, v in self.component_scores.items()},
            "reasons": list(self.reasons),
            "recommendations": list(self.recommendations),
        }


@dataclass
class ShootingGuidance:
    """AI Shooting Assistance Wizard output."""
    image_suitable: bool
    issues_detected: List[str] = field(default_factory=list)
    actionable_tips: List[str] = field(default_factory=list)
    best_practices: List[str] = field(default_factory=lambda: [
        "1. 尽量拍摄完整人体，避免上下裁切。",
        "2. 保证头顶和双脚（及地面接触处）清晰可见。",
        "3. 尽可能让人物自然站直，避免弯腰、蹲坐或踮脚。",
        "4. 在画面中放置已知精确尺寸的参照物（如 A4 纸、标尺、标定板或标准门框）。",
        "5. 人物与参照物尽量处于同一深度平面，避免前后错位造成比例误差。",
        "6. 尽量保持相机水平正对拍摄，避免过度俯拍、仰拍或广角畸变。",
        "7. 优先使用未经裁剪、拉伸或美颜变形的原始图片。",
    ])

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PersonMeasurementOutput:
    """Unified output schema matching Phase 01 Section 6 specification exactly,
    plus traceable analytical sub-objects.
    """
    person_id: str
    measurement_mode: str  # reference_calibrated | multiview_geometry | ai_visual_estimation | rejected
    estimated_height_cm: Optional[float]
    prediction_interval_cm: Optional[Tuple[float, float]]
    confidence: Optional[float]
    head_top: Optional[List[float]]
    foot_bottom: Optional[List[float]]
    reference_object: Optional[Dict[str, Any]]
    calibration_quality: Optional[Dict[str, Any]]
    measurement_quality: Optional[Dict[str, Any]]
    warnings: List[str] = field(default_factory=list)
    processing_time_ms: Optional[float] = None

    # Extended scientific fields for full traceability & dual-mode reporting
    measurement_status: str = "measured"  # measured | estimated_only | relative_height_only | rejected
    calibration_basis: str = ""
    calibration_method: str = ""
    rejection_reason: Optional[str] = None
    model_confidence: Optional[float] = None
    model_versions: Dict[str, str] = field(default_factory=dict)
    error_sources: List[str] = field(default_factory=list)
    ai_estimation_disclaimer: Optional[str] = None
    bbox: Optional[Dict[str, Any]] = None
    segmentation: Optional[Dict[str, Any]] = None
    pose: Optional[Dict[str, Any]] = None
    head_foot_detail: Optional[Dict[str, Any]] = None
    depth_analysis: Optional[Dict[str, Any]] = None
    fusion_trace: Optional[Dict[str, Any]] = None
    relative_pixel_height: float = 0.0
    # Phase 03 structured Mode A geometry audit & Mode B estimation metadata
    geometry_audit: Optional[Dict[str, Any]] = None
    mode_b_metadata: Optional[Dict[str, Any]] = None

    def to_phase02_dict(self) -> Dict[str, Any]:
        """Exact Phase 02 Section 9 unified measurement protocol."""
        return {
            "person_id": self.person_id,
            "height_cm": round(float(self.estimated_height_cm), 2) if self.estimated_height_cm is not None else None,
            "height_lower_cm": round(float(self.prediction_interval_cm[0]), 2) if self.prediction_interval_cm else None,
            "height_upper_cm": round(float(self.prediction_interval_cm[1]), 2) if self.prediction_interval_cm else None,
            "measurement_mode": self.measurement_mode,
            "calibration_method": self.calibration_method or self.calibration_basis,
            "head_position": self.head_top,
            "foot_position": self.foot_bottom,
            "reference_object": self.reference_object,
            "depth_information": self.depth_analysis,
            "confidence_score": round(float(self.confidence), 4) if self.confidence is not None else None,
            "model_confidence": round(float(self.model_confidence), 4) if self.model_confidence is not None else None,
            "measurement_quality": self.measurement_quality,
            "uncertainty_sources": list(self.error_sources),
            "rejection_reason": self.rejection_reason,
            "model_versions": dict(self.model_versions),
        }

    def to_section6_dict(self) -> Dict[str, Any]:
        """Exact compact dictionary matching Section 6 contract."""
        return {
            "person_id": self.person_id,
            "measurement_mode": self.measurement_mode,
            "estimated_height_cm": round(float(self.estimated_height_cm), 2) if self.estimated_height_cm is not None else None,
            "prediction_interval_cm": (
                [round(float(self.prediction_interval_cm[0]), 2), round(float(self.prediction_interval_cm[1]), 2)]
                if self.prediction_interval_cm is not None
                else None
            ),
            "confidence": round(float(self.confidence), 4) if self.confidence is not None else None,
            "head_top": self.head_top,
            "foot_bottom": self.foot_bottom,
            "reference_object": self.reference_object,
            "calibration_quality": self.calibration_quality,
            "measurement_quality": self.measurement_quality,
            "warnings": list(self.warnings),
            "processing_time_ms": round(float(self.processing_time_ms), 2) if self.processing_time_ms is not None else None,
        }

    def to_dict(self) -> Dict[str, Any]:
        d = self.to_section6_dict()
        d.update({
            "measurement_status": self.measurement_status,
            "calibration_basis": self.calibration_basis,
            "error_sources": list(self.error_sources),
            "ai_estimation_disclaimer": self.ai_estimation_disclaimer,
            "bbox": self.bbox,
            "segmentation": self.segmentation,
            "pose": self.pose,
            "head_foot_detail": self.head_foot_detail,
            "depth_analysis": self.depth_analysis,
            "fusion_trace": self.fusion_trace,
            "relative_pixel_height": round(float(self.relative_pixel_height), 2),
            "geometry_audit": self.geometry_audit,
            "mode_b_metadata": self.mode_b_metadata,
        })
        return d


@dataclass
class FrameAnalysisResult:
    """Complete frame-level result including multi-person ranking, geometry, and telemetry."""
    image_id: str
    image_resolution: Tuple[int, int]
    persons: List[PersonMeasurementOutput] = field(default_factory=list)
    reference_objects: List[Dict[str, Any]] = field(default_factory=list)
    camera_geometry: Optional[Dict[str, Any]] = None
    multi_person_comparison: Optional[Dict[str, Any]] = None
    shooting_guidance: Optional[Dict[str, Any]] = None
    runtime_telemetry: Dict[str, Any] = field(default_factory=dict)
    total_processing_time_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image_id": self.image_id,
            "image_resolution": list(self.image_resolution),
            "person_count": len(self.persons),
            "persons": [p.to_dict() for p in self.persons],
            "reference_objects": list(self.reference_objects),
            "camera_geometry": self.camera_geometry,
            "multi_person_comparison": self.multi_person_comparison,
            "shooting_guidance": self.shooting_guidance,
            "runtime_telemetry": self.runtime_telemetry,
            "total_processing_time_ms": round(float(self.total_processing_time_ms), 2),
        }
