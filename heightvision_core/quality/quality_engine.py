"""Measurement Quality Engine & Intelligent Shooting Guidance Wizard.

Every score is computed strictly from verifiable algorithmic metrics (zero randomness).
Evaluates all 10 mandated factors:
1. Body completeness
2. Head top localization quality
3. Foot bottom localization quality
4. Body occlusion & posture suitability
5. Reference object detection quality
6. Reference physical size reliability
7. Camera calibration quality
8. Perspective correction quality
9. Person-to-reference depth alignment
10. Multi-model prediction agreement
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from heightvision_core.schemas import (
    CameraGeometryResult,
    DepthAnalysisResult,
    FusionTrace,
    HeadFootLocalization,
    PoseAnalysisResult,
    QualityAssessment,
    ReferenceObjectResult,
    SegmentationResult,
    ShootingGuidance,
)


class MeasurementQualityEngine:
    """Computes algorithmic measurement confidence grades and diagnostic explanations."""

    DEFAULT_WEIGHTS: Dict[str, float] = {
        "body_completeness": 0.14,
        "head_localization": 0.12,
        "foot_localization": 0.12,
        "occlusion_and_posture": 0.10,
        "reference_detection": 0.12,
        "reference_size_reliability": 0.08,
        "camera_calibration": 0.08,
        "perspective_correction": 0.08,
        "depth_alignment": 0.08,
        "multi_model_consistency": 0.08,
    }

    def evaluate(
        self,
        measurement_mode: str,
        seg: Optional[SegmentationResult],
        pose: Optional[PoseAnalysisResult],
        head_foot: Optional[HeadFootLocalization],
        reference: Optional[ReferenceObjectResult],
        geometry: Optional[CameraGeometryResult],
        depth: Optional[DepthAnalysisResult],
        fusion: Optional[FusionTrace],
    ) -> QualityAssessment:
        reasons: List[str] = []
        recommendations: List[str] = []

        # 1. Body completeness
        comp_score = float(seg.completeness_ratio) if seg is not None else 0.50
        if seg is not None:
            if seg.touches_top_border:
                reasons.append("人物头顶被画面上边缘裁切或紧贴边缘。")
                recommendations.append("向后退一步或调整构图，使头顶上方留出充足空间。")
            if seg.touches_bottom_border:
                reasons.append("人物脚部被画面下边缘裁切，无法确认完整地面接触点。")
                recommendations.append("拍摄完整全身，确保双脚脚底和地面清晰入画。")

        # 2. Head localization
        head_score = float(head_foot.head_quality_score) if head_foot is not None else 0.0
        if head_foot is None or head_foot.head_top_xy is None:
            reasons.append("头顶关键点定位失败。")
            recommendations.append("确保头部清晰无遮挡，或在工作台中手动修正头顶定位。")
        elif head_foot.hat_detected:
            reasons.append("检测到人物佩戴帽子/厚重头饰，颅顶位置存在补偿不确定性。")
            recommendations.append("建议摘除帽子后重拍，或在工作台中人工微调真实颅顶位置。")

        # 3. Foot localization
        foot_score = float(head_foot.foot_quality_score) if head_foot is not None else 0.0
        if head_foot is None or head_foot.foot_bottom_xy is None:
            reasons.append("脚底地面接触点定位失败。")
            recommendations.append("上传脚部无遮挡的完整全身照，避免地面阴影或杂物遮盖双脚。")

        # 4. Occlusion & posture
        occ_score = 1.0
        if pose is not None:
            occ_score = float(np.clip(1.0 - pose.occlusion_ratio, 0.0, 1.0))
            if pose.occlusion_level in ("moderate", "heavy"):
                reasons.append(f"人物存在明显遮挡（遮挡等级: {pose.occlusion_level}, 缺失率 {pose.occlusion_ratio*100:.0f}%）。")
                recommendations.append("移除前景遮挡物，保持人物躯干和四肢完整可见。")
            if not pose.is_suitable_for_standing_height:
                occ_score *= 0.40
                reasons.append(f"人物当前姿态为 '{pose.posture}'，不适合直接测量站立身高。")
                recommendations.append("请让人物自然直立、双脚平踩地面、目视前方后再拍摄。")
        else:
            occ_score = 0.35

        # 5 & 6. Reference detection & physical size reliability
        if measurement_mode == "multiview_geometry":
            ref_det_score = 0.92
            ref_size_score = 0.92
        elif reference is not None:
            size_px_factor = float(np.clip(reference.pixel_height / 60.0, 0.25, 1.0))
            aspect_penalty = float(np.clip(1.0 - reference.perspective_aspect_error * 1.5, 0.35, 1.0))
            ref_det_score = float(np.clip(reference.detection_confidence * size_px_factor * aspect_penalty, 0.0, 1.0))
            ref_size_score = float(np.clip(reference.size_reliability, 0.0, 1.0))
            if reference.pixel_height < 30.0:
                reasons.append(f"参照物在图像中过小（高度仅 {reference.pixel_height:.1f}px），会放大比例误差。")
                recommendations.append("使用更大尺寸的参照物（如 A4 纸、1 米标尺或棋盘格标定板）。")
            if reference.size_reliability < 0.80:
                reasons.append(f"参照物 ({reference.object_type}) 尺寸标准性有限（可靠性 {reference.size_reliability:.2f}）。")
                recommendations.append("建议实测参照物精确尺寸后手动输入，或改用标准 A4 纸/标尺。")
        else:
            ref_det_score = 0.0
            ref_size_score = 0.0
            reasons.append("画面中缺少已知物理尺寸的可靠参照物，无法完成绝对尺寸标定。")
            recommendations.append("在人物身旁同一深度平面放置标准参照物（如 A4 纸或标尺）。")

        # 7 & 8. Camera calibration & perspective quality
        calib_score = float(geometry.calibration_quality_score) if geometry is not None else 0.35
        persp_score = float(geometry.perspective_quality_score) if geometry is not None else 0.40
        if geometry is not None:
            if not geometry.has_real_intrinsics:
                reasons.append("缺少真实相机内参标定文件，相机几何分析存在不确定性。")
            if geometry.ground_plane_uncertain:
                persp_score *= 0.78
                reasons.append("地面平面几何不确定性偏高，无法保证单视图地平面投影精度。")
            if geometry.perspective_distortion_level in ("high", "severe"):
                reasons.append(
                    f"图片存在明显透视畸变 (估计俯仰角 {geometry.estimated_pitch_deg or 0.0:.1f}°, 等级: {geometry.perspective_distortion_level})。"
                )
                recommendations.append("将相机高度尽量放至人物腰胸位置并保持水平正对拍摄，避免俯拍或仰拍。")
        if reference is not None:
            if reference.placement_type == "handheld":
                reasons.append("参照物为手持放置，缺乏可靠地面坐标关系，存在前后倾斜与深度偏差风险。")
                recommendations.append("优先使用落地标尺/门框，或固定平面参照物并标定离地高度。")
            if reference.pnp_reprojection_error_px is not None and not reference.reference_pose_valid:
                reasons.append("solvePnP 位姿未通过标定内参/尺寸核验（重投影误差为零不等同于身高测量正确）。")
            if reference.is_grounded_on_floor is False and geometry is not None and geometry.camera_height_source == "unknown":
                reasons.append("非落地悬浮参照物且相机离地高度未知，缺乏完整三维几何约束。")

        # 9. Depth alignment & 3-way cross-validation between person, reference, and floor
        if measurement_mode == "multiview_geometry":
            depth_score = 0.92
        elif depth is not None and (depth.floating_feet_suspected or depth.cross_validation_status == "severe_conflict"):
            depth_score = 0.10
            reasons.append("检测到人物脚部疑似悬空/站台阶或 PnP-单目深度-Criminisi 严重物理矛盾。")
            recommendations.append("请确保人物双脚平踏在与参照物相同的真实地面平面，避免站在台阶、坡面或垫高物上。")
        elif depth is not None and depth.cross_validation_status == "moderate_conflict":
            depth_score = 0.35
            reasons.append("PnP、单目深度与地平面几何存在中度冲突，已降低测量可信等级。")
            recommendations.append("尽量将人物与参照物置于同一水平地面且距离相近位置重新拍摄。")
        elif depth is not None and depth.depth_ratio_person_to_ref is not None:
            disc = depth.depth_discrepancy_ratio
            if disc <= 0.06:
                depth_score = 0.95
            elif disc <= 0.15:
                depth_score = float(np.clip(0.95 - (disc - 0.06) * 3.5, 0.50, 0.95))
                reasons.append(f"人物与参照物存在轻度深度差异 ({disc*100:.1f}%)。")
                recommendations.append("尽量让参照物与人物站在同一垂直平面上。")
            else:
                depth_score = float(np.clip(0.50 - (disc - 0.15) * 2.0, 0.05, 0.50))
                reasons.append(
                    f"人物与参照物深度差异显著 ({disc*100:.1f}%, 深度比≈{depth.depth_ratio_person_to_ref:.2f})，存在严重比例透视误差风险。"
                )
                recommendations.append("将参照物移至人物紧邻同深度位置，避免前后错位拍摄。")
        elif reference is None:
            depth_score = 0.25
        else:
            depth_score = 0.55

        # 10. Multi-model prediction agreement
        if fusion is not None:
            consistency_score = float(fusion.agreement_score)
            if fusion.conflict_detected:
                consistency_score *= 0.80
                reasons.extend(fusion.conflict_details)
        else:
            consistency_score = 0.50

        components = {
            "body_completeness": comp_score,
            "head_localization": head_score,
            "foot_localization": foot_score,
            "occlusion_and_posture": occ_score,
            "reference_detection": ref_det_score,
            "reference_size_reliability": ref_size_score,
            "camera_calibration": calib_score,
            "perspective_correction": persp_score,
            "depth_alignment": depth_score,
            "multi_model_consistency": consistency_score,
        }

        overall = float(sum(components[k] * w for k, w in self.DEFAULT_WEIGHTS.items()))

        # Hard scientific quality caps (never claim high confidence under fatal defects!)
        fatal_defect = (
            measurement_mode == "rejected"
            or head_score < 0.20
            or foot_score < 0.20
            or (depth is not None and (depth.floating_feet_suspected or depth.cross_validation_status == "severe_conflict"))
            or (pose is not None and pose.posture in ("sitting", "crouching"))
            or (pose is not None and pose.occlusion_ratio > 0.55)
            or (geometry is not None and geometry.perspective_distortion_level == "severe" and not geometry.has_real_intrinsics)
        )
        if fatal_defect:
            overall = min(overall, 0.32)
        elif depth is not None and depth.cross_validation_status == "moderate_conflict":
            overall = min(overall, 0.48)
        elif measurement_mode == "ai_visual_estimation":
            # Uncalibrated visual estimation can NEVER be graded high_confidence
            overall = min(overall, 0.52)
        elif reference is not None and depth is not None and depth.depth_discrepancy_ratio > 0.25:
            overall = min(overall, 0.45)
        elif geometry is not None and geometry.ground_plane_uncertain and not geometry.has_real_intrinsics:
            overall = min(overall, 0.52)
        elif reference is not None and reference.placement_type == "handheld" and (depth is None or depth.same_depth_plane is not True):
            overall = min(overall, 0.50)
        elif (
            reference is not None
            and reference.is_grounded_on_floor is False
            and geometry is not None
            and geometry.camera_height_source == "unknown"
            and (depth is None or not depth.is_metric_depth)
        ):
            overall = min(overall, 0.52)

        overall = float(np.clip(overall, 0.0, 1.0))

        # Phase 02 5-grade system: HIGH | MEDIUM | LOW | UNRELIABLE | REJECTED
        if measurement_mode == "rejected":
            grade, grade_zh = "REJECTED", "已拒绝测量"
        elif overall >= 0.78:
            grade, grade_zh = "HIGH", "高可信度"
        elif overall >= 0.55:
            grade, grade_zh = "MEDIUM", "中可信度"
        elif overall >= 0.35:
            grade, grade_zh = "LOW", "低可信度（仅供参考）"
        else:
            grade, grade_zh = "UNRELIABLE", "不可靠（不应提供可信身高）"

        # Deduplicate while preserving order
        reasons = list(dict.fromkeys(reasons))
        recommendations = list(dict.fromkeys(recommendations))

        return QualityAssessment(
            overall_score=overall,
            grade=grade,
            grade_zh=grade_zh,
            component_scores=components,
            reasons=reasons,
            recommendations=recommendations,
        )


class ShootingGuidanceEngine:
    """Automatic image suitability inspector and actionable shooting wizard."""

    def generate(
        self,
        num_persons: int,
        segs: List[SegmentationResult],
        poses: List[PoseAnalysisResult],
        head_feet: List[HeadFootLocalization],
        references: List[ReferenceObjectResult],
        geometry: Optional[CameraGeometryResult],
        depths: List[DepthAnalysisResult],
    ) -> ShootingGuidance:
        issues: List[str] = []
        tips: List[str] = []

        if num_persons == 0:
            issues.append("未在画面中检测到有效人物。")
            tips.append("请上传包含清晰人物主体的正面或微侧面全身照片。")
            return ShootingGuidance(image_suitable=False, issues_detected=issues, actionable_tips=tips)

        if not references:
            issues.append("缺少已知尺寸参照物，无法进行可靠的绝对身高标定测量（当前仅可进行 AI 视觉估算）。")
            tips.append("在人物身旁放置 A4 纸、标尺、银行卡或标定板，并在工作台中确认参照物尺寸。")

        if geometry is not None:
            if geometry.perspective_distortion_level in ("high", "severe"):
                issues.append(
                    f"图片存在明显透视畸变（估计相机俯仰角 {geometry.estimated_pitch_deg or 0.0:.1f}°）。"
                )
                tips.append("尽量将手机/相机保持水平并与人物身体中部等高，避免过度俯拍或仰拍。")
            if geometry.lens_distortion_score > 0.45 and not geometry.distortion_corrected:
                issues.append("画面边缘存在明显广角镜头畸变，可能影响边缘人物身高比例。")
                tips.append("改用主摄 1x–2x 焦段拍摄，避免超广角镜头，或先完成棋盘格相机畸变标定。")

        for idx in range(num_persons):
            pid = f"person_{idx+1:03d}"
            seg = segs[idx] if idx < len(segs) else None
            pose = poses[idx] if idx < len(poses) else None
            hf = head_feet[idx] if idx < len(head_feet) else None
            dep = depths[idx] if idx < len(depths) else None

            if seg and seg.touches_top_border:
                issues.append(f"{pid} 头顶被画面上边缘裁切，无法准确定位头顶。")
                tips.append("重新构图确保头顶上方留白充足。")
            if (seg and seg.touches_bottom_border) or (hf and hf.foot_bottom_xy is None):
                issues.append(f"{pid} 脚部被遮挡或被画面裁切，请上传完整全身照片。")
                tips.append("确保双脚鞋底及地面接触位置完全可见。")
            if pose and not pose.is_suitable_for_standing_height:
                issues.append(f"{pid} 当前处于 {pose.posture} 状态，不适合直接测量站立身高。")
                tips.append("请人物自然站直、双腿伸直、避免弯腰/蹲坐/踮脚。")
            if pose and pose.occlusion_level in ("moderate", "heavy"):
                issues.append(f"{pid} 存在中重度人体遮挡（缺失关键点 {pose.occlusion_ratio*100:.0f}%）。")
                tips.append("请避免障碍物或人群遮挡待测人物。")
            if dep and dep.depth_discrepancy_ratio > 0.12:
                issues.append(f"{pid} 与参照物不在同一深度平面（差异 {dep.depth_discrepancy_ratio*100:.1f}%），可能产生比例误差。")
                tips.append("将参照物放在人物紧邻同一垂直平面位置。")

        issues = list(dict.fromkeys(issues))
        tips = list(dict.fromkeys(tips))
        # Image is suitable for reliable calibration only if no fatal geometry/crop/reference/posture blockers exist
        fatal_keywords = ("裁切", "脚部被遮挡", "不适合直接测量", "未在画面中检测到", "严重")
        has_fatal = any(any(kw in iss for kw in fatal_keywords) for iss in issues)
        suitable = (not has_fatal) and (len(references) > 0) and (num_persons > 0)

        return ShootingGuidance(
            image_suitable=suitable,
            issues_detected=issues,
            actionable_tips=tips,
        )
