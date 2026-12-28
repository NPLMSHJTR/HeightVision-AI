"""Phase 02.2 Public Real-Photography Anthropometric & Calibrated Dataset Catalog & Loader.

Strict scientific honesty rules:
1. Explicitly distinguishes true measured physical stature (cm) vs 3D-mesh-derived height vs
   self-reported celebrity height vs unlabeled CV datasets.
2. Explicitly marks license terms, download availability (open vs gated registration vs CSV-only),
   camera calibration/intrinsics availability, in-scene metric reference presence, and subject IDs.
3. NEVER treats datasets lacking true height labels (or containing only silhouettes/faces) as
   calibrated real-photo full-body RGB height accuracy benchmarks.
4. Provides a clean, person-identity-isolated `RealPhotoSample` loader strictly tagged with
   `data_domain = "real_photo"`.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


REAL_PHOTO_HEIGHT_DATASETS: List[Dict[str, Any]] = [
    {
        "dataset_id": "uniquedata_body_measurements_hf",
        "name": "UniqueData / Body Measurements Dataset (Hugging Face Public Sample)",
        "url": "https://huggingface.co/datasets/UniqueData/body-measurements-dataset",
        "license": "CC BY-NC-ND 4.0 (Non-commercial research sample; full DB commercial)",
        "download_access": "open_public_huggingface_sample",
        "modality": "real_rgb_full_body_front_side_plus_tape_proofs",
        "scale": "315 public sample rows on Hugging Face (multi-view subject folders + JSON)",
        "has_true_height_cm_labels": True,
        "height_ground_truth_basis": "tape_measurement_with_proof_photos",
        "has_camera_intrinsics": False,
        "has_in_scene_metric_reference": False,
        "has_person_identity": True,
        "permitted_evaluation_role": "real_photo_mode_b_ai_visual_estimation_and_head_foot_audit",
        "prohibited_uses": [
            "Cannot be used to claim Mode A physical-reference calibration accuracy (no camera intrinsics or standardized in-scene reference object).",
            "Commercial redistribution prohibited under CC BY-NC-ND 4.0.",
        ],
        "notes": (
            "目前最容易在 Colab 直接合法拉取验证的公开真实全身摄影 + 真实体测身高样本集；"
            "适合独立验证 `real_photo` 分层的真实人体检测、两级分割、头脚定位及无参照物 Mode B 视觉估算基线。"
        ),
    },
    {
        "dataset_id": "shapy_hbw",
        "name": "SHAPY / HBW (Human Bodies in the Wild)",
        "url": "https://shapy.is.tue.mpg.de/",
        "license": "MPI-IS / ETH Non-Commercial Scientific Research License",
        "download_access": "gated_academic_registration_required",
        "modality": "real_in_the_wild_rgb_photos_plus_3d_body_scans",
        "scale": "Val: 10 subjects / 781 wild RGB photos (GT scans public); Test: 25 subjects / 1,762 photos (GT private eval server)",
        "has_true_height_cm_labels": True,
        "height_ground_truth_basis": "3d_body_scan_metric_stature_cm",
        "has_camera_intrinsics": False,
        "has_in_scene_metric_reference": False,
        "has_person_identity": True,
        "permitted_evaluation_role": "real_photo_mode_b_in_the_wild_benchmark",
        "prohibited_uses": [
            "Cannot bypass MPI registration/license; cannot evaluate Mode A camera-calibrated single-view metrology without intrinsics/reference."
        ],
        "notes": "CVPR 2022 权威野生真实照片 + 3D 体扫真值基准，验证集提供真实物理身高与围度真值，需学术注册下载。",
    },
    {
        "dataset_id": "amazon_bodym",
        "name": "Amazon BodyM (AWS Open Data Registry)",
        "url": "https://registry.opendata.aws/bodym/",
        "license": "CC BY-NC 4.0 (AWS Open Data)",
        "download_access": "open_public_aws_s3_no_sign_request",
        "modality": "frontal_and_lateral_binary_silhouettes_only",
        "scale": "8,978 silhouettes across 2,505 real subjects (Train + Test-A lab + Test-B wild)",
        "has_true_height_cm_labels": True,
        "height_ground_truth_basis": "physical_tailor_stadiometer_anthropometry_cm",
        "has_camera_intrinsics": False,
        "has_in_scene_metric_reference": False,
        "has_person_identity": True,
        "permitted_evaluation_role": "silhouette_anthropometric_prior_training_only",
        "prohibited_uses": [
            "Contains ONLY binary silhouettes (no raw RGB photographs) — STRICTLY PROHIBITED from being counted as full RGB real_photo detector/pose/calibration accuracy!"
        ],
        "notes": "2,505 名真人精确体测身高与 14 项体围数据，可合法免密从 AWS Open Data 获取，但因无原始 RGB 图像仅限轮廓先验研究。",
    },
    {
        "dataset_id": "barrington_farid_2022_forensic",
        "name": "Barrington & Farid (2022) Forensic Height & Weight Estimation Dataset",
        "url": "https://github.com/sbarrington/height_weight_estimation_data",
        "license": "No SPDX license declared in GitHub repo (academic research release)",
        "download_access": "csv_metadata_only_images_private",
        "modality": "tabular_csv_estimates_and_gt_only_no_public_images",
        "scale": "1,145 image entries, 58 subjects across 3 settings (corridor doorframe, reference-free studio, reference-object studio)",
        "has_true_height_cm_labels": True,
        "height_ground_truth_basis": "measured_participant_height_cm",
        "has_camera_intrinsics": False,
        "has_in_scene_metric_reference": True,
        "has_person_identity": True,
        "permitted_evaluation_role": "human_vs_expert_literature_baseline_reference_only",
        "prohibited_uses": [
            "Raw photographs are NOT publicly hosted in the GitHub repository due to participant privacy; cannot run visual inference."
        ],
        "notes": "经源码仓实查确认，仓库仅公开 2 份匿名 CSV（摄影测量专家/AI/众包误差对比表），不含原始照片。",
    },
    {
        "dataset_id": "egobody_ethz",
        "name": "EgoBody (ETH Zurich)",
        "url": "https://egobody.inf.ethz.ch/",
        "license": "ETH Zurich Non-Commercial Scientific Research License",
        "download_access": "gated_academic_registration_required",
        "modality": "calibrated_multiview_rgbd_kinect_hololens_smplx",
        "scale": "36 subjects, 125 sequences, multi-view calibrated RGB-D + 3D scene meshes",
        "has_true_height_cm_labels": True,
        "height_ground_truth_basis": "calibrated_multiview_rgbd_smplx_metric_mesh",
        "has_camera_intrinsics": True,
        "has_in_scene_metric_reference": False,
        "has_person_identity": True,
        "permitted_evaluation_role": "real_photo_calibrated_multiview_and_metric_depth_benchmark",
        "prohibited_uses": [
            "Mesh-derived stature carries ~1-2 cm scan/fitting difference vs barefoot stadiometer; gated registration required."
        ],
        "notes": "同时具备真实室内 RGB 影像、完整多视角相机内外参标定和真实米制 3D 尺度，最适合后续注册接入验证 Mode C 多视角几何与公制深度。",
    },
    {
        "dataset_id": "rich_mpi",
        "name": "RICH (Real scenes, Interaction, Contact and Humans)",
        "url": "https://rich.is.tue.mpg.de/",
        "license": "Max Planck Society Non-Commercial Scientific Research License",
        "download_access": "gated_academic_registration_required",
        "modality": "calibrated_4k_multiview_rgb_indoor_outdoor_3d_scans",
        "scale": "22 subjects, 142 multi-view 4K sequences across real indoor/outdoor scanned scenes",
        "has_true_height_cm_labels": True,
        "height_ground_truth_basis": "3d_body_scan_plus_calibrated_multiview_metric_world",
        "has_camera_intrinsics": True,
        "has_in_scene_metric_reference": False,
        "has_person_identity": True,
        "permitted_evaluation_role": "real_photo_calibrated_ground_plane_and_multiview_benchmark",
        "prohibited_uses": [
            "Non-commercial academic use only; requires MPI portal registration."
        ],
        "notes": "兼具 4K 真实室内外场景、精确相机内外参、真实地面接触标注与米制 3D 人体扫描，是评估地面接触与多视角标定的顶级实拍集。",
    },
    {
        "dataset_id": "fit3d_imar",
        "name": "FIT3D (IMAR)",
        "url": "https://fit3d.imar.ro/",
        "license": "IMAR Academic Non-Commercial Research License",
        "download_access": "gated_academic_registration_required",
        "modality": "calibrated_4cam_rgb_plus_12cam_vicon_mocap",
        "scale": "13 subjects, 4 calibrated RGB views synchronized with Vicon MoCap + SMPL-X/GHUM",
        "has_true_height_cm_labels": True,
        "height_ground_truth_basis": "vicon_mocap_and_smplx_metric_body_model",
        "has_camera_intrinsics": True,
        "has_in_scene_metric_reference": False,
        "has_person_identity": True,
        "permitted_evaluation_role": "real_photo_calibrated_multiview_and_posture_benchmark",
        "prohibited_uses": [
            "Indoor gym studio only; gated registration required."
        ],
        "notes": "4 路标定 RGB 相机 + Vicon 光学动捕真值，适合验证多视角标定及非站立/运动姿态拒识。",
    },
    {
        "dataset_id": "3dpw_mpi",
        "name": "3DPW (3D Poses in the Wild)",
        "url": "https://virtualhumans.mpi-inf.mpg.de/3DPW/",
        "license": "Max Planck Society Non-Commercial Scientific Research License",
        "download_access": "gated_academic_registration_required",
        "modality": "in_the_wild_moving_camera_rgb_plus_imu_smpl",
        "scale": "60 outdoor/indoor sequences, 7 actors, per-frame camera intrinsics/extrinsics",
        "has_true_height_cm_labels": True,
        "height_ground_truth_basis": "imu_fused_smpl_metric_body_shape",
        "has_camera_intrinsics": True,
        "has_in_scene_metric_reference": False,
        "has_person_identity": True,
        "permitted_evaluation_role": "real_photo_camera_geometry_and_wild_pose_benchmark",
        "prohibited_uses": [
            "Only 7 actors and SMPL shape-derived height (not direct stadiometer); non-commercial academic use only."
        ],
        "notes": "真实街头动态相机拍摄且带逐帧相机内参，但演员人数少且身高来自 SMPL 拟合，仅作辅助验证。",
    },
    {
        "dataset_id": "depth2height_rgbd",
        "name": "Depth2Height RGB-D Dataset",
        "url": "https://depth2height.github.io/",
        "license": "Academic Non-Commercial Research License",
        "download_access": "academic_request_or_project_page",
        "modality": "kinect_rgbd_multi_posture_stature",
        "scale": ">2,100 RGB-D frames across 10 postures (height range 158-184 cm)",
        "has_true_height_cm_labels": True,
        "height_ground_truth_basis": "measured_subject_height_cm",
        "has_camera_intrinsics": True,
        "has_in_scene_metric_reference": False,
        "has_person_identity": True,
        "permitted_evaluation_role": "rgbd_metric_depth_and_posture_benchmark",
        "prohibited_uses": [
            "Relies on active Kinect depth sensor; not representative of uncalibrated consumer RGB photos."
        ],
        "notes": "含真实身高与多姿态 Kinect RGB-D 数据，适合深度估计与姿态鲁棒性对照。",
    },
    {
        "dataset_id": "vip_attribute_excluded",
        "name": "VIP_attribute (Celebrity Web Attributes — EXCLUDED FROM HEIGHT GT)",
        "url": "https://www.face-rec.org/",
        "license": "Academic non-commercial",
        "download_access": "academic_request",
        "modality": "web_celebrity_face_and_portrait_images",
        "scale": "~1,026 celebrity portraits with web-scraped reported heights",
        "has_true_height_cm_labels": False,
        "height_ground_truth_basis": "unverified_self_reported_celebrity_web_bios_INVALID",
        "has_camera_intrinsics": False,
        "has_in_scene_metric_reference": False,
        "has_person_identity": True,
        "permitted_evaluation_role": "EXCLUDED_NOT_VALID_FOR_HEIGHT_METROLOGY",
        "prohibited_uses": [
            "STRICTLY EXCLUDED: Mostly portrait/upper-body crops and unreliable celebrity self-reported heights; violates scientific metrology requirements."
        ],
        "notes": "明确记录并拒绝将其当作真实身高评测集（网传明星身高误差大且多非完整全身照）。",
    },
    {
        "dataset_id": "public_cv_unlabeled_group",
        "name": "COCO / CrowdHuman / MPII / Open Images (Unlabeled for Physical Height)",
        "url": "https://cocodataset.org/",
        "license": "CC BY 4.0 / BSD / Research licenses",
        "download_access": "open_public",
        "modality": "in_the_wild_rgb_detection_seg_pose",
        "scale": "Millions of real RGB images without physical stature labels",
        "has_true_height_cm_labels": False,
        "height_ground_truth_basis": "none_unlabeled",
        "has_camera_intrinsics": False,
        "has_in_scene_metric_reference": False,
        "has_person_identity": False,
        "permitted_evaluation_role": "detection_segmentation_pose_and_rejection_audit_only",
        "prohibited_uses": [
            "STRICTLY PROHIBITED from entering MAE/RMSE height accuracy metrics (actual_height_cm MUST remain null)."
        ],
        "notes": "仅用于人体检测、分割、关键点及异常拒识测试，严格排除出真实身高 MAE/RMSE 统计。",
    },
]


@dataclass
class RealPhotoBenchmarkSample:
    """Standardized real-photograph record strictly tagged `data_domain='real_photo'`."""
    image_id: str
    person_id: str
    image_path: str
    dataset_source: str
    license: str
    actual_height_cm: Optional[float]
    height_ground_truth_basis: str
    has_camera_intrinsics: bool = False
    camera_matrix: Optional[List[List[float]]] = None
    has_reference_object: bool = False
    reference_object_type: Optional[str] = None
    reference_height_cm: Optional[float] = None
    view_angle: str = "front"  # front | side | oblique | unknown
    body_pose: str = "standing_straight"
    occlusion_level: str = "none"
    split: str = "test"
    data_domain: str = "real_photo"
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def parse_height_to_cm(raw_value: Any) -> Optional[float]:
    """Parse real-world height annotations cleanly into centimeters without inventing values."""
    if raw_value is None:
        return None
    if isinstance(raw_value, (int, float)):
        val = float(raw_value)
        if 1.0 <= val <= 2.5:  # meters
            return round(val * 100.0, 2)
        if 80.0 <= val <= 240.0:  # centimeters
            return round(val, 2)
        return None
    s = str(raw_value).strip().lower()
    if not s:
        return None
    # Match cm / m
    m_cm = re.search(r"(\d+(?:\.\d+)?)\s*cm", s)
    if m_cm:
        val = float(m_cm.group(1))
        return round(val, 2) if 80.0 <= val <= 240.0 else None
    m_m = re.search(r"(\d+(?:\.\d+)?)\s*m\b", s)
    if m_m:
        val = float(m_m.group(1)) * 100.0
        return round(val, 2) if 80.0 <= val <= 240.0 else None
    # Match feet/inches e.g. 5'10" or 5 ft 10 in
    m_ft = re.search(r"(\d+)\s*(?:'|ft|feet)\s*(\d+(?:\.\d+)?)?", s)
    if m_ft:
        ft = float(m_ft.group(1))
        inch = float(m_ft.group(2)) if m_ft.group(2) else 0.0
        cm = (ft * 12.0 + inch) * 2.54
        return round(cm, 2) if 80.0 <= cm <= 240.0 else None
    # Bare number
    m_num = re.fullmatch(r"\d+(?:\.\d+)?", s)
    if m_num:
        val = float(s)
        if 1.0 <= val <= 2.5:
            return round(val * 100.0, 2)
        if 80.0 <= val <= 240.0:
            return round(val, 2)
    return None


def validate_real_photo_person_isolation(samples: List[RealPhotoBenchmarkSample]) -> Tuple[bool, List[str]]:
    """Ensure zero person_id overlap across train/val/test splits in real_photo benchmarks."""
    seen: Dict[str, str] = {}
    leaks: List[str] = []
    for s in samples:
        if s.person_id in seen and seen[s.person_id] != s.split:
            leaks.append(f"person_id={s.person_id} leaked across {seen[s.person_id]} and {s.split}")
        seen[s.person_id] = s.split
    return (len(leaks) == 0), leaks


def get_real_photo_survey_summary() -> Dict[str, Any]:
    """Return structured Phase 02.2 public real-photography dataset research archive."""
    usable_with_true_height_rgb = [
        d["dataset_id"]
        for d in REAL_PHOTO_HEIGHT_DATASETS
        if d["has_true_height_cm_labels"]
        and "silhouette" not in d["modality"]
        and "no_public_images" not in d["modality"]
    ]
    open_download_rgb = [
        d["dataset_id"]
        for d in REAL_PHOTO_HEIGHT_DATASETS
        if d["has_true_height_cm_labels"]
        and d["download_access"].startswith("open_public")
        and "silhouette" not in d["modality"]
    ]
    calibrated_multiview_gated = [
        d["dataset_id"]
        for d in REAL_PHOTO_HEIGHT_DATASETS
        if d["has_true_height_cm_labels"] and d["has_camera_intrinsics"]
    ]
    return {
        "phase": "02.2",
        "total_datasets_surveyed": len(REAL_PHOTO_HEIGHT_DATASETS),
        "usable_rgb_with_true_height": usable_with_true_height_rgb,
        "immediately_downloadable_open_rgb_with_true_height": open_download_rgb,
        "calibrated_camera_multiview_datasets": calibrated_multiview_gated,
        "scientific_policy": (
            "严禁将无真实身高真值的公开人体图像集（COCO/CrowdHuman/MPII/Open Images）或未核实明星自报数据集（VIP_attribute）"
            "计入真实身高测量精度；严禁将纯轮廓集（BodyM）冒充原始 RGB 实拍端到端精度；"
            "所有真实摄影样本严格划归独立 `real_photo` 分层，绝不与 `calibrated_3d_pinhole_projection` 混合计算 MAE/RMSE。"
        ),
        "datasets": REAL_PHOTO_HEIGHT_DATASETS,
    }


def export_real_photo_survey_json(output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(get_real_photo_survey_summary(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path
