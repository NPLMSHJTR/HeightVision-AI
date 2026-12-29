"""Phase 03 Five-Stratum Real-Photography Dataset Architecture, Compliance Audit & BodyM Analyzer.

Implements Section 4 & Section 6.1 requirements:
1. Five strictly isolated real-photo strata:
   - `real_photo_mode_a`: calibrated camera geometry or verified known-size reference object
   - `real_photo_mode_b`: real RGB photos with true stature labels but lacking metric calibration
   - `real_photo_multiview`: synchronized / calibrated multi-view real photography
   - `real_photo_occlusion`: occluded, cropped, and complex-pose stress photographs
   - `real_photo_unlabeled`: real photos lacking true physical stature labels (qualitative ONLY)
2. Dual anti-leakage integrity checker:
   - Enforces ZERO `person_id` overlap across `train / val / test` splits.
   - Enforces ZERO `video_sequence_id` overlap across `train / val / test` splits
     (prevents consecutive video frames from leaking across splits).
   - Enforces strict domain isolation between `synthetic_3d` and `real_photo_*` strata.
3. Comprehensive 14-dataset compliance & licensing audit (RICH, EgoBody, Human3.6M,
   MPI-INF-3DHP, Amazon BodyM, UniqueData, SHAPY/HBW, FIT3D, 3DPW, Depth2Height,
   Barrington & Farid, VIP_attribute, COCO/CrowdHuman/MPII/OpenImages).
4. Legal, read-only public Amazon BodyM (CC BY-NC 4.0) train-split CSV analyzer for
   independent anthropometric allometry statistics (ZERO raw image redistribution!).
"""

from __future__ import annotations

import csv
import io
import json
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


REAL_PHOTO_STRATA = (
    "real_photo_mode_a",
    "real_photo_mode_b",
    "real_photo_multiview",
    "real_photo_occlusion",
    "real_photo_unlabeled",
)

BODYM_PUBLIC_TRAIN_URLS: Dict[str, str] = {
    "measurements_csv": "https://amazon-bodym.s3.us-west-2.amazonaws.com/train/measurements.csv",
    "hwg_metadata_csv": "https://amazon-bodym.s3.us-west-2.amazonaws.com/train/hwg_metadata.csv",
    "testA_measurements_csv": "https://amazon-bodym.s3.us-west-2.amazonaws.com/testA/measurements.csv",
    "testA_hwg_metadata_csv": "https://amazon-bodym.s3.us-west-2.amazonaws.com/testA/hwg_metadata.csv",
    "testB_measurements_csv": "https://amazon-bodym.s3.us-west-2.amazonaws.com/testB/measurements.csv",
    "testB_hwg_metadata_csv": "https://amazon-bodym.s3.us-west-2.amazonaws.com/testB/hwg_metadata.csv",
}


PHASE03_REAL_DATASET_AUDIT: List[Dict[str, Any]] = [
    {
        "dataset_id": "rich_mpi",
        "name": "RICH (Real scenes, Interaction, Contact and Humans)",
        "official_source": "Max Planck Institute for Intelligent Systems (MPI-IS, CVPR 2022)",
        "official_download_url": "https://rich.is.tue.mpg.de/",
        "license": "MPI-IS Non-Commercial Scientific Research License",
        "research_restrictions": "Non-commercial academic research only; signed portal license required.",
        "commercial_use_allowed": False,
        "model_training_allowed": True,
        "redistribution_allowed": False,
        "registration_required": True,
        "has_real_rgb_photos": True,
        "has_camera_intrinsics": True,
        "has_camera_extrinsics": True,
        "has_3d_body_coords": True,
        "has_true_stadiometer_height": False,
        "height_label_type": "3d_body_scan_and_smplx_metric_mesh",
        "smpl_vs_true_height_note": (
            "提供高精 3D 人体扫描与多视角标定 SMPL-X 网格及顶点级地面接触标注，具备真实米制世界尺度，"
            "但网格拟合身高与裸足测高仪读数仍可能存在 1–2 cm 差异，不可直接宣称等同医疗测高仪真值。"
        ),
        "has_person_identity_mapping": True,
        "absolute_scale_recoverable": True,
        "suitable_modes": ["Mode A (calibrated geometry/ground contact)", "Mode C (multiview 3D)"],
        "target_stratum": "real_photo_multiview",
        "prohibited_uses": [
            "No unauthorized scraping or redistribution of 4K images/scans.",
            "Must NOT split consecutive frames from the same sequence across train/test.",
        ],
    },
    {
        "dataset_id": "egobody_ethz",
        "name": "EgoBody (ETH Zurich / Microsoft)",
        "official_source": "ETH Zurich Computer Vision and Geometry Group (ECCV 2022)",
        "official_download_url": "https://egobody.inf.ethz.ch/",
        "license": "CC BY-NC-SA 4.0 + ETH Zurich Research Agreement",
        "research_restrictions": "Non-commercial research only; registration at egobody.inf.ethz.ch required.",
        "commercial_use_allowed": False,
        "model_training_allowed": True,
        "redistribution_allowed": False,
        "registration_required": True,
        "has_real_rgb_photos": True,
        "has_camera_intrinsics": True,
        "has_camera_extrinsics": True,
        "has_3d_body_coords": True,
        "has_true_stadiometer_height": False,
        "height_label_type": "calibrated_multiview_rgbd_smplx_mesh",
        "smpl_vs_true_height_note": (
            "具备多台 Azure Kinect RGB-D + HoloLens 2 标定内外参（kinect_cam_params / holo_to_kinect12.json）"
            "和真实室内 3D 场景网格，可恢复绝对米制尺度，但人物身高来自多视角 SMPL-X 拟合而非独立测高仪。"
        ),
        "has_person_identity_mapping": True,
        "absolute_scale_recoverable": True,
        "suitable_modes": ["Mode C (multiview 3D)", "Mode A (metric RGB-D geometry audit)"],
        "target_stratum": "real_photo_multiview",
        "prohibited_uses": [
            "Do not treat SMPL-X fitted height as stadiometer ground truth without noting ~1-2 cm fitting residual.",
            "Cannot redistribute raw Kinect/HoloLens frames.",
        ],
    },
    {
        "dataset_id": "human36m_imar",
        "name": "Human3.6M",
        "official_source": "Institute of Mathematics of the Romanian Academy (IMAR, TPAMI 2014)",
        "official_download_url": "http://vision.imar.ro/human3.6m/",
        "license": "IMAR Strict Academic Research License (DUA)",
        "research_restrictions": "Strict non-commercial academic use; institutional registration and approval required.",
        "commercial_use_allowed": False,
        "model_training_allowed": True,
        "redistribution_allowed": False,
        "registration_required": True,
        "has_real_rgb_photos": True,
        "has_camera_intrinsics": True,
        "has_camera_extrinsics": True,
        "has_3d_body_coords": True,
        "has_true_stadiometer_height": False,
        "height_label_type": "3d_mocap_skeleton_joints_mm_only",
        "smpl_vs_true_height_note": (
            "提供 4 路标定相机内外参及毫米级 3D 动捕关节点（11 名演员），但官方元数据未发布裸足测高仪真实身高，"
            "且 3D 头部顶点/足底关节点与颅顶-鞋底物理身高存在系统差，不可直接当作真实身高真值！"
        ),
        "has_person_identity_mapping": True,
        "absolute_scale_recoverable": True,
        "suitable_modes": ["Mode C (multiview 3D triangulation validation)", "Pose/Geometry benchmark"],
        "target_stratum": "real_photo_multiview",
        "prohibited_uses": [
            "STRICTLY PROHIBITED from pretending 3D joint head-to-ankle distance equals stadiometer stature.",
            "No redistribution; indoor lab green-screen domain does not reflect wild photography.",
        ],
    },
    {
        "dataset_id": "mpi_inf_3dhp",
        "name": "MPI-INF-3DHP",
        "official_source": "Max Planck Institute for Informatics (MPI-INF, 3DV 2017)",
        "official_download_url": "https://vcai.mpi-inf.mpg.de/3dhp-dataset/",
        "license": "MPI-INF Non-Commercial Academic License",
        "research_restrictions": "Academic non-commercial research only.",
        "commercial_use_allowed": False,
        "model_training_allowed": True,
        "redistribution_allowed": False,
        "registration_required": True,
        "has_real_rgb_photos": True,
        "has_camera_intrinsics": True,
        "has_camera_extrinsics": True,
        "has_3d_body_coords": True,
        "has_true_stadiometer_height": False,
        "height_label_type": "markerless_multiview_3d_pose_mm",
        "smpl_vs_true_height_note": (
            "14 路多视角标定室内外（含室外测试集 TS1–TS6）无标记 3D 姿态数据，含毫米级 3D 骨架坐标与内外参，"
            "但缺少独立测高仪身高真值，适合验证多视角 3D 几何与关键点定位，不能替代真实身高标注集。"
        ),
        "has_person_identity_mapping": True,
        "absolute_scale_recoverable": True,
        "suitable_modes": ["Mode C (multiview geometry)", "Occlusion & outdoor pose audit"],
        "target_stratum": "real_photo_occlusion",
        "prohibited_uses": [
            "Do not treat 3D pose head-top joint as verified stadiometer stature.",
        ],
    },
    {
        "dataset_id": "amazon_bodym",
        "name": "Amazon BodyM (AWS Open Data Registry)",
        "official_source": "Amazon / Ruiz et al., 3DV 2022 ('Human Body Measurement Estimation with Adversarial Augmentation')",
        "official_download_url": "https://registry.opendata.aws/bodym/",
        "license": "CC BY-NC 4.0",
        "research_restrictions": "Non-commercial research use (CC BY-NC 4.0); publicly readable on AWS S3 without sign-in.",
        "commercial_use_allowed": False,
        "model_training_allowed": True,
        "redistribution_allowed": False,
        "registration_required": False,
        "has_real_rgb_photos": False,
        "has_camera_intrinsics": False,
        "has_camera_extrinsics": False,
        "has_3d_body_coords": False,
        "has_true_stadiometer_height": True,
        "height_label_type": "physical_tailor_3d_scan_stature_cm",
        "smpl_vs_true_height_note": (
            "关键审计结论：包含 2,505 名真实受试者的 14 项厘米级体测真值（含 height、shoulder-breadth、leg-length 等）"
            "及 8,978 张正/侧面二值轮廓图（无原始 RGB 照片！）；官方 BMnet 将 height/weight/gender 作为【输入条件】"
            "预测围度，而非从单张 RGB 照片预测身高！极适合用于合法训练/校验无泄露的 Mode B 异速生长比例先验。"
        ),
        "has_person_identity_mapping": True,
        "absolute_scale_recoverable": False,
        "suitable_modes": ["Mode B (anthropometric prior & allometry training/analysis ONLY)"],
        "target_stratum": "real_photo_mode_b",
        "prohibited_uses": [
            "NO raw RGB images — NEVER count BodyM silhouette results as raw RGB detector/pose/Mode A accuracy!",
            "Commercial use prohibited under CC BY-NC 4.0.",
        ],
    },
    {
        "dataset_id": "uniquedata_body_measurements_hf",
        "name": "UniqueData / Body Measurements Dataset (HF Public Sample)",
        "official_source": "UniqueData on Hugging Face Hub",
        "official_download_url": "https://huggingface.co/datasets/UniqueData/body-measurements-dataset",
        "license": "CC BY-NC-ND 4.0 (Public research sample)",
        "research_restrictions": "Non-commercial, no-derivatives research evaluation only.",
        "commercial_use_allowed": False,
        "model_training_allowed": False,
        "redistribution_allowed": False,
        "registration_required": False,
        "has_real_rgb_photos": True,
        "has_camera_intrinsics": False,
        "has_camera_extrinsics": False,
        "has_3d_body_coords": False,
        "has_true_stadiometer_height": True,
        "height_label_type": "tape_measurement_with_proof_photos_cm",
        "smpl_vs_true_height_note": (
            "含 21 名带真实体测身高标签的真人自然全身 RGB 照片（另 2 名无标签已隔离剔除），无相机内参或标准参照物，"
            "是当前可在 Colab 合法零障碍拉取的独立 Mode B 实拍测试基准（绝不参与训练调参）。"
        ),
        "has_person_identity_mapping": True,
        "absolute_scale_recoverable": False,
        "suitable_modes": ["Mode B (held-out real-photo test set)"],
        "target_stratum": "real_photo_mode_b",
        "prohibited_uses": [
            "NEVER train or tune Mode B bias/parameters on these 21 held-out subjects.",
            "Cannot claim Mode A calibrated accuracy; no redistribution of photos.",
        ],
    },
    {
        "dataset_id": "shapy_hbw",
        "name": "SHAPY / HBW (Human Bodies in the Wild)",
        "official_source": "MPI-IS / ETH Zurich (CVPR 2022)",
        "official_download_url": "https://shapy.is.tue.mpg.de/",
        "license": "MPI-IS Non-Commercial Scientific Research License",
        "research_restrictions": "Academic registration required; test GT hosted on private evaluation server.",
        "commercial_use_allowed": False,
        "model_training_allowed": True,
        "redistribution_allowed": False,
        "registration_required": True,
        "has_real_rgb_photos": True,
        "has_camera_intrinsics": False,
        "has_camera_extrinsics": False,
        "has_3d_body_coords": True,
        "has_true_stadiometer_height": True,
        "height_label_type": "3d_body_scan_metric_stature_cm",
        "smpl_vs_true_height_note": "野生自然真实照片 + 独立高精度 3D 体扫身高真值（Val 10 人/781 图，Test 25 人/1,762 图）。",
        "has_person_identity_mapping": True,
        "absolute_scale_recoverable": False,
        "suitable_modes": ["Mode B (wild real-photo benchmark)"],
        "target_stratum": "real_photo_mode_b",
        "prohibited_uses": ["No bypassing MPI registration; no camera intrinsics for Mode A."],
    },
    {
        "dataset_id": "fit3d_imar",
        "name": "FIT3D (IMAR)",
        "official_source": "IMAR Bucharest (2022)",
        "official_download_url": "https://fit3d.imar.ro/",
        "license": "IMAR Academic Non-Commercial License",
        "research_restrictions": "Academic registration required.",
        "commercial_use_allowed": False,
        "model_training_allowed": True,
        "redistribution_allowed": False,
        "registration_required": True,
        "has_real_rgb_photos": True,
        "has_camera_intrinsics": True,
        "has_camera_extrinsics": True,
        "has_3d_body_coords": True,
        "has_true_stadiometer_height": False,
        "height_label_type": "vicon_mocap_and_smplx_metric_body",
        "smpl_vs_true_height_note": "4 路标定相机 + Vicon 动捕真值（13 名受试者），适合多视角几何与运动姿态拒识测试。",
        "has_person_identity_mapping": True,
        "absolute_scale_recoverable": True,
        "suitable_modes": ["Mode C (multiview 3D)", "Complex pose rejection"],
        "target_stratum": "real_photo_multiview",
        "prohibited_uses": ["Indoor studio only; gated license."],
    },
    {
        "dataset_id": "3dpw_mpi",
        "name": "3DPW (3D Poses in the Wild)",
        "official_source": "MPI-INF (ECCV 2018)",
        "official_download_url": "https://virtualhumans.mpi-inf.mpg.de/3DPW/",
        "license": "MPI-INF Non-Commercial Research License",
        "research_restrictions": "Academic non-commercial registration required.",
        "commercial_use_allowed": False,
        "model_training_allowed": True,
        "redistribution_allowed": False,
        "registration_required": True,
        "has_real_rgb_photos": True,
        "has_camera_intrinsics": True,
        "has_camera_extrinsics": True,
        "has_3d_body_coords": True,
        "has_true_stadiometer_height": False,
        "height_label_type": "imu_fused_smpl_body_shape",
        "smpl_vs_true_height_note": "仅 7 名演员，身高为 SMPL 拟合推导，不作为独立测高仪真值。",
        "has_person_identity_mapping": True,
        "absolute_scale_recoverable": True,
        "suitable_modes": ["Camera geometry & wild pose/occlusion audit"],
        "target_stratum": "real_photo_occlusion",
        "prohibited_uses": ["Do not equate SMPL height with medical stadiometer height."],
    },
    {
        "dataset_id": "depth2height_rgbd",
        "name": "Depth2Height RGB-D Dataset",
        "official_source": "Depth2Height Research Project",
        "official_download_url": "https://depth2height.github.io/",
        "license": "Academic Non-Commercial License",
        "research_restrictions": "Academic request / project page terms.",
        "commercial_use_allowed": False,
        "model_training_allowed": True,
        "redistribution_allowed": False,
        "registration_required": True,
        "has_real_rgb_photos": True,
        "has_camera_intrinsics": True,
        "has_camera_extrinsics": False,
        "has_3d_body_coords": True,
        "has_true_stadiometer_height": True,
        "height_label_type": "measured_subject_height_cm",
        "smpl_vs_true_height_note": "含真实测量身高（158–184 cm）与多姿态 Kinect RGB-D 数据。",
        "has_person_identity_mapping": True,
        "absolute_scale_recoverable": True,
        "suitable_modes": ["Mode A (RGB-D metric depth)", "Posture robustness"],
        "target_stratum": "real_photo_mode_a",
        "prohibited_uses": ["Active depth sensor domain differs from monocular RGB cameras."],
    },
    {
        "dataset_id": "barrington_farid_2022",
        "name": "Barrington & Farid (2022) Forensic Height/Weight Dataset",
        "official_source": "UC Berkeley (PLOS ONE / GitHub)",
        "official_download_url": "https://github.com/sbarrington/height_weight_estimation_data",
        "license": "Academic release (no SPDX file; CSV metadata only)",
        "research_restrictions": "Raw participant photos are private and NOT released.",
        "commercial_use_allowed": False,
        "model_training_allowed": False,
        "redistribution_allowed": False,
        "registration_required": False,
        "has_real_rgb_photos": False,
        "has_camera_intrinsics": False,
        "has_camera_extrinsics": False,
        "has_3d_body_coords": False,
        "has_true_stadiometer_height": True,
        "height_label_type": "measured_participant_height_cm_csv_only",
        "smpl_vs_true_height_note": "仅有匿名 CSV 对比结果（人类专家/AI/众包），无公开原始图像。",
        "has_person_identity_mapping": True,
        "absolute_scale_recoverable": False,
        "suitable_modes": ["Literature benchmark reference ONLY"],
        "target_stratum": "real_photo_unlabeled",
        "prohibited_uses": ["Cannot execute visual model inference."],
    },
    {
        "dataset_id": "vip_attribute_excluded",
        "name": "VIP_attribute (Celebrity Web Attributes — EXCLUDED)",
        "official_source": "Web-scraped celebrity portraits",
        "official_download_url": "https://www.face-rec.org/",
        "license": "Academic non-commercial",
        "research_restrictions": "Excluded by scientific metrology policy.",
        "commercial_use_allowed": False,
        "model_training_allowed": False,
        "redistribution_allowed": False,
        "registration_required": True,
        "has_real_rgb_photos": True,
        "has_camera_intrinsics": False,
        "has_camera_extrinsics": False,
        "has_3d_body_coords": False,
        "has_true_stadiometer_height": False,
        "height_label_type": "INVALID_self_reported_celebrity_bio",
        "smpl_vs_true_height_note": "严格排除：非全身照为主且网传明星身高误差严重。",
        "has_person_identity_mapping": True,
        "absolute_scale_recoverable": False,
        "suitable_modes": ["EXCLUDED"],
        "target_stratum": "real_photo_unlabeled",
        "prohibited_uses": ["STRICTLY EXCLUDED from all height accuracy evaluations."],
    },
    {
        "dataset_id": "coco_crowdhuman_mpii_openimages",
        "name": "COCO / CrowdHuman / MPII / Open Images (Unlabeled for Height)",
        "official_source": "COCO Consortium / Megvii / MPI / Google",
        "official_download_url": "https://cocodataset.org/",
        "license": "CC BY 4.0 / Research licenses",
        "research_restrictions": "Follow respective attribution and usage terms.",
        "commercial_use_allowed": True,
        "model_training_allowed": True,
        "redistribution_allowed": False,
        "registration_required": False,
        "has_real_rgb_photos": True,
        "has_camera_intrinsics": False,
        "has_camera_extrinsics": False,
        "has_3d_body_coords": False,
        "has_true_stadiometer_height": False,
        "height_label_type": "none_unlabeled",
        "smpl_vs_true_height_note": "无真实身高真值，仅用于检测、分割、关键点及异常拒识定性审计。",
        "has_person_identity_mapping": False,
        "absolute_scale_recoverable": False,
        "suitable_modes": ["Qualitative detection/pose/rejection audit ONLY"],
        "target_stratum": "real_photo_unlabeled",
        "prohibited_uses": ["STRICTLY PROHIBITED from entering MAE/RMSE height calculations."],
    },
    {
        "dataset_id": "heightvision_inhouse_mode_a_protocol",
        "name": "HeightVision Calibrated Real-Photo Mode A Collection Protocol (Pending User Capture)",
        "official_source": "User-authorized / controlled calibration capture protocol",
        "official_download_url": "local_protocol_only",
        "license": "Private / User-Owned (NEVER uploaded to public GitHub)",
        "research_restrictions": "Privacy-protected local evaluation only.",
        "commercial_use_allowed": True,
        "model_training_allowed": False,
        "redistribution_allowed": False,
        "registration_required": False,
        "has_real_rgb_photos": True,
        "has_camera_intrinsics": True,
        "has_camera_extrinsics": True,
        "has_3d_body_coords": False,
        "has_true_stadiometer_height": True,
        "height_label_type": "stadiometer_plus_aruco_checkerboard_ruler",
        "smpl_vs_true_height_note": "建议采集协议：棋盘格标定相机内参 + 落地 1m 标尺 / ArUco 标定板 + 实测裸足身高。",
        "has_person_identity_mapping": True,
        "absolute_scale_recoverable": True,
        "suitable_modes": ["Mode A (true physical calibration validation)"],
        "target_stratum": "real_photo_mode_a",
        "prohibited_uses": ["NEVER commit private user photographs to GitHub!"],
    },
]


@dataclass
class RealPhotoDatasetRecord:
    """Standardized Phase 03 real-photo dataset item with strict stratum & sequence leakage tags."""
    image_id: str
    person_id: str
    stratum: str  # One of REAL_PHOTO_STRATA
    split: str  # train | val | test
    dataset_source: str
    license: str
    data_domain: str = "real_photo"
    video_sequence_id: Optional[str] = None
    frame_index: Optional[int] = None
    actual_height_cm: Optional[float] = None
    height_label_basis: str = "none_unlabeled"
    has_camera_intrinsics: bool = False
    has_camera_extrinsics: bool = False
    has_reference_object: bool = False
    reference_type: Optional[str] = None
    reference_size_cm: Optional[float] = None
    view_angle: str = "front"
    occlusion_level: str = "none"
    image_path: Optional[str] = None
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def validate_real_photo_dataset_integrity(
    records: List[RealPhotoDatasetRecord],
) -> Dict[str, Any]:
    """Audit five-stratum real-photo records for person leakage, sequence leakage, and domain mixing."""
    person_splits: Dict[str, str] = {}
    seq_splits: Dict[str, str] = {}
    person_leaks: List[str] = []
    sequence_leaks: List[str] = []
    domain_violations: List[str] = []
    stratum_counts: Dict[str, int] = {s: 0 for s in REAL_PHOTO_STRATA}

    for r in records:
        if r.stratum not in REAL_PHOTO_STRATA:
            domain_violations.append(f"{r.image_id}: invalid stratum '{r.stratum}'")
        else:
            stratum_counts[r.stratum] += 1

        if r.data_domain != "real_photo":
            domain_violations.append(
                f"{r.image_id}: non-real_photo domain '{r.data_domain}' mixed into real_photo_dataset!"
            )

        if r.stratum == "real_photo_unlabeled" and r.actual_height_cm is not None:
            domain_violations.append(
                f"{r.image_id}: real_photo_unlabeled record carries actual_height_cm={r.actual_height_cm}; "
                "must keep actual_height_cm=None!"
            )

        if r.person_id:
            if r.person_id in person_splits and person_splits[r.person_id] != r.split:
                person_leaks.append(
                    f"person_id={r.person_id} leaked across '{person_splits[r.person_id]}' and '{r.split}'"
                )
            else:
                person_splits[r.person_id] = r.split

        if r.video_sequence_id:
            if r.video_sequence_id in seq_splits and seq_splits[r.video_sequence_id] != r.split:
                sequence_leaks.append(
                    f"video_sequence_id={r.video_sequence_id} consecutive frames leaked across "
                    f"'{seq_splits[r.video_sequence_id]}' and '{r.split}'"
                )
            else:
                seq_splits[r.video_sequence_id] = r.split

    ok = (len(person_leaks) == 0) and (len(sequence_leaks) == 0) and (len(domain_violations) == 0)
    return {
        "valid": ok,
        "total_records": len(records),
        "stratum_counts": stratum_counts,
        "person_leaks": person_leaks,
        "sequence_leaks": sequence_leaks,
        "domain_violations": domain_violations,
    }


def analyze_bodym_csv_rows(
    measurement_rows: List[Dict[str, str]],
    hwg_rows: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Compute real anthropometric population & allometry statistics from Amazon BodyM CSV rows.

    Uses ONLY public tabular measurements (CC BY-NC 4.0) — strictly zero overlap with UniqueData!
    """
    hwg_by_sub: Dict[str, Dict[str, str]] = {}
    if hwg_rows:
        for row in hwg_rows:
            sid = row.get("subject_id") or row.get("subject")
            if sid:
                hwg_by_sub[sid.strip()] = row

    heights: List[float] = []
    heights_by_gender: Dict[str, List[float]] = {}
    sh_over_h: List[float] = []
    hip_over_h: List[float] = []
    sh_to_hip_width: List[float] = []
    leg_over_h: List[float] = []
    torso_over_h: List[float] = []
    arm_over_h: List[float] = []
    genders: Dict[str, int] = {}

    # Feature matrix for Ridge allometric regression: [sh/H, leg/H, torso/H, sh_breadth/hip_width_est]
    X_rows: List[List[float]] = []
    y_rows: List[float] = []

    for row in measurement_rows:
        try:
            h_cm = float(row.get("height", ""))
        except (TypeError, ValueError):
            continue
        if not (120.0 <= h_cm <= 220.0):
            continue

        sid = (row.get("subject_id") or "").strip()
        if sid in hwg_by_sub:
            g = str(hwg_by_sub[sid].get("gender", "unknown")).strip().lower()
            genders[g] = genders.get(g, 0) + 1
            heights_by_gender.setdefault(g, []).append(h_cm)

        heights.append(h_cm)

        def _get_f(key: str) -> Optional[float]:
            v = row.get(key)
            if v is None or str(v).strip() == "":
                return None
            try:
                return float(v)
            except ValueError:
                return None

        sh_b = _get_f("shoulder-breadth")
        hip_circ = _get_f("hip")
        leg_l = _get_f("leg-length")
        sh_crotch = _get_f("shoulder-to-crotch")
        arm_l = _get_f("arm-length")

        if sh_b and 20.0 <= sh_b <= 65.0:
            sh_over_h.append(sh_b / h_cm)
        if hip_circ and 60.0 <= hip_circ <= 165.0:
            # Frontal hip breadth approximation from elliptical hip circumference (~ C / pi * 1.12)
            hip_w_est = (hip_circ / 3.14159) * 1.12
            hip_over_h.append(hip_w_est / h_cm)
            if sh_b and hip_w_est > 10.0:
                sh_to_hip_width.append(sh_b / hip_w_est)
        if leg_l and 50.0 <= leg_l <= 130.0:
            leg_over_h.append(leg_l / h_cm)
        if sh_crotch and 40.0 <= sh_crotch <= 110.0:
            torso_over_h.append(sh_crotch / h_cm)
        if arm_l and 35.0 <= arm_l <= 95.0:
            arm_over_h.append(arm_l / h_cm)

        if sh_b and hip_circ and leg_l and sh_crotch:
            hip_w_est = (hip_circ / 3.14159) * 1.12
            X_rows.append([
                sh_b / h_cm,
                sh_b / max(hip_w_est, 10.0),
                leg_l / h_cm,
                sh_crotch / h_cm,
            ])
            y_rows.append(h_cm)

    def _stats(vals: List[float]) -> Optional[Dict[str, float]]:
        if not vals:
            return None
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "n": int(len(arr)),
            "mean": round(float(np.mean(arr)), 4),
            "std": round(float(np.std(arr)), 4),
            "median": round(float(np.median(arr)), 4),
            "p05": round(float(np.percentile(arr, 5)), 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
        }

    # Fit regularized Ridge allometric model on standardized ratios (closed-form, zero external deps)
    ridge_model: Optional[Dict[str, Any]] = None
    if len(X_rows) >= 30:
        X = np.asarray(X_rows, dtype=np.float64)
        y = np.asarray(y_rows, dtype=np.float64)
        x_mean = X.mean(axis=0)
        x_std = np.maximum(X.std(axis=0), 1e-6)
        Z = (X - x_mean) / x_std
        y_mean = float(y.mean())
        y_c = y - y_mean
        alpha = 50.0  # Strong L2 shrinkage against noisy single-photo ratio errors
        w = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ y_c)
        preds = y_mean + Z @ w
        residuals = y - preds
        ridge_model = {
            "feature_names": ["shoulder_breadth_over_h", "shoulder_to_hip_width", "leg_over_h", "torso_over_h"],
            "n_samples": int(len(y)),
            "intercept_cm": round(y_mean, 4),
            "feature_means": [round(float(v), 5) for v in x_mean],
            "feature_stds": [round(float(v), 5) for v in x_std],
            "ridge_weights_cm_per_sd": [round(float(v), 4) for v in w],
            "l2_alpha": alpha,
            "train_mae_cm": round(float(np.mean(np.abs(residuals))), 3),
            "train_rmse_cm": round(float(np.sqrt(np.mean(residuals ** 2))), 3),
            "baseline_mean_only_mae_cm": round(float(np.mean(np.abs(y - y_mean))), 3),
            "r2": round(float(1.0 - np.sum(residuals ** 2) / max(1e-9, np.sum((y - y_mean) ** 2))), 4),
        }

    gender_balanced_mean_cm: Optional[float] = None
    if heights_by_gender.get("male") and heights_by_gender.get("female"):
        gender_balanced_mean_cm = round(
            0.5 * (float(np.mean(heights_by_gender["male"])) + float(np.mean(heights_by_gender["female"]))),
            4,
        )

    return {
        "n_subjects": len(heights),
        "gender_counts": genders,
        "gender_balanced_height_mean_cm": gender_balanced_mean_cm,
        "height_cm": _stats(heights),
        "shoulder_breadth_over_h": _stats(sh_over_h),
        "hip_width_est_over_h": _stats(hip_over_h),
        "shoulder_to_hip_width": _stats(sh_to_hip_width),
        "leg_over_h": _stats(leg_over_h),
        "torso_over_h": _stats(torso_over_h),
        "arm_over_h": _stats(arm_over_h),
        "allometric_ridge_model": ridge_model,
    }


def fetch_and_analyze_bodym_split(
    split: str = "train",
    timeout_sec: float = 25.0,
) -> Dict[str, Any]:
    """Fetch public CC BY-NC 4.0 Amazon BodyM tabular CSVs from AWS S3 (no credentials) and analyze."""
    key_m = "measurements_csv" if split == "train" else f"{split}_measurements_csv"
    key_h = "hwg_metadata_csv" if split == "train" else f"{split}_hwg_metadata_csv"
    if key_m not in BODYM_PUBLIC_TRAIN_URLS:
        raise ValueError(f"Unsupported BodyM split '{split}'; expected train, testA, or testB.")

    def _download_csv(url: str) -> List[Dict[str, str]]:
        req = urllib.request.Request(url, headers={"User-Agent": "HeightVisionAI-ResearchAudit/0.3"})
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            text = resp.read().decode("utf-8", errors="replace")
        return list(csv.DictReader(io.StringIO(text)))

    m_rows = _download_csv(BODYM_PUBLIC_TRAIN_URLS[key_m])
    h_rows = _download_csv(BODYM_PUBLIC_TRAIN_URLS[key_h])
    stats = analyze_bodym_csv_rows(m_rows, h_rows)
    stats["source"] = "Amazon BodyM AWS Open Data (CC BY-NC 4.0)"
    stats["split"] = split
    stats["urls"] = {"measurements": BODYM_PUBLIC_TRAIN_URLS[key_m], "hwg_metadata": BODYM_PUBLIC_TRAIN_URLS[key_h]}
    return stats


def get_phase03_dataset_audit_summary() -> Dict[str, Any]:
    return {
        "phase": "03",
        "strata": list(REAL_PHOTO_STRATA),
        "total_datasets_audited": len(PHASE03_REAL_DATASET_AUDIT),
        "datasets_with_true_stadiometer_height": [
            d["dataset_id"] for d in PHASE03_REAL_DATASET_AUDIT if d["has_true_stadiometer_height"]
        ],
        "datasets_with_calibrated_intrinsics_and_extrinsics": [
            d["dataset_id"] for d in PHASE03_REAL_DATASET_AUDIT
            if d["has_camera_intrinsics"] and d["has_camera_extrinsics"]
        ],
        "datasets_open_public_no_registration": [
            d["dataset_id"] for d in PHASE03_REAL_DATASET_AUDIT if not d["registration_required"]
        ],
        "datasets": PHASE03_REAL_DATASET_AUDIT,
    }


def export_phase03_dataset_audit_json(output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(get_phase03_dataset_audit_summary(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path
