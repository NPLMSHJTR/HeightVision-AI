"""Structured computer vision dataset research catalog.

Documents COCO, CrowdHuman, Human3.6M, MPII Human Pose, and Open Images with
licenses, annotation modalities, and explicit limitations regarding real
physical height ground truth.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


PUBLIC_CV_DATASETS: List[Dict[str, Any]] = [
    {
        "name": "COCO (Common Objects in Context 2017)",
        "url": "https://cocodataset.org/",
        "license": "Annotations: CC BY 4.0; Images: Flickr Terms of Use",
        "primary_tasks": ["person_detection", "instance_segmentation", "17_keypoint_pose"],
        "scale": "~118k train / 5k val images; >250k labeled person instances with keypoints",
        "has_true_height_cm_labels": False,
        "has_camera_intrinsics": False,
        "role_in_heightvision": (
            "用于评估和微调人体检测(YOLO/RT-DETR)、实例分割(SAM2/YOLO-seg)与17点骨骼关键点(RTMPose/ViTPose)，"
            "涵盖丰富遮挡、多人、多姿态真实场景；但无真实物理身高与相机标定参数，严禁直接作为真实身高回归真值集。"
        ),
    },
    {
        "name": "CrowdHuman",
        "url": "https://www.crowdhuman.org/",
        "license": "Research & non-commercial use (CrowdHuman License)",
        "primary_tasks": ["crowded_person_detection", "full_body_visible_body_head_boxes"],
        "scale": "15,000 train / 4,370 val / 5,000 test images; ~470k person instances (~22.6 persons/img)",
        "has_true_height_cm_labels": False,
        "has_camera_intrinsics": False,
        "role_in_heightvision": (
            "同时提供 full-body、visible-body 与 head 三个检测框，极适合验证高密度多人场景、严重遮挡判断、"
            "遮挡比例估计以及头顶/全身完整性检测；无物理身高标注。"
        ),
    },
    {
        "name": "Human3.6M",
        "url": "http://vision.imar.ro/human3.6m/",
        "license": "Academic research license (requires institutional registration)",
        "primary_tasks": ["3d_human_pose", "multi_view_camera_calibration", "3d_skeleton_geometry"],
        "scale": "3.6M 3D human poses from 11 professional actors across 4 calibrated RGB cameras + MoCap",
        "has_true_height_cm_labels": False,
        "has_camera_intrinsics": True,
        "note_on_3d_height": (
            "虽包含精确的4视角标定相机内外参和3D骨骼关节点（可精确计算骨骼长度与验证多视角三角测量几何），"
            "但MoCap关节点顶点仅至头顶估计点且不直接等同于标准化脱鞋站立测高仪真值，同时仅有11名受试者且背景为单一室内实验室。"
        ),
        "role_in_heightvision": (
            "最适合验证多视角几何重建(Section 6 Mode B)、相机内外参标定、地面平面估计与3D姿态到站立身高的几何一致性。"
        ),
    },
    {
        "name": "MPII Human Pose",
        "url": "http://human-pose.mpi-inf.mpg.de/",
        "license": "Simplified BSD License (images subject to YouTube terms)",
        "primary_tasks": ["2d_human_pose_16_keypoints", "head_top_keypoint_annotation"],
        "scale": "~25,000 images containing over 40,000 people with 16 body joints",
        "has_true_height_cm_labels": False,
        "has_camera_intrinsics": False,
        "role_in_heightvision": (
            "MPII 的独特价值在于其16点标注中专门包含 head_top（头顶）与 upper_neck（上颈）关键点，"
            "可用于验证独立 head_foot_localization 模块对头顶最高点定位的像素精度（相对于仅含鼻/眼/耳的COCO-17格式）。"
        ),
    },
    {
        "name": "Open Images V7",
        "url": "https://storage.googleapis.com/openimages/web/index.html",
        "license": "Annotations: CC BY 4.0; Images: CC BY 2.0",
        "primary_tasks": ["object_detection", "instance_segmentation", "reference_object_detection"],
        "scale": "~9M images, 600 boxable object classes (Person, Door, Book, Ruler, Footwear, Hat, etc.)",
        "has_true_height_cm_labels": False,
        "has_camera_intrinsics": False,
        "role_in_heightvision": (
            "覆盖门框(Door)、鞋履(Footwear)、帽子(Hat)等与参照物识别和穿鞋/戴帽状态判断直接相关的类别，"
            "用于扩展参照物与附属穿戴状态识别；同样不含真实物理身高真值。"
        ),
    },
]


def get_dataset_research_summary() -> Dict[str, Any]:
    """Return structured research summary explaining public datasets vs metrology dataset."""
    return {
        "public_cv_datasets": PUBLIC_CV_DATASETS,
        "key_scientific_principle": (
            "COCO、CrowdHuman、Human3.6M、MPII、Open Images 主要服务于人体检测、实例分割、关键点姿态、"
            "多视角几何和穿戴/参照物视觉分析，均不能直接作为端到端真实物理身高真值数据集。"
            "端到端真实身高精度评估必须基于独立建设的、带真实测量标签及严格按 person_id 隔离划分的真实身高标定数据集。"
        ),
        "required_real_height_fields": [
            "image_id",
            "person_id",
            "actual_height_cm",
            "camera_distance",
            "camera_height",
            "camera_angle",
            "reference_object",
            "reference_size",
            "body_pose",
            "occlusion_level",
            "image_resolution",
            "measurement_condition",
        ],
    }


def export_dataset_research_json(output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(get_dataset_research_summary(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path
