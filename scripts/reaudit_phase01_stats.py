"""Re-audit Phase 01 raw per-sample Colab results using the fixed Phase 02 Evaluation Engine.

Demonstrates exact reconciliation of the Phase 01 statistical bug (good_subset rejected count 0 -> 1,
total=8, measured=7, success_rate=87.5%, rejection_rate=12.5%) and exports raw CSV + JSON + summary.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from heightvision_core.evaluation.evaluator import EvaluationSample, HeightEvaluationEngine


# Exact 17 raw per-sample records from Phase 01 Colab Tesla T4 execution (zero fabricated numbers)
PHASE01_RAW_RECORDS = [
    EvaluationSample("cal_01_standing_a4", "subj_01", None, 174.0, None, "rejected", "calibrated_good_level_a4", "standing_straight", "none", "a4_paper", "unreliable", 0.32, "pose_keypoints_missing", 2057.58, True, "test", "calibrated_3d_pinhole_projection", "exact_3d_pinhole_camera_projection"),
    EvaluationSample("cal_02_standing_ruler", "subj_02", 161.98, 163.5, (152.10, 171.86), "reference_calibrated", "calibrated_good_level_ruler", "standing_straight", "none", "ruler_100cm", "high_confidence", 0.8742, None, 319.98, True, "test", "calibrated_3d_pinhole_projection", "exact_3d_pinhole_camera_projection"),
    EvaluationSample("cal_03_standing_checker", "subj_03", 118.39, 182.0, (100.76, 136.03), "reference_calibrated", "calibrated_good_checkerboard", "standing_straight", "none", "checkerboard", "high_confidence", 0.8858, None, 782.30, True, "test", "calibrated_3d_pinhole_projection", "exact_3d_pinhole_camera_projection"),
    EvaluationSample("cal_04_standing_door", "subj_04", 164.21, 169.0, (150.80, 177.62), "reference_calibrated", "calibrated_good_doorframe", "standing_straight", "none", "door_frame", "high_confidence", 0.8144, None, 318.10, True, "test", "calibrated_3d_pinhole_projection", "exact_3d_pinhole_camera_projection"),
    EvaluationSample("cal_05_standing_a4_far", "subj_05", 130.03, 178.5, (102.25, 157.81), "reference_calibrated", "calibrated_good_far_a4", "standing_straight", "none", "a4_paper", "unreliable", 0.32, None, 330.92, True, "test", "calibrated_3d_pinhole_projection", "exact_3d_pinhole_camera_projection"),
    EvaluationSample("cal_06_standing_ruler2", "subj_06", 158.64, 159.0, (148.37, 168.91), "reference_calibrated", "calibrated_good_level_ruler", "standing_straight", "none", "ruler_100cm", "high_confidence", 0.8973, None, 321.74, True, "test", "calibrated_3d_pinhole_projection", "exact_3d_pinhole_camera_projection"),
    EvaluationSample("cal_07_standing_a4_3", "subj_07", 174.24, 186.0, (166.25, 182.24), "reference_calibrated", "calibrated_good_level_a4", "standing_straight", "none", "a4_paper", "high_confidence", 0.9241, None, 318.46, True, "test", "calibrated_3d_pinhole_projection", "exact_3d_pinhole_camera_projection"),
    EvaluationSample("cal_08_standing_checker2", "subj_08", 169.72, 171.5, (162.63, 176.82), "reference_calibrated", "calibrated_good_checkerboard", "standing_straight", "none", "checkerboard", "high_confidence", 0.9269, None, 326.64, True, "test", "calibrated_3d_pinhole_projection", "exact_3d_pinhole_camera_projection"),
    EvaluationSample("cal_09_tilted_10deg", "subj_09", 160.36, 176.0, (146.80, 173.91), "reference_calibrated", "tilted_camera_10deg", "standing_straight", "none", "ruler_100cm", "unreliable", 0.32, None, 381.10, False, "test", "calibrated_3d_pinhole_projection", "exact_3d_pinhole_camera_projection"),
    EvaluationSample("cal_10_diff_depth_ground", "subj_10", 178.38, 180.0, (170.91, 185.86), "reference_calibrated", "different_depth_same_ground", "standing_straight", "none", "ruler_100cm", "low_confidence", 0.45, None, 325.68, False, "test", "calibrated_3d_pinhole_projection", "exact_3d_pinhole_camera_projection"),
    EvaluationSample("cal_11_no_reference", "subj_11", 157.14, 173.0, (135.39, 178.89), "ai_visual_estimation", "no_reference_ai_estimation", "standing_straight", "none", None, "low_confidence", 0.52, None, 319.53, False, "test", "calibrated_3d_pinhole_projection", "exact_3d_pinhole_camera_projection"),
    EvaluationSample("cal_12_feet_occluded", "subj_12", 194.34, 177.0, (183.66, 205.03), "reference_calibrated", "feet_occluded_unreliable", "standing_straight", "heavy", "ruler_100cm", "medium_confidence", 0.7719, None, 324.72, False, "test", "calibrated_3d_pinhole_projection", "exact_3d_pinhole_camera_projection"),
    EvaluationSample("cal_13_head_cropped", "subj_13", 126.74, 175.0, (98.22, 155.26), "reference_calibrated", "head_cropped_unreliable", "standing_straight", "moderate", "a4_paper", "unreliable", 0.32, None, 320.67, False, "test", "calibrated_3d_pinhole_projection", "exact_3d_pinhole_camera_projection"),
    EvaluationSample("cal_14_multiperson_diff_depth", "subj_mp_near", 148.93, 165.0, (140.31, 157.54), "reference_calibrated", "multi_person_different_depth", "standing_straight", "none", "ruler_100cm", "unreliable", 0.32, None, 350.74, False, "test", "calibrated_3d_pinhole_projection", "exact_3d_pinhole_camera_projection"),
    EvaluationSample("cal_14_multiperson_diff_depth", "subj_mp_far", 184.66, 185.0, (177.18, 192.14), "reference_calibrated", "multi_person_different_depth", "standing_straight", "none", "ruler_100cm", "low_confidence", 0.45, None, 350.74, False, "test", "calibrated_3d_pinhole_projection", "exact_3d_pinhole_camera_projection"),
    EvaluationSample("real_bus_multiperson", "unlabeled_real_bus_multiperson", None, None, None, "ai_visual_estimation", "real_world_unlabeled_photo", "mixed_real_scene", "moderate", None, "low_confidence", 0.52, None, 466.48, False, "unassigned", "real_photo", "unlabeled_visual_validation_only"),
    EvaluationSample("real_zidane_sport", "unlabeled_real_zidane_sport", None, None, None, "rejected", "real_world_unlabeled_photo", "mixed_real_scene", "moderate", None, "unreliable", 0.32, "feet_cropped", 346.18, False, "unassigned", "real_photo", "unlabeled_visual_validation_only"),
]


if __name__ == "__main__":
    engine = HeightEvaluationEngine()
    paths = engine.export_audit_bundle(PHASE01_RAW_RECORDS, ROOT / "reports" / "phase01_reaudit", prefix="phase01_reaudit")
    summary = json.loads(paths["summary_json"].read_text(encoding="utf-8"))
    print("=== PHASE 01 RE-AUDIT (FIXED STATISTICS) ===")
    print("Good subset:", json.dumps(summary["calibrated_good_condition_subset"], indent=2))
    print("Overall:", json.dumps(summary["overall_height_metrics"], indent=2))
    print("Integrity:", json.dumps(summary["integrity_audit"], indent=2))
    print("Exported:", {k: str(v) for k, v in paths.items()})
